"""High-level query processing: raw query -> :class:`StructuredQuery`.

Processing flow (each step can be disabled in ``query`` configuration)::

    original_query
      -> normalise (HTML, NFKC width folding, case folding, whitespace)   [always]
      -> resolve language (locale + script check)                        [always]
      -> typo proposals (confident English only by default)              [typo]
      -> price intent      (on the uncorrected normalised text)          [price]
      -> attributes        (colour, RAM/storage, size, model ids...)     [attributes]
      -> brands            (catalogue vocabulary, per locale)            [brand]
      -> categories        (Amazon metadata tree, US only)               [category]
      -> retrieval_query   (PRIMARY: normalised text minus the price expression)
      -> corrected_query_variant (OPTIONAL extra query: retrieval_query with every
                                  confident correction applied; never replaces it)
      -> filters           (structured, only from confident extractions)

Downstream code should call :func:`process_query` (or build one
:class:`QueryProcessor` and reuse it).
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

from src.query.attributes import AttributeExtractor
from src.query.brands import BrandExtractor
from src.query.categories import CategoryExtractor, primary_category
from src.query.language import resolve_language
from src.query.normalize import normalisation_steps, normalise_query
from src.query.price import PriceExtractor
from src.query.schema import (
    AttributeMention,
    Correction,
    PriceIntent,
    ProcessingMetadata,
    StructuredQuery,
    TypoProposal,
)
from src.query.tokenize import tokenize
from src.query.typo import TypoCorrector
from src.query.vocabulary import QueryVocabulary
from src.utils.config import QueryConfig
from src.utils.logger import get_logger

logger = get_logger(__name__)

_WS_RE = re.compile(r"\s+")
_TYPO_LANGUAGES = frozenset({"en", "es"})


class QueryProcessor:
    """Configured query-understanding pipeline (thread-safe for reads, deterministic)."""

    def __init__(self, config: QueryConfig, vocabulary: QueryVocabulary | None = None) -> None:
        self.config = config
        self.vocabulary = vocabulary or QueryVocabulary.empty()
        self._locale_languages = {loc: c.language for loc, c in config.locales.items()}
        self._price = PriceExtractor(config.price)
        self._attributes = AttributeExtractor(config.attributes)
        self._brands: dict[str, BrandExtractor] = {}
        self._categories: dict[str, CategoryExtractor] = {}
        self._typo: dict[str, TypoCorrector] = {}

    # ------------------------------------------------------------------ #
    # Lazily built per-locale components
    # ------------------------------------------------------------------ #
    def brand_extractor(self, locale: str) -> BrandExtractor | None:
        """The brand matcher for ``locale`` (``None`` if it has no brand vocabulary)."""
        if locale not in self._brands:
            entries = self.vocabulary.brands.get(locale)
            if not entries:
                return None
            language = self._locale_languages[locale]
            brand_cfg = self.config.brand
            self._brands[locale] = BrandExtractor(
                {s: e for s, e in entries.items() if s not in brand_cfg.blocklist},
                compatibility_cues=brand_cfg.compatibility_cues.get(language, ()),
                compatibility_suffixes=brand_cfg.compatibility_suffixes.get(language, ()),
                max_tokens=brand_cfg.max_tokens,
            )
        return self._brands[locale]

    def category_extractor(self, locale: str) -> CategoryExtractor | None:
        """The category matcher for ``locale`` (``None`` without a category vocabulary)."""
        if locale not in self._categories:
            entries = self.vocabulary.categories.get(locale)
            if not entries:
                return None
            language = self._locale_languages[locale]
            self._categories[locale] = CategoryExtractor(
                entries,
                self.config.category.max_tokens,
                compatibility_cues=self.config.brand.compatibility_cues.get(language, ()),
                function_words=self.config.category.function_words,
                generic_terms=self.config.category.generic_terms,
            )
        return self._categories[locale]

    def typo_corrector(self, locale: str) -> TypoCorrector | None:
        """The typo corrector for ``locale`` (``None`` if unsupported or no vocabulary)."""
        if locale not in self._typo:
            language = self._locale_languages[locale]
            counts = self.vocabulary.word_counts.get(locale)
            if not counts or language not in _TYPO_LANGUAGES:
                return None
            protected = set(self.config.attributes.model_series)
            protected |= set(self.config.attributes.colours.get(language, {}))
            protected |= set(self.vocabulary.protected_terms.get(locale, ()))
            brands = self.brand_extractor(locale)
            if brands is not None:
                protected |= brands.protected_tokens
            # Words known in another Latin-script locale's catalogue (e.g. Spanish
            # words typed into US queries) are never "corrected" into English.
            other = [
                c
                for loc, c in self.vocabulary.word_counts.items()
                if loc != locale and self._locale_languages.get(loc) in _TYPO_LANGUAGES
            ]
            self._typo[locale] = TypoCorrector(
                counts, self.config.typo, language, protected, also_known=other
            )
        return self._typo[locale]

    # ------------------------------------------------------------------ #
    def process(self, query: str, locale: str | None = None) -> StructuredQuery:
        """Interpret one raw query.

        Args:
            query: The raw query exactly as typed (kept unchanged in the output).
            locale: Marketplace locale (``us``, ``es``, ``jp``) if known.

        Raises:
            TypeError: If ``query`` is not a string.
        """
        if not isinstance(query, str):
            raise TypeError(f"query must be a string, got {type(query).__name__}")
        cfg = self.config
        warnings: list[str] = []
        skipped: dict[str, str] = {}
        ran: dict[str, bool] = {}
        loc = locale.strip().lower() if isinstance(locale, str) and locale.strip() else None
        if loc is not None and loc not in cfg.locales:
            warnings.append(f"unknown_locale:{loc}")
            loc = None
        locale_cfg = cfg.locales.get(loc) if loc else None

        normalised = normalise_query(query)
        language = resolve_language(normalised, loc, self._locale_languages, cfg.default_language)
        meta: dict[str, Any] = {
            "language_source": language.source,
            "language_confident": language.confident,
            "normalisation_steps": normalisation_steps(query),
            "vocabulary_fingerprint": self.vocabulary.fingerprint,
        }
        if not normalised:
            for name in ("typo", "price", "attributes", "brand", "category"):
                skipped[name] = "empty_query"
            return StructuredQuery(
                original_query=query,
                normalised_query="",
                retrieval_query="",
                language=language.language,
                locale=loc,
                processing_metadata=ProcessingMetadata(
                    **meta, components=ran, skipped=skipped, warnings=warnings
                ),
            )

        # 1. Typo correction --------------------------------------------------
        corrections: list[Correction] = []
        proposals: list[TypoProposal] = []
        corrected_text = normalised
        reason = self._typo_skip_reason(normalised, loc, locale_cfg, language.confident)
        if reason is None and loc is not None:
            corrector = self.typo_corrector(loc)
            if corrector is None:
                reason = "no_vocabulary_for_locale"
            else:
                corrected_text, corrections, proposals = self._correct(
                    normalised, language.language, corrector
                )
        ran["typo"] = reason is None
        if reason:
            skipped["typo"] = reason

        # 2. Price ---------------------------------------------------------------
        price: PriceIntent | None = None
        price_span: tuple[int, int] | None = None
        if cfg.price.enabled:
            extraction = self._price.extract(normalised, language.language)
            price, price_span = extraction.intent, extraction.span
            warnings.extend(f"price:{n}" for n in extraction.notes)
            ran["price"] = True
        else:
            skipped["price"] = "disabled"

        # 3. Attributes ----------------------------------------------------------
        attribute_spans: list[tuple[int, int, AttributeMention]] = []
        if cfg.attributes.enabled:
            attribute_spans, notes = self._attributes.analyse(normalised, language.language)
            warnings.extend(f"attribute:{n}" for n in notes)
            ran["attributes"] = True
        else:
            skipped["attributes"] = "disabled"

        # 4. Brands and 5. categories (token based) -----------------------------
        tokens = tokenize(normalised)
        texts = [t.text for t in tokens]
        price_positions = {
            i
            for i, t in enumerate(tokens)
            if price_span and price_span[0] <= t.start < price_span[1]
        }
        brands, brand_positions = [], set()
        reason = self._component_skip_reason("brand", loc, locale_cfg)
        if reason is None and loc is not None:
            extractor = self.brand_extractor(loc)
            if extractor is None:
                reason = "no_vocabulary_for_locale"
            else:
                brands, brand_positions = extractor.extract(texts, price_positions)
        ran["brand"] = reason is None
        if reason:
            skipped["brand"] = reason

        # A colour word inside a matched brand name ("red wing") is not a colour.
        brand_chars = [(tokens[i].start, tokens[i].end) for i in sorted(brand_positions)]
        kept_spans = []
        for start, end, attribute in attribute_spans:
            if attribute.name == "colour" and any(s < end and start < e for s, e in brand_chars):
                warnings.append(f"attribute:colour_in_brand:{attribute.value}")
                continue
            kept_spans.append((start, end, attribute))
        attributes = [a for _, _, a in kept_spans]
        attribute_positions = {
            i
            for i, t in enumerate(tokens)
            if any(s < t.end and t.start < e for s, e, _ in kept_spans)
        }

        categories = []
        reason = self._component_skip_reason("category", loc, locale_cfg)
        if reason is None and loc is not None:
            cat_extractor = self.category_extractor(loc)
            if cat_extractor is None:
                reason = "no_vocabulary_for_locale"
            else:
                categories = cat_extractor.extract(
                    texts,
                    blocked=price_positions | brand_positions,
                    neutral=price_positions | brand_positions | attribute_positions,
                )
        ran["category"] = reason is None
        if reason:
            skipped["category"] = reason

        # 6. Primary retrieval query and optional corrected variant ------------
        retrieval = self._retrieval_text(normalised, price, warnings)
        variant = None
        if cfg.build_corrected_variant and corrections:
            candidate = self._retrieval_text(corrected_text, price, [])
            variant = candidate if candidate != retrieval else None

        primary_brand = next((b.brand for b in brands if b.role == "product"), None)
        primary = primary_category(categories, cfg.category.min_confidence)
        hints: dict[str, Any] = {}
        if primary is not None:
            hints["category"] = {
                "name": primary.category,
                "path": primary.category_path,
                "confidence": primary.confidence,
                "evidence": primary.evidence,
                "use": "soft_ranking_signal",
            }
        return StructuredQuery(
            original_query=query,
            normalised_query=normalised,
            retrieval_query=retrieval,
            corrected_query_variant=variant,
            language=language.language,
            locale=loc,
            corrected_terms=corrections,
            brand=primary_brand,
            brands=brands,
            category=primary.category if primary else None,
            category_phrase=primary.matched_phrase if primary else None,
            category_path=primary.category_path if primary else None,
            categories=categories,
            min_price=price.min_price if price else None,
            max_price=price.max_price if price else None,
            currency=price.currency if price else None,
            price_operator=price.price_operator if price else None,
            raw_price_expression=price.raw_price_expression if price else None,
            attributes=attributes,
            filters=_filters(brands, price, attributes),
            hints=hints,
            query_tokens=[t.text for t in tokenize(normalised)],
            processing_metadata=ProcessingMetadata(
                **meta,
                components=ran,
                skipped=skipped,
                warnings=warnings,
                typo_proposals=proposals,
            ),
        )

    # ------------------------------------------------------------------ #
    def _retrieval_text(self, text: str, price: PriceIntent | None, warnings: list[str]) -> str:
        """``text`` minus the price expression (if configured); never empty."""
        if not (self.config.remove_price_from_retrieval_query and price is not None):
            return text
        stripped = text
        for raw in price.raw_price_expression.split(" ... "):
            stripped = stripped.replace(raw, " ", 1)
        stripped = _WS_RE.sub(" ", stripped).strip()
        if not stripped:
            warnings.append("retrieval_query_empty_after_price_removal")
            return text
        return stripped

    def _typo_skip_reason(
        self, text: str, loc: str | None, locale_cfg: Any, confident: bool
    ) -> str | None:
        if not self.config.typo.enabled:
            return "disabled"
        if loc is None or locale_cfg is None:
            return "unknown_locale"
        if not locale_cfg.typo_correction:
            return "disabled_for_locale"
        if not confident:
            return "language_uncertain"
        if len(text) < self.config.typo.min_query_length:
            return "query_too_short"
        return None

    def _component_skip_reason(self, name: str, loc: str | None, locale_cfg: Any) -> str | None:
        enabled = {"brand": self.config.brand.enabled, "category": self.config.category.enabled}
        if not enabled[name]:
            return "disabled"
        if loc is None or locale_cfg is None:
            return "unknown_locale"
        if not getattr(locale_cfg, f"{name}_extraction"):
            return "disabled_for_locale"
        return None

    def _correct(
        self, text: str, language: str, corrector: TypoCorrector
    ) -> tuple[str, list[Correction], list[TypoProposal]]:
        """Apply confident corrections to tokens outside price/attribute expressions.

        Returns the corrected text, the applied corrections and *every* proposal
        (applied or abstained) so that it can be recorded in processing metadata.
        """
        protected: list[tuple[int, int]] = [
            (s, e) for s, e, _ in self._attributes.extract_spans(text, language)
        ]
        price = self._price.extract(text, language)
        if price.span:
            protected.append(price.span)
        corrections: list[Correction] = []
        proposals: list[TypoProposal] = []
        pieces: list[str] = []
        cursor = 0
        for token in tokenize(text):
            if any(s < token.end and token.start < e for s, e in protected):
                continue
            decision = corrector.decide(token.text)
            if decision is None:
                continue
            proposals.append(decision.proposal)
            if decision.correction is None:
                continue  # abstained: the text is left unchanged
            pieces += [text[cursor : token.start], decision.correction.corrected]
            cursor = token.end
            corrections.append(decision.correction)
        pieces.append(text[cursor:])
        return "".join(pieces), corrections, proposals


def _filters(
    brands: list[Any],
    price: PriceIntent | None,
    attributes: list[Any],
) -> dict[str, Any]:
    """Structured filter candidates (only from extracted values; nothing inferred).

    Category is deliberately *not* a filter: it is a soft signal in ``hints``.
    """
    filters: dict[str, Any] = {}
    product_brands = [b.brand for b in brands if b.role == "product"]
    if product_brands:
        filters["brand"] = product_brands
    compatible = [b.brand for b in brands if b.role == "compatibility"]
    if compatible:
        filters["compatible_with"] = compatible
    if price is not None:
        filters["price"] = {
            "min": price.min_price,
            "max": price.max_price,
            "currency": price.currency,
            "operator": price.price_operator,
        }
    for attribute in attributes:
        filters.setdefault(attribute.name, [])
        value = attribute.normalized_value or attribute.value
        if value not in filters[attribute.name]:
            filters[attribute.name].append(value)
    return filters


@lru_cache(maxsize=1)
def get_query_processor() -> QueryProcessor:
    """Process-wide processor using the project configuration and cached vocabulary."""
    from src.query.vocabulary import load_or_build_vocabulary
    from src.utils.config import get_config

    config = get_config()
    return QueryProcessor(config.query, load_or_build_vocabulary(config))


def process_query(
    query: str, locale: str | None = None, *, processor: QueryProcessor | None = None
) -> StructuredQuery:
    """Interpret one raw search query (the main entry point for later phases).

    Args:
        query: Raw query text, kept unchanged in ``original_query``.
        locale: Marketplace locale (``us``/``es``/``jp``) when known.
        processor: Optional processor to use instead of the shared default.
    """
    return (processor or get_query_processor()).process(query, locale)
