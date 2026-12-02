"""Data-driven vocabularies for query understanding, with an on-disk cache.

Sources (all read with column selection / streaming, never in full):

* processed ESCI products — brand names per locale and word document
  frequencies of product titles (typo-correction vocabulary, brand ambiguity);
* processed Amazon Electronics metadata — the ``categories`` tree (US only);
* processed ESCI examples, **official-train queries only** (``dataset_split`` in
  ``query.vocabulary_query_splits``) — data-driven validation of brand names.
  Validation and test queries are never read here.

Brand acceptance rules, per locale (all thresholds in ``query.brand``):

1. the brand labels at least ``min_products`` catalogue products (placeholder
   brands were already removed from ``brand_normalized`` in Phase 1);
2. the surface has at least ``min_surface_chars`` characters, is not purely
   numeric, has at most ``max_tokens`` tokens and is not block-listed;
3. single-word brands must not be mostly an ordinary word: products of the brand
   / titles containing the word >= ``min_brand_word_ratio`` (rejects e.g. a
   brand called "Black" when "black" appears in 100k titles);
4. if mentioned (as the product's brand, not "for <brand>") in at least
   ``validation_min_mentions`` training queries, the brand must belong to an
   Exact-labelled product in at least ``validation_min_support`` of them.

Brands written ``"パナソニック(Panasonic)"`` also match each part separately.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

from src.data.parquet_io import iter_batches
from src.data.text import clean_text
from src.query.matching import PhraseIndex
from src.query.normalize import normalise_query
from src.query.tokenize import token_texts
from src.utils.config import AppConfig, BrandConfig, CategoryConfig
from src.utils.logger import get_logger

logger = get_logger(__name__)

VOCABULARY_VERSION = 3
_PAREN_RE = re.compile(r"^(?P<outer>.+?)\s*\((?P<inner>[^()]+)\)\s*$")
_CATEGORY_SPLIT_RE = re.compile(r"\s*(?:,|&|:|\band\b)\s*")


# --------------------------------------------------------------------------- #
# Entries
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class BrandEntry:
    """A catalogue brand accepted for query matching."""

    key: str  # brand_normalized value in the processed catalogue
    display: str  # most frequent original spelling, e.g. "Apple"
    products: int
    query_mentions: int = 0  # training-query mentions counted in validation
    query_supported: int = 0  # ... confirmed by an Exact product's brand
    compatibility_mentions: int = 0  # mentions marked "for <brand>" by Exact titles

    @property
    def query_support(self) -> float | None:
        """Share of training-query mentions confirmed by an Exact product's brand."""
        return self.query_supported / self.query_mentions if self.query_mentions else None


@dataclass(frozen=True)
class CategoryEntry:
    """A category node of the Amazon metadata tree reachable from a phrase."""

    name: str
    path: str
    items: int
    via_synonym: str | None = None


def brand_aliases(key: str) -> tuple[str, ...]:
    """Matchable surfaces of a normalised brand: itself and any ``X(Y)`` parts."""
    aliases = [key]
    match = _PAREN_RE.match(key)
    if match:
        aliases += [match.group("outer").strip(), match.group("inner").strip()]
    seen: dict[str, None] = {}
    for alias in aliases:
        surface = " ".join(token_texts(alias))
        if surface:
            seen.setdefault(surface, None)
    return tuple(seen)


@dataclass
class QueryVocabulary:
    """All vocabularies needed by the query processor."""

    fingerprint: str = "empty"
    brands: dict[str, dict[str, BrandEntry]] = field(default_factory=dict)
    rejected_brands: dict[str, dict[str, str]] = field(default_factory=dict)
    categories: dict[str, dict[str, CategoryEntry]] = field(default_factory=dict)
    word_counts: dict[str, dict[str, int]] = field(default_factory=dict)
    # Tokens of every catalogue brand with >= min_products (accepted or not):
    # real names that typo correction must never change.
    protected_terms: dict[str, list[str]] = field(default_factory=dict)
    stats: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def empty(cls) -> QueryVocabulary:
        """A vocabulary with no entries (brand/category/typo steps then do nothing)."""
        return cls()

    # ------------------------------------------------------------------ #
    def to_json(self) -> dict[str, Any]:
        """Serialise to plain JSON types."""
        return {
            "version": VOCABULARY_VERSION,
            "fingerprint": self.fingerprint,
            "brands": {
                loc: {s: asdict(e) for s, e in entries.items()}
                for loc, entries in self.brands.items()
            },
            "rejected_brands": self.rejected_brands,
            "categories": {
                loc: {p: asdict(e) for p, e in entries.items()}
                for loc, entries in self.categories.items()
            },
            "word_counts": self.word_counts,
            "protected_terms": self.protected_terms,
            "stats": self.stats,
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> QueryVocabulary:
        """Inverse of :meth:`to_json`."""
        if data.get("version") != VOCABULARY_VERSION:
            raise ValueError(f"unsupported vocabulary version {data.get('version')}")
        return cls(
            fingerprint=data["fingerprint"],
            brands={
                loc: {s: BrandEntry(**e) for s, e in entries.items()}
                for loc, entries in data["brands"].items()
            },
            rejected_brands=data["rejected_brands"],
            categories={
                loc: {p: CategoryEntry(**e) for p, e in entries.items()}
                for loc, entries in data["categories"].items()
            },
            word_counts=data["word_counts"],
            protected_terms=data["protected_terms"],
            stats=data["stats"],
        )

    def save(self, path: Path) -> None:
        """Write the vocabulary as gzipped JSON (atomically)."""
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        with gzip.open(tmp, "wt", encoding="utf-8") as handle:
            json.dump(self.to_json(), handle, ensure_ascii=False)
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> QueryVocabulary:
        """Read a vocabulary written by :meth:`save`."""
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            return cls.from_json(json.load(handle))


# --------------------------------------------------------------------------- #
# Building
# --------------------------------------------------------------------------- #
def vocabulary_fingerprint(config: AppConfig) -> str:
    """Hash of the input files' identity and every setting that shapes the vocabulary."""
    q = config.query
    inputs = [
        config.data.outputs.esci_products,
        config.data.outputs.amazon_metadata,
        config.data.outputs.esci_examples,
    ]
    payload = {
        "version": VOCABULARY_VERSION,
        "inputs": {
            p.name: [p.stat().st_size, p.stat().st_mtime_ns] if p.exists() else None for p in inputs
        },
        "splits": list(q.vocabulary_query_splits),
        "locales": {k: asdict(v) for k, v in q.locales.items()},
        "brand": {
            k: sorted(v) if isinstance(v, frozenset) else v for k, v in asdict(q.brand).items()
        },
        "category": {
            k: sorted(v) if isinstance(v, frozenset) else v for k, v in asdict(q.category).items()
        },
    }
    blob = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def scan_catalogue(
    products_path: Path, locales: Iterable[str], batch_size: int
) -> tuple[dict[str, Counter[str]], dict[str, dict[str, Counter[str]]], dict[str, Counter[str]]]:
    """Stream the product catalogue once.

    Returns per locale: brand product counts, brand display-form counts, and the
    document frequency of every title token.
    """
    wanted = set(locales)
    brand_products: dict[str, Counter[str]] = defaultdict(Counter)
    brand_display: dict[str, dict[str, Counter[str]]] = defaultdict(lambda: defaultdict(Counter))
    title_df: dict[str, Counter[str]] = defaultdict(Counter)
    columns = ["product_locale", "product_brand", "brand_normalized", "product_title"]
    for batch in iter_batches(products_path, batch_size, columns=columns):
        cols = {c: batch.column(c).to_pylist() for c in columns}
        for locale, display, key, title in zip(*cols.values(), strict=True):
            if locale not in wanted:
                continue
            if key:
                brand_products[locale][key] += 1
                brand_display[locale][key][display] += 1
            if title:
                title_df[locale].update(set(token_texts(normalise_query(title))))
    return brand_products, brand_display, title_df


def select_brands(
    brand_products: Counter[str],
    brand_display: dict[str, Counter[str]],
    title_df: Counter[str],
    cfg: BrandConfig,
    global_products: Counter[str] | None = None,
    global_df: Counter[str] | None = None,
) -> tuple[dict[str, BrandEntry], dict[str, str]]:
    """Apply catalogue-based acceptance rules 1-3; returns (accepted, rejected-with-reason).

    Single-word Latin surfaces must pass the ordinary-word ratio both within the
    locale and across all catalogues (``global_products`` / ``global_df``), so an
    English word such as "you" or "hot" is not accepted as a brand in a locale
    where English words are merely rare in titles.
    """
    accepted: dict[str, BrandEntry] = {}
    rejected: dict[str, str] = {}
    for key, products in sorted(brand_products.items()):
        if products < cfg.min_products:
            continue
        display = sorted(brand_display[key].items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        for surface in brand_aliases(key):
            tokens = surface.split()
            if surface in cfg.blocklist:
                rejected[surface] = "blocklist"
                continue
            if (
                len(surface.replace(" ", "")) < cfg.min_surface_chars
                or len(tokens) > cfg.max_tokens
            ):
                continue
            if re.fullmatch(r"[\d\s.,\-]+", surface):
                continue
            if len(tokens) == 1:
                ratio = products / max(title_df.get(surface, 0), products)
                if global_df is not None and global_products is not None and surface.isascii():
                    g_products = max(global_products.get(surface, 0), products)
                    ratio = min(ratio, g_products / max(global_df.get(surface, 0), g_products))
                if ratio < cfg.min_brand_word_ratio:
                    rejected[surface] = f"common_word(ratio={ratio:.4f})"
                    continue
            current = accepted.get(surface)
            if current is None or (products, key) > (current.products, current.key):
                accepted[surface] = BrandEntry(key=key, display=display, products=products)
    return accepted, rejected


def validate_brands_with_queries(
    accepted: dict[str, BrandEntry],
    queries: pd.DataFrame,
    cfg: BrandConfig,
    compatibility_cues: tuple[str, ...],
    fetch_exact_titles: Callable[[list[int]], dict[int, list[str]]],
) -> tuple[dict[str, BrandEntry], dict[str, str]]:
    """Rule 4: keep brands whose training-query mentions are confirmed by Exact products.

    Each mention of a brand (not preceded by a compatibility cue such as "for") in
    a training query is classified using that query's Exact-labelled products:

    * *supported*: an Exact product's brand is this brand;
    * *compatibility*: not supported, but an Exact product's title says
      "<cue> <brand>" (e.g. "case for samsung galaxy"), so the catalogue itself
      marks the mention as a compatibility reference — neither evidence for nor
      against the brand;
    * *unsupported*: anything else (e.g. "gap filler" for the brand "Gap").

    A brand is rejected when supported / (supported + unsupported) is below
    ``validation_min_support`` over at least ``validation_min_mentions`` mentions.
    Compatibility evidence is only gathered for brands that fail on the raw
    mention counts (to keep title lookups small); for the others the stored
    ``query_mentions`` include any compatibility mentions.

    Args:
        accepted: Brands from :func:`select_brands`.
        queries: One row per training query with ``query_id``, ``query_normalized``
            and ``exact_brand_keys`` (brand keys of its Exact-labelled products).
        cfg: Brand settings.
        compatibility_cues: Cue phrases marking compatibility in the language.
        fetch_exact_titles: Returns normalised Exact-product titles per query id;
            only called for brands that fail the first pass.
    """
    index = PhraseIndex(dict(accepted.items()), cfg.max_tokens)
    cue_index = PhraseIndex(dict.fromkeys(compatibility_cues, True))
    mentions: dict[str, list[tuple[int, bool]]] = defaultdict(list)
    for qid, text, exact_keys in zip(
        queries["query_id"], queries["query_normalized"], queries["exact_brand_keys"], strict=True
    ):
        tokens = list(token_texts(text))
        cue_ends = {m.end for m in cue_index.find(tokens)}
        exact_surfaces = {a for k in exact_keys for a in brand_aliases(k)}
        for match in index.find(tokens):
            if match.start in cue_ends:
                continue  # "case for samsung": not a claim about the product's own brand
            ok = bool(exact_surfaces & set(brand_aliases(match.value.key)))
            mentions[match.phrase].append((int(qid), ok))

    def failing(surface: str, neutral: int = 0) -> bool:
        records = mentions.get(surface, [])
        counted = len(records) - neutral
        ok = sum(flag for _, flag in records)
        return counted >= cfg.validation_min_mentions and ok / counted < cfg.validation_min_support

    candidates = [s for s in accepted if failing(s)]
    neutral: Counter[str] = Counter()
    if candidates and compatibility_cues:
        qids = sorted({q for s in candidates for q, ok in mentions[s] if not ok})
        titles = fetch_exact_titles(qids)
        for surface in candidates:
            patterns = [f" {cue} {surface} " for cue in compatibility_cues]
            for qid, ok in mentions[surface]:
                padded = [f" {t} " for t in titles.get(qid, [])]
                if not ok and any(p in t for t in padded for p in patterns):
                    neutral[surface] += 1

    kept: dict[str, BrandEntry] = {}
    rejected: dict[str, str] = {}
    for surface, entry in accepted.items():
        records = mentions.get(surface, [])
        ok = sum(flag for _, flag in records)
        counted = len(records) - neutral[surface]
        if failing(surface, neutral[surface]):
            rejected[surface] = (
                f"low_query_support({ok}/{counted}, compatibility={neutral[surface]})"
            )
            continue
        kept[surface] = BrandEntry(
            entry.key, entry.display, entry.products, counted, ok, neutral[surface]
        )
    return kept, rejected


def build_categories(
    metadata_path: Path, cfg: CategoryConfig, brand_surfaces: set[str], batch_size: int
) -> tuple[dict[str, CategoryEntry], dict[str, Any]]:
    """Category phrases from the Amazon metadata ``categories`` tree."""
    path_counts: Counter[tuple[str, ...]] = Counter()
    for batch in iter_batches(metadata_path, batch_size, columns=["categories"]):
        for cats in batch.column("categories").to_pylist():
            nodes = tuple(c for c in (clean_text(x) for x in cats or []) if c)
            for depth in range(1, len(nodes) + 1):
                path_counts[nodes[:depth]] += 1

    # phrase -> (priority, items, path, name); priority 0 = exact node name.
    best: dict[str, tuple[int, int, tuple[str, ...], str]] = {}

    def offer(phrase: str, priority: int, items: int, path: tuple[str, ...]) -> None:
        tokens = phrase.split()
        if not tokens or len(tokens) > cfg.max_tokens or len(phrase) < 3:
            return
        if tokens[0].isdigit():  # fragments such as "2 cable" from "PS/2 Cables"
            return
        if all(t in cfg.generic_terms for t in tokens) or phrase in brand_surfaces:
            return
        candidate = (priority, -items, path, path[-1])
        if phrase not in best or candidate < (
            best[phrase][0],
            -best[phrase][1],
            best[phrase][2],
            best[phrase][3],
        ):
            best[phrase] = (priority, items, path, path[-1])

    skipped_internal = 0
    for path, items in path_counts.items():
        name = path[-1]
        if items < cfg.min_items or len(path) < 2:
            continue
        if any(p.search(name) for p in cfg.excluded_node_patterns):
            skipped_internal += 1
            continue
        whole = " ".join(token_texts(normalise_query(name)))
        parts = [" ".join(token_texts(normalise_query(p))) for p in _CATEGORY_SPLIT_RE.split(name)]
        offer(whole, 0, items, path)
        for part in parts:
            if part != whole:
                offer(part, 1, items, path)
    for phrase in list(best):
        for variant in _english_inflections(phrase):
            if variant not in best:
                priority, items, path, _ = best[phrase]
                offer(variant, priority + 2, items, path)

    entries = {
        phrase: CategoryEntry(name=name, path=" > ".join(path), items=items)
        for phrase, (_, items, path, name) in sorted(best.items())
    }
    applied, missing = [], []
    for phrase, target in sorted(cfg.synonyms.items()):
        target_key = " ".join(token_texts(target))
        if target_key in entries:
            base = entries[target_key]
            entries[" ".join(token_texts(phrase))] = CategoryEntry(
                base.name, base.path, base.items, via_synonym=phrase
            )
            applied.append(phrase)
        else:
            missing.append(f"{phrase}->{target}")
            logger.warning(
                "Category synonym target not in vocabulary, skipped: %s -> %s", phrase, target
            )
    stats = {
        "category_nodes": len(path_counts),
        "phrases": len(entries),
        "excluded_nodes_skipped": skipped_internal,
        "synonyms_applied": applied,
        "synonyms_skipped_missing_target": missing,
    }
    return entries, stats


def _english_inflections(phrase: str) -> list[str]:
    """Singular/plural variants of the last word (English vocabulary only)."""
    *head, last = phrase.split()
    variants = []
    if last.endswith("ies") and len(last) > 4:
        variants.append(last[:-3] + "y")
    elif re.search(r"(?:ches|shes|xes|sses)$", last):
        variants.append(last[:-2])
    elif last.endswith("s") and not last.endswith("ss") and len(last) > 3:
        variants.append(last[:-1])
    elif not last.endswith("s"):
        variants.append(
            last[:-1] + "ies" if last.endswith("y") and last[-2:-1] not in "aeiou" else last + "s"
        )
    return [" ".join([*head, v]) for v in variants]


def build_vocabulary(config: AppConfig) -> QueryVocabulary:
    """Build every vocabulary from the processed Phase 1 outputs."""
    q, outputs = config.query, config.data.outputs
    locales = sorted(q.locales)
    batch_size = config.preprocessing.batch_size
    logger.info("Scanning product catalogue for brands and title vocabulary ...")
    brand_products, brand_display, title_df = scan_catalogue(
        outputs.esci_products, locales, batch_size
    )

    logger.info(
        "Loading training queries (splits=%s) for brand validation ...", q.vocabulary_query_splits
    )
    examples = pq.read_table(
        outputs.esci_examples,
        columns=[
            "query_id",
            "query_normalized",
            "product_id",
            "product_locale",
            "esci_label",
            "dataset_split",
        ],
        filters=[("dataset_split", "in", list(q.vocabulary_query_splits))],
    ).to_pandas()
    product_brands = pq.read_table(
        outputs.esci_products, columns=["product_id", "product_locale", "brand_normalized"]
    ).to_pandas()
    exact = examples[examples["esci_label"] == "E"].merge(
        product_brands, on=["product_id", "product_locale"], how="left"
    )
    exact_keys = exact.groupby("query_id")["brand_normalized"].agg(lambda s: set(s.dropna()))
    queries = examples.drop_duplicates("query_id")[
        ["query_id", "query_normalized", "product_locale"]
    ]
    queries = queries.assign(exact_brand_keys=queries["query_id"].map(exact_keys))
    queries["exact_brand_keys"] = queries["exact_brand_keys"].map(
        lambda v: v if isinstance(v, set) else set()
    )
    exact_pairs = exact[["query_id", "product_id", "product_locale"]]
    del examples, product_brands

    def fetch_exact_titles(query_ids: list[int]) -> dict[int, list[str]]:
        pairs = exact_pairs[exact_pairs["query_id"].isin(query_ids)]
        ids = sorted(set(pairs["product_id"]))
        if not ids:
            return {}
        titles = pq.read_table(
            outputs.esci_products,
            columns=["product_id", "product_locale", "product_title"],
            filters=[("product_id", "in", ids)],
        ).to_pandas()
        merged = pairs.merge(titles, on=["product_id", "product_locale"])
        return {
            int(qid): [normalise_query(t) for t in group["product_title"].dropna()]
            for qid, group in merged.groupby("query_id")
        }

    vocab = QueryVocabulary(fingerprint=vocabulary_fingerprint(config))
    brand_stats: dict[str, Any] = {}
    global_df: Counter[str] = Counter()
    global_products: Counter[str] = Counter()
    for locale in locales:
        global_df.update(title_df[locale])
        for key, count in brand_products[locale].items():
            for alias in brand_aliases(key):
                global_products[alias] += count
    for locale in locales:
        language = q.locales[locale].language
        accepted, rejected = select_brands(
            brand_products[locale],
            brand_display[locale],
            title_df[locale],
            q.brand,
            global_products,
            global_df,
        )
        kept, rejected_q = validate_brands_with_queries(
            accepted,
            queries[queries["product_locale"] == locale],
            q.brand,
            q.brand.compatibility_cues.get(language, ()),
            fetch_exact_titles,
        )
        rejected.update(rejected_q)
        vocab.brands[locale] = kept
        vocab.rejected_brands[locale] = dict(sorted(rejected.items()))
        brand_stats[locale] = {
            "catalogue_brands": len(brand_products[locale]),
            "brands_with_min_products": sum(
                1 for c in brand_products[locale].values() if c >= q.brand.min_products
            ),
            "accepted_surfaces": len(kept),
            "rejected_common_word": sum(r.startswith("common_word") for r in rejected.values()),
            "rejected_low_query_support": sum(r.startswith("low_query") for r in rejected.values()),
            "training_queries_used": int((queries["product_locale"] == locale).sum()),
        }
        # Typo-correction vocabulary: title document frequencies (pruned).
        vocab.word_counts[locale] = {w: c for w, c in sorted(title_df[locale].items()) if c >= 2}
        vocab.protected_terms[locale] = sorted(
            {
                token
                for key, count in brand_products[locale].items()
                if count >= q.brand.min_products
                for alias in brand_aliases(key)
                for token in alias.split()
            }
        )
    vocab.stats["brands"] = brand_stats

    surfaces = {s for loc in q.category.vocabulary_locales for s in vocab.brands.get(loc, {})}
    category_stats: dict[str, Any] = {}
    if q.category.enabled:
        entries, stats = build_categories(outputs.amazon_metadata, q.category, surfaces, 20_000)
        for locale in q.category.vocabulary_locales:
            vocab.categories[locale] = entries
            category_stats[locale] = stats
    vocab.stats["categories"] = category_stats
    vocab.stats["query_splits_used"] = list(q.vocabulary_query_splits)
    return vocab


def load_or_build_vocabulary(config: AppConfig, *, rebuild: bool = False) -> QueryVocabulary:
    """Return the cached vocabulary, rebuilding it if missing, stale or requested."""
    path = config.query.vocabulary_cache
    expected = vocabulary_fingerprint(config)
    if path.is_file() and not rebuild:
        try:
            vocab = QueryVocabulary.load(path)
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
            logger.warning("Ignoring unreadable vocabulary cache %s: %s", path, exc)
        else:
            if vocab.fingerprint == expected:
                return vocab
            logger.info("Vocabulary cache is stale (inputs or settings changed); rebuilding")
    if not rebuild and not config.query.build_vocabulary_if_missing:
        raise FileNotFoundError(
            f"No up-to-date query vocabulary at {path}; run scripts/build_query_vocabulary.py"
        )
    vocab = build_vocabulary(config)
    vocab.save(path)
    logger.info("Query vocabulary written to %s", path)
    return vocab
