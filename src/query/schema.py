"""Structured query representation (Pydantic v2).

Every extracted field is optional: when extraction is uncertain the field stays
``None`` / empty rather than being guessed. Models forbid unknown fields so typos
in downstream code fail loudly; later phases extend the schema by subclassing
(e.g. ``class RetrievalQuery(StructuredQuery): ...``) or by adding keys to
``processing_metadata.extensions``.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

PIPELINE_VERSION = "2.0.0"

PriceOperator = Literal["<", "<=", ">", ">=", "between"]
BrandRole = Literal["product", "compatibility"]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Correction(_Model):
    """One applied typo correction (the original token is always kept)."""

    original: str
    corrected: str
    similarity: float = Field(ge=0.0, le=1.0)
    edit_distance: int = Field(ge=1)
    candidate_frequency: int = Field(ge=1)
    confidence: float = Field(ge=0.0, le=1.0)


class TypoProposal(_Model):
    """A proposed correction with its scores and the decision taken.

    ``decision`` is ``applied`` or the reason for abstaining (``below_min_similarity``,
    ``ambiguous``, ``target_looks_misspelled``). Only applied proposals appear in
    ``StructuredQuery.corrected_terms`` and can change ``retrieval_query``.
    """

    original: str
    candidate: str
    similarity: float = Field(ge=0.0, le=1.0)
    edit_distance: int = Field(ge=1)
    candidate_frequency: int = Field(ge=1)
    runner_up: str | None = None
    runner_up_frequency: int | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    decision: str


class BrandMention(_Model):
    """A brand found in the query and validated against the product catalogue."""

    brand: str  # canonical display form, e.g. "Apple"
    brand_key: str  # normalised catalogue brand, e.g. "apple"
    matched_text: str
    role: BrandRole = "product"  # "compatibility" for "case *for samsung*"
    catalogue_products: int = Field(ge=0)
    query_support: float | None = Field(default=None, ge=0.0, le=1.0)


class CategoryMention(_Model):
    """A category phrase mapped onto the Amazon metadata category tree."""

    category: str
    category_path: str | None = None
    matched_phrase: str
    via_synonym: str | None = None
    role: BrandRole = "product"  # "compatibility" after "for"/"para": "case for laptop"
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    evidence: str = "phrase"  # e.g. multiword_phrase, synonym, single_word_head_modifier


class AttributeMention(_Model):
    """A product attribute with its exact surface text."""

    name: str
    value: str  # exact value as written (normalised query), e.g. "256gb"
    normalized_value: str | None = None  # e.g. "256 GB", or canonical colour "black"
    unit: str | None = None
    matched_text: str
    evidence: str | None = None  # why it was classified this way, e.g. "cue:ram"


class PriceIntent(_Model):
    """A price constraint expressed in the query."""

    min_price: float | None = Field(default=None, ge=0.0)
    max_price: float | None = Field(default=None, ge=0.0)
    currency: str | None = None  # ISO code only when written in the query
    price_operator: PriceOperator
    raw_price_expression: str

    @model_validator(mode="after")
    def _check_bounds(self) -> PriceIntent:
        if self.min_price is None and self.max_price is None:
            raise ValueError("a price intent needs min_price or max_price")
        if (
            self.min_price is not None
            and self.max_price is not None
            and self.min_price > self.max_price
        ):
            raise ValueError("min_price must not exceed max_price")
        return self


class ProcessingMetadata(_Model):
    """How the query was processed (deterministic; no timings)."""

    pipeline_version: str = PIPELINE_VERSION
    language_source: str
    language_confident: bool
    normalisation_steps: list[str] = Field(default_factory=list)
    components: dict[str, bool] = Field(default_factory=dict)  # component -> ran?
    skipped: dict[str, str] = Field(default_factory=dict)  # component -> reason
    warnings: list[str] = Field(default_factory=list)
    typo_proposals: list[TypoProposal] = Field(default_factory=list)  # applied and abstained
    vocabulary_fingerprint: str | None = None
    extensions: dict[str, Any] = Field(default_factory=dict)


class StructuredQuery(_Model):
    """Machine-readable interpretation of one search query.

    Query text representations:

    * ``original_query`` — exactly as typed, never modified;
    * ``normalised_query`` — normalised, uncorrected text (Phase 1 ``query_normalized``);
    * ``retrieval_query`` — the **primary** query for retrieval: the normalised text
      minus the price expression. Typo corrections never change it;
    * ``corrected_query_variant`` — optional **additional** query: the primary query with
      every confident typo correction applied. ``None`` when no correction qualifies.

    All structured signals (brands, categories, price, attributes) are extracted from
    the uncorrected text, so the original query stays the primary interpretation.
    """

    original_query: str
    normalised_query: str
    retrieval_query: str
    corrected_query_variant: str | None = None
    language: str
    locale: str | None = None
    corrected_terms: list[Correction] = Field(default_factory=list)
    brand: str | None = None
    brands: list[BrandMention] = Field(default_factory=list)
    category: str | None = None
    category_phrase: str | None = None
    category_path: str | None = None
    categories: list[CategoryMention] = Field(default_factory=list)
    min_price: float | None = None
    max_price: float | None = None
    currency: str | None = None
    price_operator: PriceOperator | None = None
    raw_price_expression: str | None = None
    attributes: list[AttributeMention] = Field(default_factory=list)
    # Candidate hard constraints (price, brand, attributes) — downstream decides.
    filters: dict[str, Any] = Field(default_factory=dict)
    # Soft signals for ranking only (e.g. category); never to be used as mandatory filters.
    hints: dict[str, Any] = Field(default_factory=dict)
    query_tokens: list[str] = Field(default_factory=list)
    processing_metadata: ProcessingMetadata

    def attribute_values(self, name: str) -> list[str]:
        """Return the values of every extracted attribute called ``name``."""
        return [a.value for a in self.attributes if a.name == name]

    @model_validator(mode="after")
    def _check_variant(self) -> StructuredQuery:
        if self.corrected_query_variant is not None:
            if not self.corrected_terms:
                raise ValueError("a corrected_query_variant requires applied corrections")
            if self.corrected_query_variant == self.retrieval_query:
                raise ValueError("corrected_query_variant must differ from retrieval_query")
        return self

    @model_validator(mode="after")
    def _check_price(self) -> StructuredQuery:
        if (
            self.min_price is not None
            and self.max_price is not None
            and self.min_price > self.max_price
        ):
            raise ValueError("min_price must not exceed max_price")
        if self.price_operator is None and (
            self.min_price is not None or self.max_price is not None
        ):
            raise ValueError("a price bound requires a price_operator")
        return self
