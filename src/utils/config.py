"""Central configuration loading for DISCovr.

Settings live in ``configs/config.yaml``. This module reads that file, applies
environment-variable overrides, resolves every path relative to the project
root with :mod:`pathlib`, and exposes the result as immutable dataclasses.

Typical use::

    from src.utils.config import get_config

    config = get_config()
    examples_path = config.data.esci.examples
"""

from __future__ import annotations

import math
import os
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

DEFAULT_PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_RELPATH: Path = Path("configs") / "config.yaml"

VALID_LOG_LEVELS: frozenset[str] = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})
VALID_LOG_FORMATS: frozenset[str] = frozenset({"text", "json"})

# Environment variable -> (section, key) in the YAML document.
ENV_OVERRIDES: dict[str, tuple[str, str]] = {
    "DISCOVR_SEED": ("project", "random_seed"),
    "DISCOVR_DATA_DIR": ("paths", "data_dir"),
    "DISCOVR_MODELS_DIR": ("paths", "models_dir"),
    "DISCOVR_EMBEDDING_MODEL": ("embedding", "model_name"),
    "DISCOVR_API_HOST": ("api", "host"),
    "DISCOVR_API_PORT": ("api", "port"),
    "DISCOVR_API_PRELOAD_LOCALES": ("api", "preload_locales"),
    "DISCOVR_LOG_LEVEL": ("logging", "level"),
    "DISCOVR_LOG_FORMAT": ("logging", "format"),
}


class ConfigError(RuntimeError):
    """Raised when the configuration file is missing, malformed or invalid."""


# --------------------------------------------------------------------------- #
# Configuration schema
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ProjectConfig:
    """Project identity and reproducibility settings."""

    name: str
    version: str
    description: str
    random_seed: int


@dataclass(frozen=True)
class PathsConfig:
    """Top-level project directories (all absolute)."""

    project_root: Path
    data_dir: Path
    models_dir: Path
    reports_dir: Path
    logs_dir: Path


@dataclass(frozen=True)
class EsciConfig:
    """Locations of the Amazon ESCI Shopping Queries dataset files."""

    dir: Path
    examples: Path
    products: Path
    sources: Path


@dataclass(frozen=True)
class AmazonReviewsConfig:
    """Locations of the Amazon Reviews 2023 dataset for one category."""

    category: str
    metadata_dir: Path
    reviews_dir: Path
    metadata_shard_count: int
    metadata_shard_template: str

    @property
    def metadata_shards(self) -> tuple[Path, ...]:
        """Expected metadata shard paths, derived from the shard template."""
        return tuple(
            self.metadata_dir
            / self.metadata_shard_template.format(index=i, total=self.metadata_shard_count)
            for i in range(self.metadata_shard_count)
        )


@dataclass(frozen=True)
class ProcessedOutputsConfig:
    """Absolute paths of the Phase 1 processed datasets."""

    esci_examples: Path
    esci_products: Path
    esci_query_splits: Path
    amazon_metadata: Path
    id_overlap: Path

    def all(self) -> dict[str, Path]:
        """Return every output path keyed by its configuration name."""
        return {
            "esci_examples": self.esci_examples,
            "esci_products": self.esci_products,
            "esci_query_splits": self.esci_query_splits,
            "amazon_metadata": self.amazon_metadata,
            "id_overlap": self.id_overlap,
        }


@dataclass(frozen=True)
class DataConfig:
    """Raw, processed and synthetic data locations."""

    raw_dir: Path
    processed_dir: Path
    synthetic_dir: Path
    esci: EsciConfig
    amazon_reviews: AmazonReviewsConfig
    outputs: ProcessedOutputsConfig
    reports_dir: Path


@dataclass(frozen=True)
class PreprocessingConfig:
    """Rules and tuning knobs for the Phase 1 preprocessing pipeline."""

    batch_size: int
    row_group_size: int
    validation_fraction: float
    searchable_text_max_chars: int
    relevance_gains: dict[str, float]
    overlap_title_jaccard_threshold: float
    brand_placeholders: frozenset[str]


DATASET_VERSIONS: frozenset[str] = frozenset({"full", "small"})


@dataclass(frozen=True)
class MetadataEnrichmentConfig:
    """Optional Amazon-metadata features for ESCI products (off by default).

    Only exact-ID matches in ``allowed_locales`` that are title-consistent may be
    used; ``availability_indicator`` names the 0/1 feature marking which products
    have metadata, so models can be compared with and without it (ablation).
    """

    enabled: bool
    allowed_locales: tuple[str, ...]
    require_title_consistent: bool
    availability_indicator: str


# Phase 7 offline A/B simulation: the variants are the existing Phase 5 ranking systems
# (same names as src.ranking.evaluation.SYSTEMS); no new ranking algorithm is defined here.
AB_VARIANTS: tuple[str, ...] = ("hybrid_rrf", "xgb_base", "xgb_personalized")
AB_UNITS: tuple[str, ...] = ("user", "session")
_EXPERIMENT_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,62}$")


@dataclass(frozen=True)
class ABExperimentConfig:
    """One simulated experiment: arms (existing ranking variants) and their traffic shares.

    ``allocation`` holds ``(variant, share)`` pairs in configuration order; shares are the
    configured weights normalised to sum to 1.
    """

    name: str
    control: str
    allocation: tuple[tuple[str, float], ...]

    @property
    def variants(self) -> tuple[str, ...]:
        """Arm names in configuration order."""
        return tuple(v for v, _ in self.allocation)


@dataclass(frozen=True)
class ABSimulationConfig:
    """Deterministic, offline assignment of simulated users / sessions to variants."""

    seed: int
    unit: str  # "user": all sessions of a simulated user share an arm; "session": per query
    experiments: tuple[ABExperimentConfig, ...]


@dataclass(frozen=True)
class MetadataAblationConfig:
    """Decision A3 ablation: extra training seeds for the robustness check.

    The primary comparison uses ``project.random_seed``. Each replicate seed retrains
    both configurations with another XGBoost random state and early-stopping split (the
    training data is unchanged), to show how much of an on/off difference is training
    variance. Empty = no replicates.
    """

    replicate_seeds: tuple[int, ...]


@dataclass(frozen=True)
class ExperimentsConfig:
    """Experiment protocol: datasets, reporting breakdowns and optional features.

    Phase 7 adds the offline experiment settings: output directories (reports and the
    ablation models), bootstrap resamples and the A/B simulation definitions.
    """

    primary_dataset: str
    smoke_test_dataset: str
    report_by: tuple[str, ...]
    metadata_enrichment: MetadataEnrichmentConfig
    reports_dir: Path
    models_dir: Path
    bootstrap_resamples: int
    ab_simulation: ABSimulationConfig
    metadata_ablation: MetadataAblationConfig


# --------------------------------------------------------------------------- #
# Query understanding (Phase 2)
# --------------------------------------------------------------------------- #
VALID_LANGUAGES: frozenset[str] = frozenset({"en", "es", "ja", "und"})
ATTRIBUTE_EXTRACTORS: frozenset[str] = frozenset(
    {"colour", "ram", "storage", "capacity", "size", "battery_capacity", "model_identifier"}
)
_CURRENCY_CODE_RE = re.compile(r"^[A-Z]{3}$")


@dataclass(frozen=True)
class LocaleQueryConfig:
    """Per-locale switches for language-sensitive processing."""

    language: str
    typo_correction: bool
    brand_extraction: bool
    category_extraction: bool


@dataclass(frozen=True)
class TypoConfig:
    """Typo-correction thresholds (see ``src/query/typo.py``)."""

    enabled: bool
    min_similarity: float
    min_token_length: int
    min_query_length: int
    max_edit_distance: int
    known_word_min_count: int
    candidate_min_count: int
    similarity_margin: float
    min_confidence: float
    misspelled_target_ratio: float


@dataclass(frozen=True)
class BrandConfig:
    """Brand-vocabulary construction and matching settings."""

    enabled: bool
    min_products: int
    min_surface_chars: int
    max_tokens: int
    min_brand_word_ratio: float
    validation_min_mentions: int
    validation_min_support: float
    blocklist: frozenset[str]
    compatibility_cues: dict[str, tuple[str, ...]]
    compatibility_suffixes: dict[str, tuple[str, ...]]


@dataclass(frozen=True)
class CategoryConfig:
    """Category-vocabulary construction and matching settings."""

    enabled: bool
    vocabulary_locales: tuple[str, ...]
    min_items: int
    max_tokens: int
    generic_terms: frozenset[str]
    synonyms: dict[str, str]
    excluded_node_patterns: tuple[re.Pattern[str], ...]
    min_confidence: float
    function_words: frozenset[str]


@dataclass(frozen=True)
class PriceConfig:
    """Price-intent extraction settings."""

    enabled: bool
    currency_symbols: dict[str, str]
    currency_words: dict[str, str]
    non_price_units: frozenset[str]
    age_context_words: frozenset[str]


@dataclass(frozen=True)
class AttributeConfig:
    """Product-attribute extraction settings."""

    enabled: bool
    extractors: tuple[str, ...]
    storage_min_gb: int
    ram_cues: frozenset[str]
    storage_cues: frozenset[str]
    model_series: tuple[str, ...]
    non_model_codes: frozenset[str]
    non_colour_phrases: dict[str, tuple[str, ...]]
    custom_patterns: dict[str, re.Pattern[str]]
    colours: dict[str, dict[str, str]]


@dataclass(frozen=True)
class QueryConfig:
    """Settings for the Phase 2 query-understanding engine."""

    vocabulary_cache: Path
    build_vocabulary_if_missing: bool
    vocabulary_query_splits: tuple[str, ...]
    default_language: str
    locales: dict[str, LocaleQueryConfig]
    build_corrected_variant: bool
    remove_price_from_retrieval_query: bool
    typo: TypoConfig
    brand: BrandConfig
    category: CategoryConfig
    price: PriceConfig
    attributes: AttributeConfig


# --------------------------------------------------------------------------- #
# Lexical retrieval (Phase 3)
# --------------------------------------------------------------------------- #
CORPUS_FIELDS: frozenset[str] = frozenset(
    {
        "product_title",
        "product_brand",
        "product_color",
        "product_bullet_point",
        "product_description",
    }
)
PRODUCT_SCOPES: frozenset[str] = frozenset({"all", "train_referenced"})
IDF_VARIANTS: frozenset[str] = frozenset({"lucene", "okapi"})
JAPANESE_MODES: frozenset[str] = frozenset({"runs", "runs+bigrams"})
MERGE_POLICIES: frozenset[str] = frozenset({"max_normalized", "original_only"})


@dataclass(frozen=True)
class BM25Params:
    """BM25 scoring parameters (applied at query time; no rebuild needed)."""

    k1: float
    b: float
    idf: str


@dataclass(frozen=True)
class CorpusConfig:
    """How product documents are built from the processed catalogue."""

    fields: tuple[str, ...]
    product_scope: str


@dataclass(frozen=True)
class RetrievalTokenizationConfig:
    """Index/query tokenisation (part of the index compatibility key)."""

    min_token_length: int
    split_compounds: bool
    split_alphanumeric: bool
    japanese_mode: str


@dataclass(frozen=True)
class IndexConfig:
    """Index persistence settings."""

    dir: Path
    build_batch_size: int
    max_cached_indexes: int
    verify_checksums_on_load: bool


@dataclass(frozen=True)
class SearchConfig:
    """Query execution and candidate merging."""

    candidate_depth: int
    use_corrected_variant: bool
    merge_policy: str
    corrected_weight: float
    apply_brand_filter: bool
    snippet_chars: int


@dataclass(frozen=True)
class RetrievalConfig:
    """Phase 3 BM25 retrieval settings."""

    locales: tuple[str, ...]
    default_top_k: int
    bm25: BM25Params
    corpus: CorpusConfig
    tokenization: RetrievalTokenizationConfig
    index: IndexConfig
    search: SearchConfig


# --------------------------------------------------------------------------- #
# Semantic retrieval and hybrid fusion (Phase 4)
# --------------------------------------------------------------------------- #
SEMANTIC_INDEX_TYPES: frozenset[str] = frozenset({"flat", "sq_fp16"})
FUSION_SOURCES: frozenset[str] = frozenset(
    {"bm25_original", "bm25_corrected", "semantic_original", "semantic_corrected"}
)


@dataclass(frozen=True)
class SemanticConfig:
    """Phase 4 semantic index and search settings."""

    model_revision: str
    max_seq_length: int
    encode_batch_size: int
    torch_threads: int
    build_workers: int
    chunk_size: int
    index_dir: Path
    index_types: dict[str, str]
    max_cached_indexes: int
    verify_checksums_on_load: bool
    candidate_depth: int
    use_corrected_variant: bool
    apply_brand_filter: bool


@dataclass(frozen=True)
class HybridConfig:
    """Reciprocal Rank Fusion settings."""

    rrf_k: float
    candidate_depth: int
    output_depth: int
    source_weights: dict[str, float]


@dataclass(frozen=True)
class EmbeddingConfig:
    """Sentence-embedding model settings.

    ``query_prefix`` / ``passage_prefix`` are the instruction prefixes the model
    was trained with (``"query: "`` / ``"passage: "`` for E5 models). Always build
    encoder inputs with :meth:`format_query` and :meth:`format_passage`.
    """

    model_name: str
    query_prefix: str
    passage_prefix: str
    cache_dir: Path

    def format_query(self, text: str) -> str:
        """Return ``text`` as an encoder input for a search query."""
        return f"{self.query_prefix}{text}"

    def format_passage(self, text: str) -> str:
        """Return ``text`` as an encoder input for a product document."""
        return f"{self.passage_prefix}{text}"


@dataclass(frozen=True)
class FaissConfig:
    """Vector index settings."""

    index_path: Path


USER_SEGMENTS: tuple[str, ...] = ("cold", "sparse", "established")
INTERACTION_TYPES: tuple[str, ...] = ("view", "click", "wishlist", "add_to_cart", "purchase")


@dataclass(frozen=True)
class PersonalizationConfig:
    """Phase 5 simulated users / interactions and cold-start policy."""

    interactions_dir: Path
    users_per_locale: dict[str, int]
    user_mix: dict[str, float]
    sparse_interactions: tuple[int, int]
    established_interactions: dict[str, float]
    preferred_brands: tuple[int, int]
    brand_sampling_exponent: float
    preference_strength: tuple[float, float]
    interaction_weights: dict[str, float]
    funnel_preferred: dict[str, float]
    funnel_other: dict[str, float]
    mean_gap_hours: float
    session_brand_match_share: float
    session_brand_top_n: int
    preference_gain_multiplier: float
    min_history_interactions: int


@dataclass(frozen=True)
class RankingEvaluationConfig:
    """Phase 5 evaluation settings."""

    bootstrap_resamples: int
    latency_queries: int


@dataclass(frozen=True)
class RankingConfig:
    """Phase 5 learning-to-rank settings."""

    dir: Path
    train_queries_per_locale: dict[str, int]
    candidate_chunk_queries: int
    early_stopping_fraction: float
    xgboost: dict[str, Any]
    evaluation: RankingEvaluationConfig
    # Amazon-metadata category features (Phase 1 decision A3) for this stage: True / False
    # override the project default, None follows experiments.metadata_enrichment.enabled.
    use_metadata_categories: bool | None = None


@dataclass(frozen=True)
class MLflowConfig:
    """Experiment tracking settings (local store; no tracking server).

    The default ``tracking_uri`` is a SQLite file ``<tracking_dir>/mlflow.db`` (MLflow 3.x
    refuses the plain-directory store by default); run artefacts go to ``artifact_dir``.
    ``MLFLOW_TRACKING_URI`` overrides the URI. ``experiment_name`` prefixes the names of
    the Phase 7 experiments (e.g. ``discovr-ab-simulation``).
    """

    tracking_dir: Path
    tracking_uri: str
    experiment_name: str
    artifact_dir: Path
    enabled: bool


@dataclass(frozen=True)
class APIConfig:
    """Model-serving settings (Phase 6 FastAPI application)."""

    host: str
    port: int
    reload: bool
    # Locales whose BM25 + semantic indexes are loaded at startup (others load lazily).
    preload_locales: tuple[str, ...] = ()
    results_per_query: int = 10
    max_query_chars: int = 200


@dataclass(frozen=True)
class LoggingConfig:
    """Logging settings."""

    level: str
    format: str
    console: bool
    log_file: Path
    max_bytes: int
    backup_count: int


@dataclass(frozen=True)
class AppConfig:
    """Fully resolved application configuration."""

    config_path: Path
    project: ProjectConfig
    paths: PathsConfig
    data: DataConfig
    preprocessing: PreprocessingConfig
    experiments: ExperimentsConfig
    query: QueryConfig
    retrieval: RetrievalConfig
    semantic: SemanticConfig
    hybrid: HybridConfig
    personalization: PersonalizationConfig
    ranking: RankingConfig
    embedding: EmbeddingConfig
    faiss: FaissConfig
    mlflow: MLflowConfig
    api: APIConfig
    logging: LoggingConfig

    @property
    def writable_directories(self) -> tuple[Path, ...]:
        """Directories the application writes to (never the raw-data directory)."""
        return (
            self.data.processed_dir,
            self.data.synthetic_dir,
            self.data.reports_dir,
            self.paths.models_dir,
            self.paths.reports_dir,
            self.paths.logs_dir,
            self.mlflow.tracking_dir,
        )

    def ensure_writable_directories(self) -> list[Path]:
        """Create any missing writable directories.

        Returns:
            The directories that were newly created.
        """
        created: list[Path] = []
        for directory in self.writable_directories:
            if not directory.exists():
                directory.mkdir(parents=True, exist_ok=True)
                created.append(directory)
        return created


# --------------------------------------------------------------------------- #
# Loading helpers
# --------------------------------------------------------------------------- #
def find_project_root() -> Path:
    """Return the project root, honouring ``DISCOVR_PROJECT_ROOT`` if set.

    Raises:
        ConfigError: If ``DISCOVR_PROJECT_ROOT`` points to a non-existent directory.
    """
    override = os.getenv("DISCOVR_PROJECT_ROOT")
    if not override:
        return DEFAULT_PROJECT_ROOT
    root = Path(override).expanduser().resolve()
    if not root.is_dir():
        raise ConfigError(f"DISCOVR_PROJECT_ROOT does not exist or is not a directory: {root}")
    return root


def _resolve_path(base: Path, value: str | os.PathLike[str]) -> Path:
    """Resolve ``value`` against ``base`` unless it is already absolute."""
    path = Path(value).expanduser()
    return (path if path.is_absolute() else base / path).resolve()


def _section(document: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    """Return a required mapping section from the YAML document."""
    section = document.get(name)
    if not isinstance(section, Mapping):
        raise ConfigError(f"Missing or invalid configuration section: '{name}'")
    return section


def _require[T](section: Mapping[str, Any], key: str, where: str, cast: Callable[[Any], T]) -> T:
    """Fetch and type-convert a required key, raising :class:`ConfigError` on failure."""
    if key not in section or section[key] is None:
        raise ConfigError(f"Missing required configuration key: '{where}.{key}'")
    try:
        return cast(section[key])
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"Invalid value for '{where}.{key}': {section[key]!r} ({exc})") from exc


def _to_bool(value: Any) -> bool:
    """Interpret YAML/env values such as ``true``, ``"1"`` or ``"no"`` as booleans."""
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    raise ValueError("expected a boolean")


def _read_yaml(config_path: Path) -> dict[str, Any]:
    """Read and parse the YAML configuration file."""
    if not config_path.is_file():
        raise ConfigError(f"Configuration file not found: {config_path}")
    try:
        with config_path.open("r", encoding="utf-8") as handle:
            document = yaml.safe_load(handle)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Could not parse configuration file {config_path}: {exc}") from exc
    except OSError as exc:
        raise ConfigError(f"Could not read configuration file {config_path}: {exc}") from exc
    if not isinstance(document, dict):
        raise ConfigError(f"Configuration file must contain a YAML mapping: {config_path}")
    return document


def _apply_env_overrides(document: dict[str, Any]) -> dict[str, Any]:
    """Overlay ``ENV_OVERRIDES`` values onto a copy of the YAML document."""
    merged = {
        name: dict(value) if isinstance(value, Mapping) else value
        for name, value in document.items()
    }
    for env_var, (section, key) in ENV_OVERRIDES.items():
        value = os.getenv(env_var)
        if value is None or value == "":
            continue
        target = merged.setdefault(section, {})
        if not isinstance(target, dict):
            raise ConfigError(f"Cannot apply {env_var}: section '{section}' is not a mapping")
        target[key] = value
    return merged


def _build_preprocessing(section: Mapping[str, Any]) -> PreprocessingConfig:
    """Validate the ``preprocessing`` section."""
    where = "preprocessing"
    gains_raw = _require(section, "relevance_gains", where, dict)
    try:
        gains = {str(label): float(value) for label, value in gains_raw.items()}
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"Invalid '{where}.relevance_gains': {exc}") from exc
    placeholders = _require(section, "brand_placeholders", where, list)

    cfg = PreprocessingConfig(
        batch_size=_require(section, "batch_size", where, int),
        row_group_size=_require(section, "row_group_size", where, int),
        validation_fraction=_require(section, "validation_fraction", where, float),
        searchable_text_max_chars=_require(section, "searchable_text_max_chars", where, int),
        relevance_gains=gains,
        overlap_title_jaccard_threshold=_require(
            section, "overlap_title_jaccard_threshold", where, float
        ),
        brand_placeholders=frozenset(str(p) for p in placeholders),
    )
    if cfg.batch_size < 1 or cfg.row_group_size < 1:
        raise ConfigError(f"'{where}.batch_size' and '{where}.row_group_size' must be >= 1")
    if not 0.0 < cfg.validation_fraction < 1.0:
        raise ConfigError(f"'{where}.validation_fraction' must be in (0, 1)")
    if not 0.0 <= cfg.overlap_title_jaccard_threshold <= 1.0:
        raise ConfigError(f"'{where}.overlap_title_jaccard_threshold' must be in [0, 1]")
    if set(gains) != {"E", "S", "C", "I"}:
        raise ConfigError(f"'{where}.relevance_gains' must define exactly E, S, C and I")
    return cfg


def _str_tuple(value: Any) -> tuple[str, ...]:
    """Convert a YAML list of strings to a tuple (rejecting scalars)."""
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ValueError("expected a list of strings")
    return tuple(value)


def _build_ab_simulation(section: Mapping[str, Any]) -> ABSimulationConfig:
    """Validate ``experiments.ab_simulation`` (variants must be existing ranking systems)."""
    where = "experiments.ab_simulation"
    unit = _require(section, "unit", where, str)
    if unit not in AB_UNITS:
        raise ConfigError(f"'{where}.unit' must be one of {list(AB_UNITS)}, got {unit!r}")
    raw = section.get("experiments")
    if not isinstance(raw, list) or not raw:
        raise ConfigError(f"'{where}.experiments' must be a non-empty list")
    experiments: list[ABExperimentConfig] = []
    for i, item in enumerate(raw):
        ewhere = f"{where}.experiments[{i}]"
        if not isinstance(item, Mapping):
            raise ConfigError(f"'{ewhere}' must be a mapping")
        name = _require(item, "name", ewhere, str)
        if not _EXPERIMENT_NAME_RE.match(name):
            raise ConfigError(
                f"'{ewhere}.name' must be lowercase letters, digits and '-', got {name!r}"
            )
        allocation = item.get("allocation")
        if not isinstance(allocation, Mapping) or len(allocation) < 2:
            raise ConfigError(f"'{ewhere}.allocation' must map at least two variants to weights")
        unknown = sorted(set(map(str, allocation)) - set(AB_VARIANTS))
        if unknown:
            raise ConfigError(
                f"'{ewhere}.allocation' has unknown variants {unknown}; "
                f"use existing ranking systems {list(AB_VARIANTS)}"
            )
        weights: dict[str, float] = {}
        for variant, weight in allocation.items():
            try:
                value = float(weight)
            except (TypeError, ValueError) as exc:
                raise ConfigError(f"'{ewhere}.allocation.{variant}' must be a number") from exc
            if not math.isfinite(value) or value <= 0:
                raise ConfigError(f"'{ewhere}.allocation.{variant}' must be > 0, got {weight!r}")
            weights[str(variant)] = value
        total = sum(weights.values())
        control = _require(item, "control", ewhere, str)
        if control not in weights:
            raise ConfigError(f"'{ewhere}.control' must be one of its variants {list(weights)}")
        experiments.append(
            ABExperimentConfig(
                name=name,
                control=control,
                allocation=tuple((v, w / total) for v, w in weights.items()),
            )
        )
    names = [e.name for e in experiments]
    if len(set(names)) != len(names):
        raise ConfigError(f"'{where}.experiments' names must be unique, got {names}")
    return ABSimulationConfig(
        seed=_require(section, "seed", where, int),
        unit=unit,
        experiments=tuple(experiments),
    )


def _build_metadata_ablation(section: Mapping[str, Any]) -> MetadataAblationConfig:
    """Validate ``experiments.metadata_ablation``."""
    where = "experiments.metadata_ablation"
    raw = section.get("replicate_seeds")
    if raw is None:
        raw = []
    if not isinstance(raw, list) or not all(
        isinstance(s, int) and not isinstance(s, bool) for s in raw
    ):
        raise ConfigError(f"'{where}.replicate_seeds' must be a list of integers")
    if len(set(raw)) != len(raw):
        raise ConfigError(f"'{where}.replicate_seeds' must not repeat seeds, got {raw}")
    return MetadataAblationConfig(replicate_seeds=tuple(raw))


def _build_experiments(
    section: Mapping[str, Any], reports_dir: Path, models_dir: Path
) -> ExperimentsConfig:
    """Validate the ``experiments`` section."""
    where = "experiments"
    enrich_s = _section(section, "metadata_enrichment")
    enrich_where = f"{where}.metadata_enrichment"
    cfg = ExperimentsConfig(
        primary_dataset=_require(section, "primary_dataset", where, str),
        smoke_test_dataset=_require(section, "smoke_test_dataset", where, str),
        report_by=_require(section, "report_by", where, _str_tuple),
        metadata_enrichment=MetadataEnrichmentConfig(
            enabled=_require(enrich_s, "enabled", enrich_where, _to_bool),
            allowed_locales=_require(enrich_s, "allowed_locales", enrich_where, _str_tuple),
            require_title_consistent=_require(
                enrich_s, "require_title_consistent", enrich_where, _to_bool
            ),
            availability_indicator=_require(enrich_s, "availability_indicator", enrich_where, str),
        ),
        reports_dir=_resolve_path(reports_dir, _require(section, "reports_subdir", where, str)),
        models_dir=_resolve_path(models_dir, _require(section, "models_subdir", where, str)),
        bootstrap_resamples=_require(section, "bootstrap_resamples", where, _positive_int),
        ab_simulation=_build_ab_simulation(_section(section, "ab_simulation")),
        metadata_ablation=_build_metadata_ablation(_section(section, "metadata_ablation")),
    )
    for key in ("primary_dataset", "smoke_test_dataset"):
        if getattr(cfg, key) not in DATASET_VERSIONS:
            raise ConfigError(f"'{where}.{key}' must be one of {sorted(DATASET_VERSIONS)}")
    if not cfg.report_by:
        raise ConfigError(f"'{where}.report_by' must list at least one column")
    if not cfg.metadata_enrichment.allowed_locales:
        raise ConfigError(f"'{enrich_where}.allowed_locales' must not be empty")
    return cfg


def _str_map(value: Any) -> dict[str, str]:
    """Convert a YAML mapping to ``dict[str, str]`` (keys and values as strings)."""
    if not isinstance(value, Mapping):
        raise ValueError("expected a mapping")
    return {str(k): str(v) for k, v in value.items()}


def _lower_set(value: Any) -> frozenset[str]:
    """Convert a YAML list to a frozenset of case-folded strings."""
    return frozenset(item.casefold() for item in _str_tuple(value))


def _unit_interval(value: Any) -> float:
    """Parse a float in [0, 1]."""
    number = float(value)
    if not 0.0 <= number <= 1.0:
        raise ValueError("must be between 0 and 1")
    return number


def _positive_int(value: Any) -> int:
    """Parse an integer >= 1 (booleans rejected)."""
    if isinstance(value, bool):
        raise ValueError("expected an integer")
    number = int(value)
    if number < 1:
        raise ValueError("must be >= 1")
    return number


def _regex_tuple(value: Any) -> tuple[re.Pattern[str], ...]:
    """Compile a YAML list of case-insensitive regular expressions."""
    try:
        return tuple(re.compile(p, re.IGNORECASE) for p in _str_tuple(value))
    except re.error as exc:
        raise ValueError(f"invalid regular expression: {exc}") from exc


def _currency_map(value: Any) -> dict[str, str]:
    """Parse a mapping of symbols/words to ISO 4217-style currency codes."""
    mapping = {k.casefold(): v for k, v in _str_map(value).items()}
    bad = sorted(v for v in mapping.values() if not _CURRENCY_CODE_RE.match(v))
    if bad:
        raise ValueError(f"currency codes must be three upper-case letters: {bad}")
    return mapping


def _build_query(section: Mapping[str, Any], models_dir: Path) -> QueryConfig:
    """Validate the ``query`` section."""
    w = "query"
    splits = _require(section, "vocabulary_query_splits", w, _str_tuple)
    forbidden = sorted(set(splits) & {"test", "validation", "excluded"})
    if forbidden or not splits:
        raise ConfigError(
            f"'{w}.vocabulary_query_splits' must be non-empty and may not include {forbidden}: "
            "vocabularies are built from training queries only"
        )
    default_language = _require(section, "default_language", w, str)
    if default_language not in VALID_LANGUAGES:
        raise ConfigError(f"'{w}.default_language' must be one of {sorted(VALID_LANGUAGES)}")

    locales_s = _section(section, "locales")
    locales: dict[str, LocaleQueryConfig] = {}
    for locale, raw in locales_s.items():
        lw = f"{w}.locales.{locale}"
        if not isinstance(raw, Mapping):
            raise ConfigError(f"'{lw}' must be a mapping")
        locales[str(locale)] = LocaleQueryConfig(
            language=_require(raw, "language", lw, str),
            typo_correction=_require(raw, "typo_correction", lw, _to_bool),
            brand_extraction=_require(raw, "brand_extraction", lw, _to_bool),
            category_extraction=_require(raw, "category_extraction", lw, _to_bool),
        )
        if locales[str(locale)].language not in VALID_LANGUAGES:
            raise ConfigError(f"'{lw}.language' must be one of {sorted(VALID_LANGUAGES)}")
    if not locales:
        raise ConfigError(f"'{w}.locales' must define at least one locale")
    retrieval_s = _section(section, "retrieval_query")

    tw = f"{w}.typo"
    typo_s = _section(section, "typo")
    typo = TypoConfig(
        enabled=_require(typo_s, "enabled", tw, _to_bool),
        min_similarity=_require(typo_s, "min_similarity", tw, _unit_interval),
        min_token_length=_require(typo_s, "min_token_length", tw, _positive_int),
        min_query_length=_require(typo_s, "min_query_length", tw, _positive_int),
        max_edit_distance=_require(typo_s, "max_edit_distance", tw, _positive_int),
        known_word_min_count=_require(typo_s, "known_word_min_count", tw, _positive_int),
        candidate_min_count=_require(typo_s, "candidate_min_count", tw, _positive_int),
        similarity_margin=_require(typo_s, "similarity_margin", tw, _unit_interval),
        min_confidence=_require(typo_s, "min_confidence", tw, _unit_interval),
        misspelled_target_ratio=_require(typo_s, "misspelled_target_ratio", tw, float),
    )
    if typo.min_confidence <= 0.5:
        raise ConfigError(f"'{tw}.min_confidence' must be > 0.5 (the best must beat the runner-up)")
    if typo.misspelled_target_ratio <= 1.0:
        raise ConfigError(f"'{tw}.misspelled_target_ratio' must be > 1")

    bw = f"{w}.brand"
    brand_s = _section(section, "brand")
    cues_s = _section(brand_s, "compatibility_cues")
    suffix_s = _section(brand_s, "compatibility_suffixes")
    brand = BrandConfig(
        enabled=_require(brand_s, "enabled", bw, _to_bool),
        min_products=_require(brand_s, "min_products", bw, _positive_int),
        min_surface_chars=_require(brand_s, "min_surface_chars", bw, _positive_int),
        max_tokens=_require(brand_s, "max_tokens", bw, _positive_int),
        min_brand_word_ratio=_require(brand_s, "min_brand_word_ratio", bw, _unit_interval),
        validation_min_mentions=_require(brand_s, "validation_min_mentions", bw, _positive_int),
        validation_min_support=_require(brand_s, "validation_min_support", bw, _unit_interval),
        blocklist=_require(brand_s, "blocklist", bw, _lower_set),
        compatibility_cues={
            str(lang): _require(cues_s, lang, f"{bw}.compatibility_cues", _str_tuple)
            for lang in cues_s
        },
        compatibility_suffixes={
            str(lang): _require(suffix_s, lang, f"{bw}.compatibility_suffixes", _str_tuple)
            for lang in suffix_s
        },
    )

    cw = f"{w}.category"
    cat_s = _section(section, "category")
    category = CategoryConfig(
        enabled=_require(cat_s, "enabled", cw, _to_bool),
        vocabulary_locales=_require(cat_s, "vocabulary_locales", cw, _str_tuple),
        min_items=_require(cat_s, "min_items", cw, _positive_int),
        max_tokens=_require(cat_s, "max_tokens", cw, _positive_int),
        generic_terms=_require(cat_s, "generic_terms", cw, _lower_set),
        excluded_node_patterns=_require(cat_s, "excluded_node_patterns", cw, _regex_tuple),
        min_confidence=_require(cat_s, "min_confidence", cw, _unit_interval),
        function_words=_require(cat_s, "function_words", cw, _lower_set),
        synonyms={
            k.casefold(): v.casefold() for k, v in _require(cat_s, "synonyms", cw, _str_map).items()
        },
    )

    pw = f"{w}.price"
    price_s = _section(section, "price")
    price = PriceConfig(
        enabled=_require(price_s, "enabled", pw, _to_bool),
        currency_symbols=_require(price_s, "currency_symbols", pw, _currency_map),
        currency_words=_require(price_s, "currency_words", pw, _currency_map),
        non_price_units=_require(price_s, "non_price_units", pw, _lower_set),
        age_context_words=_require(price_s, "age_context_words", pw, _lower_set),
    )

    aw = f"{w}.attributes"
    attr_s = _section(section, "attributes")
    extractors = _require(attr_s, "extractors", aw, _str_tuple)
    unknown = sorted(set(extractors) - ATTRIBUTE_EXTRACTORS)
    if unknown:
        raise ConfigError(f"'{aw}.extractors' has unknown extractors {unknown}")
    patterns: dict[str, re.Pattern[str]] = {}
    for name, pattern in _require(attr_s, "custom_patterns", aw, _str_map).items():
        if name in ATTRIBUTE_EXTRACTORS:
            raise ConfigError(f"'{aw}.custom_patterns.{name}' clashes with a built-in extractor")
        try:
            patterns[name] = re.compile(pattern)
        except re.error as exc:
            raise ConfigError(f"'{aw}.custom_patterns.{name}' is not a valid regex: {exc}") from exc
    colours_s = _section(attr_s, "colours")
    ncp_s = _section(attr_s, "non_colour_phrases")
    for lang in ncp_s:
        if lang not in VALID_LANGUAGES:
            raise ConfigError(f"'{aw}.non_colour_phrases.{lang}' is not a known language")
    colours: dict[str, dict[str, str]] = {}
    for lang in colours_s:
        if lang not in VALID_LANGUAGES:
            raise ConfigError(f"'{aw}.colours.{lang}' is not a known language")
        colours[str(lang)] = {
            k.casefold(): v for k, v in _require(colours_s, lang, f"{aw}.colours", _str_map).items()
        }
    attributes = AttributeConfig(
        enabled=_require(attr_s, "enabled", aw, _to_bool),
        extractors=extractors,
        storage_min_gb=_require(attr_s, "storage_min_gb", aw, _positive_int),
        ram_cues=_require(attr_s, "ram_cues", aw, _lower_set),
        storage_cues=_require(attr_s, "storage_cues", aw, _lower_set),
        model_series=tuple(s.casefold() for s in _require(attr_s, "model_series", aw, _str_tuple)),
        non_model_codes=_require(attr_s, "non_model_codes", aw, _lower_set),
        non_colour_phrases={
            str(lang): tuple(
                p.casefold() for p in _require(ncp_s, lang, f"{aw}.non_colour_phrases", _str_tuple)
            )
            for lang in ncp_s
        },
        custom_patterns=patterns,
        colours=colours,
    )

    return QueryConfig(
        vocabulary_cache=_resolve_path(models_dir, _require(section, "vocabulary_cache", w, str)),
        build_vocabulary_if_missing=_require(section, "build_vocabulary_if_missing", w, _to_bool),
        vocabulary_query_splits=splits,
        default_language=default_language,
        locales=locales,
        build_corrected_variant=_require(
            retrieval_s, "build_corrected_variant", f"{w}.retrieval_query", _to_bool
        ),
        remove_price_from_retrieval_query=_require(
            retrieval_s, "remove_price_expressions", f"{w}.retrieval_query", _to_bool
        ),
        typo=typo,
        brand=brand,
        category=category,
        price=price,
        attributes=attributes,
    )


def _choice(allowed: frozenset[str]) -> Callable[[Any], str]:
    """Cast to ``str`` and check membership of ``allowed``."""

    def cast(value: Any) -> str:
        text = str(value)
        if text not in allowed:
            raise ValueError(f"must be one of {sorted(allowed)}")
        return text

    return cast


def _build_retrieval(
    section: Mapping[str, Any], models_dir: Path, locales: set[str]
) -> RetrievalConfig:
    """Validate the ``retrieval`` section."""
    w = "retrieval"
    retrieval_locales = _require(section, "locales", w, _str_tuple)
    unknown = sorted(set(retrieval_locales) - locales)
    if not retrieval_locales or unknown:
        raise ConfigError(f"'{w}.locales' must be non-empty and known locales; unknown: {unknown}")
    bw, cw, tw, iw, sw = (f"{w}.{n}" for n in ("bm25", "corpus", "tokenization", "index", "search"))
    bm25_s, corpus_s = _section(section, "bm25"), _section(section, "corpus")
    tok_s, index_s, search_s = (_section(section, n) for n in ("tokenization", "index", "search"))

    bm25 = BM25Params(
        k1=_require(bm25_s, "k1", bw, float),
        b=_require(bm25_s, "b", bw, _unit_interval),
        idf=_require(bm25_s, "idf", bw, _choice(IDF_VARIANTS)),
    )
    if bm25.k1 < 0:
        raise ConfigError(f"'{bw}.k1' must be >= 0")
    fields = _require(corpus_s, "fields", cw, _str_tuple)
    bad = sorted(set(fields) - CORPUS_FIELDS)
    if not fields or bad or len(set(fields)) != len(fields):
        raise ConfigError(f"'{cw}.fields' must be distinct names from {sorted(CORPUS_FIELDS)}")
    if "product_title" not in fields:
        raise ConfigError(f"'{cw}.fields' must include product_title")
    corpus = CorpusConfig(
        fields=fields,
        product_scope=_require(corpus_s, "product_scope", cw, _choice(PRODUCT_SCOPES)),
    )
    tokenization = RetrievalTokenizationConfig(
        min_token_length=_require(tok_s, "min_token_length", tw, _positive_int),
        split_compounds=_require(tok_s, "split_compounds", tw, _to_bool),
        split_alphanumeric=_require(tok_s, "split_alphanumeric", tw, _to_bool),
        japanese_mode=_require(tok_s, "japanese_mode", tw, _choice(JAPANESE_MODES)),
    )
    index = IndexConfig(
        dir=_resolve_path(models_dir, _require(index_s, "dir", iw, str)),
        build_batch_size=_require(index_s, "build_batch_size", iw, _positive_int),
        max_cached_indexes=_require(index_s, "max_cached_indexes", iw, _positive_int),
        verify_checksums_on_load=_require(index_s, "verify_checksums_on_load", iw, _to_bool),
    )
    search = SearchConfig(
        candidate_depth=_require(search_s, "candidate_depth", sw, _positive_int),
        use_corrected_variant=_require(search_s, "use_corrected_variant", sw, _to_bool),
        merge_policy=_require(search_s, "merge_policy", sw, _choice(MERGE_POLICIES)),
        corrected_weight=_require(search_s, "corrected_weight", sw, _unit_interval),
        apply_brand_filter=_require(search_s, "apply_brand_filter", sw, _to_bool),
        snippet_chars=_require(search_s, "snippet_chars", sw, _positive_int),
    )
    cfg = RetrievalConfig(
        locales=retrieval_locales,
        default_top_k=_require(section, "default_top_k", w, _positive_int),
        bm25=bm25,
        corpus=corpus,
        tokenization=tokenization,
        index=index,
        search=search,
    )
    if cfg.default_top_k > cfg.search.candidate_depth:
        raise ConfigError(f"'{w}.default_top_k' must not exceed '{sw}.candidate_depth'")
    return cfg


def _build_semantic(
    section: Mapping[str, Any], models_dir: Path, locales: tuple[str, ...]
) -> SemanticConfig:
    """Validate the ``semantic`` section."""
    w = "semantic"
    index_s, search_s = _section(section, "index"), _section(section, "search")
    types = _require(index_s, "types", f"{w}.index", _str_map)
    missing = sorted(set(locales) - set(types))
    bad = sorted(set(types.values()) - SEMANTIC_INDEX_TYPES)
    if missing or bad:
        raise ConfigError(
            f"'{w}.index.types' must give one of {sorted(SEMANTIC_INDEX_TYPES)} for every "
            f"retrieval locale; missing {missing}, invalid {bad}"
        )
    cfg = SemanticConfig(
        model_revision=_require(section, "model_revision", w, str),
        max_seq_length=_require(section, "max_seq_length", w, _positive_int),
        encode_batch_size=_require(section, "encode_batch_size", w, _positive_int),
        torch_threads=_require(section, "torch_threads", w, _positive_int),
        build_workers=_require(section, "build_workers", w, _positive_int),
        chunk_size=_require(section, "chunk_size", w, _positive_int),
        index_dir=_resolve_path(models_dir, _require(index_s, "dir", f"{w}.index", str)),
        index_types=types,
        max_cached_indexes=_require(index_s, "max_cached_indexes", f"{w}.index", _positive_int),
        verify_checksums_on_load=_require(
            index_s, "verify_checksums_on_load", f"{w}.index", _to_bool
        ),
        candidate_depth=_require(search_s, "candidate_depth", f"{w}.search", _positive_int),
        use_corrected_variant=_require(search_s, "use_corrected_variant", f"{w}.search", _to_bool),
        apply_brand_filter=_require(search_s, "apply_brand_filter", f"{w}.search", _to_bool),
    )
    if cfg.max_seq_length > 512:
        raise ConfigError(f"'{w}.max_seq_length' must be <= 512 (model limit)")
    return cfg


def _build_hybrid(section: Mapping[str, Any]) -> HybridConfig:
    """Validate the ``hybrid`` section."""
    w = "hybrid"
    raw = _require(section, "source_weights", w, _str_map)
    try:
        weights = {k: float(v) for k, v in raw.items()}
    except ValueError as exc:
        raise ConfigError(f"'{w}.source_weights' must be numbers: {exc}") from exc
    if set(weights) != FUSION_SOURCES or any(v < 0 for v in weights.values()):
        raise ConfigError(
            f"'{w}.source_weights' must give a non-negative weight for each of "
            f"{sorted(FUSION_SOURCES)}"
        )
    cfg = HybridConfig(
        rrf_k=_require(section, "rrf_k", w, float),
        candidate_depth=_require(section, "candidate_depth", w, _positive_int),
        output_depth=_require(section, "output_depth", w, _positive_int),
        source_weights=weights,
    )
    if cfg.rrf_k < 0:
        raise ConfigError(f"'{w}.rrf_k' must be >= 0")
    return cfg


def _float_map(value: Any, where: str) -> dict[str, float]:
    if not isinstance(value, Mapping):
        raise ConfigError(f"'{where}' must be a mapping")
    try:
        return {str(k): float(v) for k, v in value.items()}
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"'{where}' values must be numbers: {exc}") from exc


def _locale_counts(value: Any, where: str, locales: tuple[str, ...]) -> dict[str, int]:
    counts = {k: int(v) for k, v in _float_map(value, where).items()}
    if set(counts) != set(locales) or any(v < 1 for v in counts.values()):
        raise ConfigError(f"'{where}' must give a positive count for each of {list(locales)}")
    return counts


def _int_range(value: Any, where: str, low: int = 0) -> tuple[int, int]:
    if not isinstance(value, Sequence) or isinstance(value, str) or len(value) != 2:
        raise ConfigError(f"'{where}' must be a [min, max] pair")
    lo, hi = int(value[0]), int(value[1])
    if not low <= lo <= hi:
        raise ConfigError(f"'{where}' must satisfy {low} <= min <= max")
    return lo, hi


def _distribution(value: Any, where: str, keys: Sequence[str]) -> dict[str, float]:
    dist = _float_map(value, where)
    if set(dist) != set(keys) or any(v < 0 for v in dist.values()):
        raise ConfigError(f"'{where}' must give a non-negative value for each of {list(keys)}")
    if abs(sum(dist.values()) - 1.0) > 1e-6:
        raise ConfigError(f"'{where}' must sum to 1")
    return {k: dist[k] for k in keys}


def _build_personalization(
    section: Mapping[str, Any], synthetic_dir: Path, locales: tuple[str, ...]
) -> PersonalizationConfig:
    """Validate the ``personalization`` section (simulated users and interactions)."""
    w = "personalization"
    strength = _require(section, "preference_strength", w, list)
    if len(strength) != 2 or not 0 <= float(strength[0]) <= float(strength[1]) <= 1:
        raise ConfigError(f"'{w}.preference_strength' must be [low, high] within [0, 1]")
    established = _float_map(
        _require(section, "established_interactions", w, dict), f"{w}.established_interactions"
    )
    if set(established) != {"median", "sigma", "min", "max"} or not (
        1 <= established["min"] <= established["median"] <= established["max"]
        and established["sigma"] >= 0
    ):
        raise ConfigError(
            f"'{w}.established_interactions' needs median, sigma >= 0, min, max with "
            "1 <= min <= median <= max"
        )
    weights = _float_map(
        _require(section, "interaction_weights", w, dict), f"{w}.interaction_weights"
    )
    if set(weights) != set(INTERACTION_TYPES) or any(v <= 0 for v in weights.values()):
        raise ConfigError(
            f"'{w}.interaction_weights' must give a positive weight for each of "
            f"{list(INTERACTION_TYPES)}"
        )
    cfg = PersonalizationConfig(
        interactions_dir=_resolve_path(
            synthetic_dir, _require(section, "interactions_dir", w, str)
        ),
        users_per_locale=_locale_counts(
            _require(section, "users_per_locale", w, dict), f"{w}.users_per_locale", locales
        ),
        user_mix=_distribution(
            _require(section, "user_mix", w, dict), f"{w}.user_mix", USER_SEGMENTS
        ),
        sparse_interactions=_int_range(
            _require(section, "sparse_interactions", w, list), f"{w}.sparse_interactions", 1
        ),
        established_interactions=established,
        preferred_brands=_int_range(
            _require(section, "preferred_brands", w, list), f"{w}.preferred_brands", 1
        ),
        brand_sampling_exponent=_require(section, "brand_sampling_exponent", w, float),
        preference_strength=(float(strength[0]), float(strength[1])),
        interaction_weights={k: weights[k] for k in INTERACTION_TYPES},
        funnel_preferred=_distribution(
            _require(section, "funnel_preferred", w, dict),
            f"{w}.funnel_preferred",
            INTERACTION_TYPES,
        ),
        funnel_other=_distribution(
            _require(section, "funnel_other", w, dict), f"{w}.funnel_other", INTERACTION_TYPES
        ),
        mean_gap_hours=_require(section, "mean_gap_hours", w, float),
        session_brand_match_share=_require(section, "session_brand_match_share", w, _unit_interval),
        session_brand_top_n=_require(section, "session_brand_top_n", w, _positive_int),
        preference_gain_multiplier=_require(section, "preference_gain_multiplier", w, float),
        min_history_interactions=_require(section, "min_history_interactions", w, _positive_int),
    )
    if cfg.sparse_interactions[1] >= established["min"]:
        raise ConfigError(f"'{w}.sparse_interactions' must stay below established_interactions.min")
    if cfg.preference_gain_multiplier < 1 or cfg.mean_gap_hours <= 0:
        raise ConfigError(f"'{w}': preference_gain_multiplier >= 1 and mean_gap_hours > 0")
    return cfg


XGB_REQUIRED = frozenset({"objective", "n_estimators", "learning_rate", "max_depth"})


def _build_ranking(
    section: Mapping[str, Any], models_dir: Path, locales: tuple[str, ...]
) -> RankingConfig:
    """Validate the ``ranking`` section (XGBRanker and evaluation)."""
    w = "ranking"
    xgb = dict(_require(section, "xgboost", w, dict))
    missing = sorted(XGB_REQUIRED - set(xgb))
    if missing:
        raise ConfigError(f"'{w}.xgboost' is missing {missing}")
    if not str(xgb["objective"]).startswith("rank:"):
        raise ConfigError(f"'{w}.xgboost.objective' must be a ranking objective (rank:*)")
    ev = _section(section, "evaluation")
    fraction = _require(section, "early_stopping_fraction", w, _unit_interval)
    if not 0 < fraction < 0.5:
        raise ConfigError(f"'{w}.early_stopping_fraction' must be in (0, 0.5)")
    return RankingConfig(
        dir=_resolve_path(models_dir, _require(section, "dir", w, str)),
        train_queries_per_locale=_locale_counts(
            _require(section, "train_queries_per_locale", w, dict),
            f"{w}.train_queries_per_locale",
            locales,
        ),
        candidate_chunk_queries=_require(section, "candidate_chunk_queries", w, _positive_int),
        early_stopping_fraction=fraction,
        xgboost=xgb,
        evaluation=RankingEvaluationConfig(
            bootstrap_resamples=_require(
                ev, "bootstrap_resamples", f"{w}.evaluation", _positive_int
            ),
            latency_queries=_require(ev, "latency_queries", f"{w}.evaluation", int),
        ),
        use_metadata_categories=_optional_bool(section, "use_metadata_categories", w),
    )


def _optional_bool(section: Mapping[str, Any], key: str, where: str) -> bool | None:
    """A key that must be present but may be ``null`` (= inherit a default)."""
    if key not in section:
        raise ConfigError(f"Missing required configuration key: '{where}.{key}'")
    if section[key] is None:
        return None
    try:
        return _to_bool(section[key])
    except ValueError as exc:
        raise ConfigError(f"Invalid value for '{where}.{key}': {section[key]!r} ({exc})") from exc


def _build_config(document: Mapping[str, Any], root: Path, config_path: Path) -> AppConfig:
    """Validate the merged document and build an :class:`AppConfig`."""
    project_s = _section(document, "project")
    paths_s = _section(document, "paths")
    data_s = _section(document, "data")
    esci_s = _section(data_s, "esci")
    reviews_s = _section(data_s, "amazon_reviews")
    embedding_s = _section(document, "embedding")
    faiss_s = _section(document, "faiss")
    mlflow_s = _section(document, "mlflow")
    api_s = _section(document, "api")
    logging_s = _section(document, "logging")

    project = ProjectConfig(
        name=_require(project_s, "name", "project", str),
        version=_require(project_s, "version", "project", str),
        description=str(project_s.get("description", "")),
        random_seed=_require(project_s, "random_seed", "project", int),
    )
    if not 0 <= project.random_seed < 2**32:
        raise ConfigError("'project.random_seed' must be in the range [0, 2**32)")

    paths = PathsConfig(
        project_root=root,
        data_dir=_resolve_path(root, _require(paths_s, "data_dir", "paths", str)),
        models_dir=_resolve_path(root, _require(paths_s, "models_dir", "paths", str)),
        reports_dir=_resolve_path(root, _require(paths_s, "reports_dir", "paths", str)),
        logs_dir=_resolve_path(root, _require(paths_s, "logs_dir", "paths", str)),
    )

    data_dir = paths.data_dir
    esci_dir = _resolve_path(data_dir, _require(esci_s, "dir", "data.esci", str))
    esci = EsciConfig(
        dir=esci_dir,
        examples=esci_dir / _require(esci_s, "examples_file", "data.esci", str),
        products=esci_dir / _require(esci_s, "products_file", "data.esci", str),
        sources=esci_dir / _require(esci_s, "sources_file", "data.esci", str),
    )

    shard_count = _require(reviews_s, "metadata_shard_count", "data.amazon_reviews", int)
    if shard_count < 1:
        raise ConfigError("'data.amazon_reviews.metadata_shard_count' must be >= 1")
    amazon_reviews = AmazonReviewsConfig(
        category=_require(reviews_s, "category", "data.amazon_reviews", str),
        metadata_dir=_resolve_path(
            data_dir, _require(reviews_s, "metadata_dir", "data.amazon_reviews", str)
        ),
        reviews_dir=_resolve_path(
            data_dir, _require(reviews_s, "reviews_dir", "data.amazon_reviews", str)
        ),
        metadata_shard_count=shard_count,
        metadata_shard_template=_require(
            reviews_s, "metadata_shard_template", "data.amazon_reviews", str
        ),
    )

    processed_dir = _resolve_path(data_dir, _require(data_s, "processed_dir", "data", str))
    outputs_s = _section(data_s, "outputs")
    outputs = ProcessedOutputsConfig(
        **{
            name: _resolve_path(processed_dir, _require(outputs_s, name, "data.outputs", str))
            for name in (
                "esci_examples",
                "esci_products",
                "esci_query_splits",
                "amazon_metadata",
                "id_overlap",
            )
        }
    )
    data = DataConfig(
        raw_dir=_resolve_path(data_dir, _require(data_s, "raw_dir", "data", str)),
        processed_dir=processed_dir,
        synthetic_dir=_resolve_path(data_dir, _require(data_s, "synthetic_dir", "data", str)),
        esci=esci,
        amazon_reviews=amazon_reviews,
        outputs=outputs,
        reports_dir=_resolve_path(
            paths.reports_dir, _require(data_s, "reports_subdir", "data", str)
        ),
    )

    preprocessing = _build_preprocessing(_section(document, "preprocessing"))
    experiments = _build_experiments(
        _section(document, "experiments"), paths.reports_dir, paths.models_dir
    )

    embedding = EmbeddingConfig(
        model_name=_require(embedding_s, "model_name", "embedding", str),
        query_prefix=_require(embedding_s, "query_prefix", "embedding", str),
        passage_prefix=_require(embedding_s, "passage_prefix", "embedding", str),
        cache_dir=_resolve_path(
            paths.models_dir, _require(embedding_s, "cache_dir", "embedding", str)
        ),
    )

    faiss = FaissConfig(
        index_path=_resolve_path(paths.models_dir, _require(faiss_s, "index_path", "faiss", str)),
    )

    tracking_dir = _resolve_path(root, _require(mlflow_s, "tracking_dir", "mlflow", str))
    default_uri = "sqlite:///" + (tracking_dir / "mlflow.db").as_posix()
    mlflow = MLflowConfig(
        tracking_dir=tracking_dir,
        tracking_uri=os.getenv("MLFLOW_TRACKING_URI") or default_uri,
        experiment_name=_require(mlflow_s, "experiment_name", "mlflow", str),
        artifact_dir=_resolve_path(
            tracking_dir, _require(mlflow_s, "artifact_subdir", "mlflow", str)
        ),
        enabled=_require(mlflow_s, "enabled", "mlflow", _to_bool),
    )

    level = _require(logging_s, "level", "logging", str).upper()
    if level not in VALID_LOG_LEVELS:
        raise ConfigError(f"'logging.level' must be one of {sorted(VALID_LOG_LEVELS)}")
    log_format = _require(logging_s, "format", "logging", str).lower()
    if log_format not in VALID_LOG_FORMATS:
        raise ConfigError(f"'logging.format' must be one of {sorted(VALID_LOG_FORMATS)}")
    logging_cfg = LoggingConfig(
        level=level,
        format=log_format,
        console=_require(logging_s, "console", "logging", _to_bool),
        log_file=_resolve_path(paths.logs_dir, _require(logging_s, "log_file", "logging", str)),
        max_bytes=_require(logging_s, "max_bytes", "logging", int),
        backup_count=_require(logging_s, "backup_count", "logging", int),
    )

    retrieval = _build_retrieval(
        _section(document, "retrieval"),
        paths.models_dir,
        set(_section(_section(document, "query"), "locales")),
    )
    return AppConfig(
        config_path=config_path,
        project=project,
        paths=paths,
        data=data,
        preprocessing=preprocessing,
        experiments=experiments,
        query=_build_query(_section(document, "query"), paths.models_dir),
        retrieval=retrieval,
        semantic=_build_semantic(
            _section(document, "semantic"), paths.models_dir, retrieval.locales
        ),
        hybrid=_build_hybrid(_section(document, "hybrid")),
        personalization=_build_personalization(
            _section(document, "personalization"), data.synthetic_dir, retrieval.locales
        ),
        ranking=_build_ranking(_section(document, "ranking"), paths.models_dir, retrieval.locales),
        embedding=embedding,
        faiss=faiss,
        mlflow=mlflow,
        api=_build_api(api_s, retrieval.locales),
        logging=logging_cfg,
    )


def _build_api(section: Mapping[str, Any], locales: tuple[str, ...]) -> APIConfig:
    """Serving settings; ``preload_locales`` may be a list or a comma-separated string."""
    preload: Any = section.get("preload_locales", list(locales))
    if isinstance(preload, str):  # DISCOVR_API_PRELOAD_LOCALES="us,es"
        preload = [part.strip() for part in preload.split(",") if part.strip()]
    try:
        preload_locales = _str_tuple(preload)
    except ValueError as exc:
        raise ConfigError(f"'api.preload_locales': {exc}") from exc
    unknown = sorted(set(preload_locales) - set(locales))
    if unknown:
        raise ConfigError(f"'api.preload_locales' has locales not in retrieval.locales: {unknown}")
    api = APIConfig(
        host=_require(section, "host", "api", str),
        port=_require(section, "port", "api", int),
        reload=_require(section, "reload", "api", _to_bool),
        preload_locales=tuple(dict.fromkeys(preload_locales)),
        results_per_query=int(section.get("results_per_query", 10)),
        max_query_chars=int(section.get("max_query_chars", 200)),
    )
    if not 1 <= api.port <= 65535:
        raise ConfigError(f"'api.port' must be between 1 and 65535, got {api.port}")
    for name in ("results_per_query", "max_query_chars"):
        if getattr(api, name) < 1:
            raise ConfigError(f"'api.{name}' must be >= 1")
    return api


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def load_config(config_path: str | os.PathLike[str] | None = None) -> AppConfig:
    """Load, validate and resolve the application configuration.

    Resolution order for the config file: the ``config_path`` argument, then the
    ``DISCOVR_CONFIG_PATH`` environment variable, then ``configs/config.yaml``.
    Values from a project-level ``.env`` file are loaded first but never replace
    variables already set in the environment.

    Args:
        config_path: Optional path to a YAML file; relative paths are resolved
            against the project root.

    Returns:
        The fully resolved, immutable configuration.

    Raises:
        ConfigError: If the file is missing, unparsable or fails validation.
    """
    root = find_project_root()
    load_dotenv(root / ".env", override=False)

    chosen = config_path or os.getenv("DISCOVR_CONFIG_PATH") or DEFAULT_CONFIG_RELPATH
    resolved_path = _resolve_path(root, chosen)

    document = _apply_env_overrides(_read_yaml(resolved_path))
    return _build_config(document, root, resolved_path)


@lru_cache(maxsize=1)
def get_config() -> AppConfig:
    """Return the process-wide configuration, loading it on first use.

    Call ``get_config.cache_clear()`` to force a reload (e.g. in tests).
    """
    return load_config()
