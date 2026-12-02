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

import os
from collections.abc import Callable, Mapping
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
class DataConfig:
    """Raw, processed and synthetic data locations."""

    raw_dir: Path
    processed_dir: Path
    synthetic_dir: Path
    esci: EsciConfig
    amazon_reviews: AmazonReviewsConfig


@dataclass(frozen=True)
class EmbeddingConfig:
    """Sentence-embedding model settings."""

    model_name: str
    cache_dir: Path


@dataclass(frozen=True)
class FaissConfig:
    """Vector index settings."""

    index_path: Path


@dataclass(frozen=True)
class MLflowConfig:
    """Experiment tracking settings."""

    tracking_dir: Path
    tracking_uri: str
    experiment_name: str


@dataclass(frozen=True)
class APIConfig:
    """Model-serving settings."""

    host: str
    port: int
    reload: bool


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

    data = DataConfig(
        raw_dir=_resolve_path(data_dir, _require(data_s, "raw_dir", "data", str)),
        processed_dir=_resolve_path(data_dir, _require(data_s, "processed_dir", "data", str)),
        synthetic_dir=_resolve_path(data_dir, _require(data_s, "synthetic_dir", "data", str)),
        esci=esci,
        amazon_reviews=amazon_reviews,
    )

    embedding = EmbeddingConfig(
        model_name=_require(embedding_s, "model_name", "embedding", str),
        cache_dir=_resolve_path(
            paths.models_dir, _require(embedding_s, "cache_dir", "embedding", str)
        ),
    )

    faiss = FaissConfig(
        index_path=_resolve_path(paths.models_dir, _require(faiss_s, "index_path", "faiss", str)),
    )

    tracking_dir = _resolve_path(root, _require(mlflow_s, "tracking_dir", "mlflow", str))
    mlflow = MLflowConfig(
        tracking_dir=tracking_dir,
        tracking_uri=os.getenv("MLFLOW_TRACKING_URI") or tracking_dir.as_uri(),
        experiment_name=_require(mlflow_s, "experiment_name", "mlflow", str),
    )

    api = APIConfig(
        host=_require(api_s, "host", "api", str),
        port=_require(api_s, "port", "api", int),
        reload=_require(api_s, "reload", "api", _to_bool),
    )
    if not 1 <= api.port <= 65535:
        raise ConfigError(f"'api.port' must be between 1 and 65535, got {api.port}")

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

    return AppConfig(
        config_path=config_path,
        project=project,
        paths=paths,
        data=data,
        embedding=embedding,
        faiss=faiss,
        mlflow=mlflow,
        api=api,
        logging=logging_cfg,
    )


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
