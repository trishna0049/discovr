"""Configuration loading, path resolution, validation and env overrides."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from src.utils.config import AppConfig, ConfigError, get_config, load_config


def test_config_loads_with_expected_values(config: AppConfig) -> None:
    assert config.project.name == "DISCovr"
    assert config.project.random_seed == 42
    assert config.embedding.model_name
    assert config.mlflow.experiment_name == "discovr"
    assert config.api.port == 8000
    assert config.logging.level == "INFO"


def test_get_config_is_cached() -> None:
    assert get_config() is get_config()


def test_project_root_contains_marker_files(project_root: Path) -> None:
    assert (project_root / "pyproject.toml").is_file()
    assert (project_root / "configs" / "config.yaml").is_file()


def test_all_paths_are_absolute_and_inside_project(config: AppConfig) -> None:
    root = config.paths.project_root
    paths = [
        config.paths.data_dir,
        config.paths.models_dir,
        config.paths.reports_dir,
        config.paths.logs_dir,
        config.data.raw_dir,
        config.data.processed_dir,
        config.data.synthetic_dir,
        config.data.esci.examples,
        config.data.esci.products,
        config.data.esci.sources,
        config.data.amazon_reviews.metadata_dir,
        config.data.amazon_reviews.reviews_dir,
        config.embedding.cache_dir,
        config.faiss.index_path,
        config.mlflow.tracking_dir,
        config.logging.log_file,
    ]
    for path in paths:
        assert path.is_absolute(), path
        assert path.is_relative_to(root), path


def test_dataset_paths_resolve_to_expected_locations(config: AppConfig) -> None:
    data = config.paths.project_root / "data"
    assert config.data.esci.examples == data / "raw/esci/shopping_queries_dataset_examples.parquet"
    assert config.data.esci.products == data / "raw/esci/shopping_queries_dataset_products.parquet"
    assert config.data.esci.sources == data / "raw/esci/shopping_queries_dataset_sources.csv"
    reviews = config.data.amazon_reviews
    assert reviews.metadata_dir == data / "raw/amazon_reviews/electronics/metadata"
    assert reviews.reviews_dir == data / "raw/amazon_reviews/electronics/reviews"
    shards = [p.name for p in reviews.metadata_shards]
    assert shards == [f"full-{i:05d}-of-00010.parquet" for i in range(10)]


def test_mlflow_uri_defaults_to_local_file_store(config: AppConfig) -> None:
    assert config.mlflow.tracking_uri.startswith("file:")


def test_env_overrides_are_applied(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("DISCOVR_API_PORT", "9001")
    monkeypatch.setenv("DISCOVR_LOG_LEVEL", "debug")
    monkeypatch.setenv("DISCOVR_SEED", "7")
    monkeypatch.setenv("DISCOVR_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")

    cfg = load_config()

    assert cfg.api.port == 9001
    assert cfg.logging.level == "DEBUG"
    assert cfg.project.random_seed == 7
    assert cfg.paths.data_dir == tmp_path.resolve()
    assert cfg.data.esci.dir == tmp_path.resolve() / "raw" / "esci"
    assert cfg.mlflow.tracking_uri == "http://127.0.0.1:5000"


@pytest.mark.parametrize(
    ("env_var", "value"),
    [
        ("DISCOVR_API_PORT", "not-a-number"),
        ("DISCOVR_API_PORT", "70000"),
        ("DISCOVR_LOG_LEVEL", "VERBOSE"),
        ("DISCOVR_SEED", "-1"),
    ],
)
def test_invalid_overrides_raise_config_error(
    monkeypatch: pytest.MonkeyPatch, env_var: str, value: str
) -> None:
    monkeypatch.setenv(env_var, value)
    with pytest.raises(ConfigError):
        load_config()


def test_missing_config_file_raises(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "missing.yaml")


def test_missing_section_raises(config: AppConfig, tmp_path: Path) -> None:
    document = yaml.safe_load(config.config_path.read_text(encoding="utf-8"))
    del document["api"]
    broken = tmp_path / "broken.yaml"
    broken.write_text(yaml.safe_dump(document), encoding="utf-8")
    with pytest.raises(ConfigError, match="'api'"):
        load_config(broken)


def test_config_path_env_var_selects_alternate_file(
    config: AppConfig, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    document = yaml.safe_load(config.config_path.read_text(encoding="utf-8"))
    document["project"]["random_seed"] = 123
    alt = tmp_path / "alt.yaml"
    alt.write_text(yaml.safe_dump(document), encoding="utf-8")
    monkeypatch.setenv("DISCOVR_CONFIG_PATH", str(alt))
    assert load_config().project.random_seed == 123


def test_ensure_writable_directories_never_targets_raw_data(config: AppConfig) -> None:
    for directory in config.writable_directories:
        assert not directory.is_relative_to(config.data.raw_dir), directory
