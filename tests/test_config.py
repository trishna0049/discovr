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


def test_mlflow_uri_defaults_to_local_sqlite_store(config: AppConfig) -> None:
    # MLflow 3.x refuses the plain-directory store by default; Phase 7 uses a local
    # SQLite file inside the git-ignored tracking directory (no server).
    db = config.mlflow.tracking_dir / "mlflow.db"
    assert config.mlflow.tracking_uri == "sqlite:///" + db.as_posix()
    assert config.mlflow.artifact_dir == config.mlflow.tracking_dir / "artifacts"
    assert config.mlflow.enabled is True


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


def test_api_serving_settings(config: AppConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    assert config.api.preload_locales == ("us", "es", "jp")
    assert config.api.results_per_query == 10 and config.api.max_query_chars == 200
    monkeypatch.setenv("DISCOVR_API_PRELOAD_LOCALES", " es , us,es ")
    assert load_config().api.preload_locales == ("es", "us")
    monkeypatch.setenv("DISCOVR_API_PRELOAD_LOCALES", "us,fr")
    with pytest.raises(ConfigError, match="preload_locales"):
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


def test_processed_outputs_and_reports_resolve_outside_raw(config: AppConfig) -> None:
    for path in config.data.outputs.all().values():
        assert path.is_relative_to(config.data.processed_dir), path
        assert not path.is_relative_to(config.data.raw_dir), path
        assert path.suffix == ".parquet"
    assert config.data.reports_dir == config.paths.reports_dir / "data"


def test_preprocessing_settings_load(config: AppConfig) -> None:
    pre = config.preprocessing
    assert 0 < pre.validation_fraction < 1
    assert pre.relevance_gains == {"E": 1.0, "S": 0.1, "C": 0.01, "I": 0.0}
    assert {"generic", "unknown", "ノーブランド品"} <= pre.brand_placeholders
    assert pre.batch_size > 0 and pre.row_group_size > 0


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("validation_fraction", 1.5, "validation_fraction"),
        ("relevance_gains", {"E": 1.0}, "relevance_gains"),
        ("batch_size", 0, "batch_size"),
        ("overlap_title_jaccard_threshold", 2, "overlap_title_jaccard_threshold"),
    ],
)
def test_invalid_preprocessing_settings_raise(
    config: AppConfig, tmp_path: Path, key: str, value: object, message: str
) -> None:
    document = yaml.safe_load(config.config_path.read_text(encoding="utf-8"))
    document["preprocessing"][key] = value
    broken = tmp_path / "broken.yaml"
    broken.write_text(yaml.safe_dump(document, allow_unicode=True), encoding="utf-8")
    with pytest.raises(ConfigError, match=message):
        load_config(broken)


# --------------------------------------------------------------------------- #
# Decisions approved after Phase 1
# --------------------------------------------------------------------------- #
def test_approved_split_and_gain_settings(config: AppConfig) -> None:
    assert config.preprocessing.validation_fraction == 0.10
    assert config.project.random_seed == 42
    assert config.preprocessing.relevance_gains == {"E": 1.0, "S": 0.1, "C": 0.01, "I": 0.0}


def test_embedding_model_is_multilingual_e5_with_prefixes(config: AppConfig) -> None:
    emb = config.embedding
    assert emb.model_name == "intfloat/multilingual-e5-small"
    assert emb.format_query("zapatillas running") == "query: zapatillas running"
    assert emb.format_passage("Nike Air | Nike") == "passage: Nike Air | Nike"


def test_embedding_model_override_keeps_prefixes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DISCOVR_EMBEDDING_MODEL", "intfloat/multilingual-e5-base")
    cfg = load_config()
    assert cfg.embedding.model_name == "intfloat/multilingual-e5-base"
    assert cfg.embedding.query_prefix == "query: "


def test_experiment_protocol(config: AppConfig) -> None:
    exp = config.experiments
    assert exp.primary_dataset == "full"
    assert exp.smoke_test_dataset == "small"
    assert "product_locale" in exp.report_by
    enrich = exp.metadata_enrichment
    assert enrich.enabled is False
    assert enrich.allowed_locales == ("us",)
    assert enrich.require_title_consistent is True
    assert enrich.availability_indicator == "has_amazon_metadata"


@pytest.mark.parametrize(
    ("section", "key", "value", "message"),
    [
        ("experiments", "primary_dataset", "medium", "primary_dataset"),
        ("experiments", "report_by", [], "report_by"),
        ("experiments", "report_by", "product_locale", "report_by"),
        ("embedding", "query_prefix", None, "query_prefix"),
    ],
)
def test_invalid_protocol_settings_raise(
    config: AppConfig, tmp_path: Path, section: str, key: str, value: object, message: str
) -> None:
    document = yaml.safe_load(config.config_path.read_text(encoding="utf-8"))
    document[section][key] = value
    broken = tmp_path / "broken.yaml"
    broken.write_text(yaml.safe_dump(document, allow_unicode=True), encoding="utf-8")
    with pytest.raises(ConfigError, match=message):
        load_config(broken)


def test_metadata_enrichment_empty_locales_raise(config: AppConfig, tmp_path: Path) -> None:
    document = yaml.safe_load(config.config_path.read_text(encoding="utf-8"))
    document["experiments"]["metadata_enrichment"]["allowed_locales"] = []
    broken = tmp_path / "broken.yaml"
    broken.write_text(yaml.safe_dump(document, allow_unicode=True), encoding="utf-8")
    with pytest.raises(ConfigError, match="allowed_locales"):
        load_config(broken)


# --------------------------------------------------------------------------- #
# Phase 3 retrieval configuration
# --------------------------------------------------------------------------- #
def test_retrieval_settings_load(config: AppConfig) -> None:
    r = config.retrieval
    assert r.locales == ("us", "es", "jp")
    assert (r.bm25.k1, r.bm25.b, r.bm25.idf) == (1.2, 0.75, "lucene")
    assert "product_description" not in r.corpus.fields and r.corpus.product_scope == "all"
    assert r.index.dir == config.paths.models_dir / "bm25"
    assert r.search.merge_policy == "max_normalized" and r.search.use_corrected_variant


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda r: r.update(locales=["us", "fr"]), "locales"),
        (lambda r: r.update(default_top_k=500), "default_top_k"),
        (lambda r: r["bm25"].update(k1=-1), "k1"),
        (lambda r: r["bm25"].update(b=1.5), "b"),
        (lambda r: r["bm25"].update(idf="tfidf"), "idf"),
        (lambda r: r["corpus"].update(fields=["product_brand"]), "product_title"),
        (lambda r: r["corpus"].update(fields=["product_title", "price"]), "fields"),
        (lambda r: r["corpus"].update(product_scope="everything"), "product_scope"),
        (lambda r: r["tokenization"].update(japanese_mode="mecab"), "japanese_mode"),
        (lambda r: r["index"].update(build_batch_size=0), "build_batch_size"),
        (lambda r: r["search"].update(merge_policy="rrf"), "merge_policy"),
        (lambda r: r["search"].update(corrected_weight=2), "corrected_weight"),
    ],
)
def test_invalid_retrieval_settings_raise(
    config: AppConfig, tmp_path: Path, mutate, message: str
) -> None:
    document = yaml.safe_load(config.config_path.read_text(encoding="utf-8"))
    mutate(document["retrieval"])
    broken = tmp_path / "broken.yaml"
    broken.write_text(yaml.safe_dump(document, allow_unicode=True), encoding="utf-8")
    with pytest.raises(ConfigError, match=message):
        load_config(broken)


def test_semantic_and_hybrid_settings_load(config: AppConfig) -> None:
    s, h = config.semantic, config.hybrid
    assert config.embedding.format_query("x") == "query: x"
    assert config.embedding.format_passage("x") == "passage: x"
    assert len(s.model_revision) == 40 and s.max_seq_length == 64
    assert s.index_dir == config.paths.models_dir / "semantic"
    assert set(s.index_types) == set(config.retrieval.locales)
    assert s.use_corrected_variant and not s.apply_brand_filter
    assert h.rrf_k == 60 and h.candidate_depth == 100
    assert set(h.source_weights.values()) == {1.0}  # plain, unweighted RRF baseline


@pytest.mark.parametrize(
    ("section", "mutate", "message"),
    [
        ("semantic", lambda s: s["index"]["types"].pop("jp"), "types"),
        ("semantic", lambda s: s["index"]["types"].update(us="hnsw"), "types"),
        ("semantic", lambda s: s.update(max_seq_length=1024), "max_seq_length"),
        ("semantic", lambda s: s.update(encode_batch_size=0), "encode_batch_size"),
        ("semantic", lambda s: s["search"].update(candidate_depth=0), "candidate_depth"),
        ("hybrid", lambda h: h.update(rrf_k=-1), "rrf_k"),
        ("hybrid", lambda h: h["source_weights"].pop("bm25_corrected"), "source_weights"),
        ("hybrid", lambda h: h["source_weights"].update(bm25_original=-0.5), "source_weights"),
        ("hybrid", lambda h: h["source_weights"].update(other=1.0), "source_weights"),
        ("hybrid", lambda h: h.update(output_depth=0), "output_depth"),
    ],
)
def test_invalid_semantic_and_hybrid_settings_raise(
    config: AppConfig, tmp_path: Path, section: str, mutate, message: str
) -> None:
    document = yaml.safe_load(config.config_path.read_text(encoding="utf-8"))
    mutate(document[section])
    broken = tmp_path / "broken.yaml"
    broken.write_text(yaml.safe_dump(document, allow_unicode=True), encoding="utf-8")
    with pytest.raises(ConfigError, match=message):
        load_config(broken)


def test_personalization_and_ranking_settings_load(config: AppConfig) -> None:
    p = config.personalization
    assert p.interactions_dir == config.data.synthetic_dir / "interactions"
    assert set(p.users_per_locale) == set(config.retrieval.locales)
    assert sum(p.user_mix.values()) == pytest.approx(1.0)
    assert p.sparse_interactions[1] < p.established_interactions["min"]
    assert p.min_history_interactions >= 1 and p.preference_gain_multiplier >= 1
    r = config.ranking
    assert r.dir == config.paths.models_dir / "ranking"
    assert r.xgboost["objective"] == "rank:ndcg" and r.xgboost["ndcg_exp_gain"] is False
    assert 0 < r.early_stopping_fraction < 0.5
    assert r.candidate_chunk_queries >= 1 and r.evaluation.latency_queries >= 0
    # Phase 1 decision A3: project default off, Phase 5 experiment opts in explicitly
    assert config.experiments.metadata_enrichment.enabled is False
    assert r.use_metadata_categories is True


@pytest.mark.parametrize(
    ("section", "mutate", "message"),
    [
        ("personalization", lambda p: p["user_mix"].update(cold=0.5), "user_mix"),
        ("personalization", lambda p: p["users_per_locale"].pop("jp"), "users_per_locale"),
        ("personalization", lambda p: p.update(sparse_interactions=[1, 9]), "sparse_interactions"),
        ("personalization", lambda p: p["funnel_other"].update(view=0.9), "funnel_other"),
        (
            "personalization",
            lambda p: p["interaction_weights"].pop("purchase"),
            "interaction_weights",
        ),
        (
            "personalization",
            lambda p: p.update(preference_strength=[0.9, 0.5]),
            "preference_strength",
        ),
        ("personalization", lambda p: p.update(preference_gain_multiplier=0.5), "multiplier"),
        ("ranking", lambda r: r["xgboost"].update(objective="reg:squarederror"), "objective"),
        ("ranking", lambda r: r["xgboost"].pop("n_estimators"), "xgboost"),
        ("ranking", lambda r: r.update(early_stopping_fraction=0.7), "early_stopping_fraction"),
        ("ranking", lambda r: r.update(candidate_chunk_queries=0), "candidate_chunk_queries"),
        ("ranking", lambda r: r.update(use_metadata_categories="maybe"), "use_metadata"),
        ("ranking", lambda r: r.pop("use_metadata_categories"), "use_metadata_categories"),
    ],
)
def test_invalid_personalization_and_ranking_settings_raise(
    config: AppConfig, tmp_path: Path, section: str, mutate, message: str
) -> None:
    document = yaml.safe_load(config.config_path.read_text(encoding="utf-8"))
    mutate(document[section])
    broken = tmp_path / "broken.yaml"
    broken.write_text(yaml.safe_dump(document, allow_unicode=True), encoding="utf-8")
    with pytest.raises(ConfigError, match=message):
        load_config(broken)


def test_ranking_metadata_categories_may_inherit_the_project_default(
    config: AppConfig, tmp_path: Path
) -> None:
    document = yaml.safe_load(config.config_path.read_text(encoding="utf-8"))
    document["ranking"]["use_metadata_categories"] = None
    path = tmp_path / "inherit.yaml"
    path.write_text(yaml.safe_dump(document, allow_unicode=True), encoding="utf-8")
    assert load_config(path).ranking.use_metadata_categories is None
