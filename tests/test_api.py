"""Phase 6 API: health, search, validation, users, cold start and fallbacks.

Unit tests use :mod:`tests.api_fixtures` (fake ranker, real Phase 2 processor). The
integration tests at the end load :class:`SearchService` over the *real* Phase 4/5 code
with tiny temporary indexes, a hashing encoder and toy XGBoost models, so the cold-start
and fallback behaviour comes from the unchanged Phase 5 ranker.
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api import dependencies
from src.api.client import BackendError, BackendUnavailableError, DiscovrClient
from src.api.dependencies import (
    DEGRADED,
    NOT_LOADED,
    OK,
    UNAVAILABLE,
    SearchService,
    serving_config,
)
from src.api.main import create_app
from src.api.schemas import ComponentHealth, HealthResponse, SearchResponse, UsersResponse
from src.query import QueryProcessor
from src.ranking.model import RankerModel
from src.retrieval.hybrid import HybridSearchEngine
from src.retrieval.index import build_index
from src.retrieval.semantic import SemanticSearchEngine
from src.retrieval.semantic_index import build_semantic_index
from src.utils.config import AppConfig
from tests.api_fixtures import FakeRanker, make_service
from tests.query_fixtures import fixture_vocabulary
from tests.semantic_fixtures import HashingBackend, fake_embedder, semantic_config
from tests.test_ranking import toy_model

PRODUCT_FIELDS = {
    "rank",
    "product_id",
    "title",
    "brand",
    "score",
    "score_type",
    "rrf_rank",
    "rrf_score",
    "retrieval_sources",
}


def client_for(service: SearchService | None, **kwargs: Any) -> TestClient:
    return TestClient(create_app(service), **kwargs)


def post(client: TestClient, **payload: Any) -> httpx.Response:
    return client.post("/search", json=payload)


# --------------------------------------------------------------------------- #
# Health
# --------------------------------------------------------------------------- #
def test_health_ok_when_every_component_was_verified(config: AppConfig) -> None:
    resp = client_for(make_service(config)).get("/health")
    assert resp.status_code == 200
    body = HealthResponse.model_validate(resp.json())
    assert body.status == "ok" and body.searchable_locales == ["us", "es", "jp"]


def test_health_degraded_when_a_fallback_is_in_use(config: AppConfig) -> None:
    service = make_service(
        config,
        components={"ranker_base": ComponentHealth(status=UNAVAILABLE, detail="missing")},
        locales={"jp": ComponentHealth(status=UNAVAILABLE, detail="index missing")},
    )
    resp = client_for(service).get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "degraded" and body["searchable_locales"] == ["us", "es"]
    assert body["components"]["ranker_base"] == {"status": "unavailable", "detail": "missing"}


@pytest.mark.parametrize(
    "overrides",
    [
        {"components": {"query_processor": ComponentHealth(status=UNAVAILABLE)}},
        {"components": {"embedding_model": ComponentHealth(status=UNAVAILABLE)}},
        {"locales": {loc: ComponentHealth(status=UNAVAILABLE) for loc in ("us", "es", "jp")}},
    ],
)
def test_health_unavailable_returns_503(config: AppConfig, overrides: dict[str, Any]) -> None:
    resp = client_for(make_service(config, **overrides)).get("/health")
    assert resp.status_code == 503 and resp.json()["status"] == "unavailable"


def test_requests_before_startup_finishes_get_503(config: AppConfig) -> None:
    client = client_for(None)  # no lifespan run: the service is not loaded yet
    assert client.get("/health").status_code == 503
    assert post(client, query="usb", locale="us").status_code == 503


def test_service_is_loaded_once_at_startup(config: AppConfig) -> None:
    loads: list[int] = []

    def loader() -> SearchService:
        loads.append(1)
        return make_service(config)

    with TestClient(create_app(loader=loader)) as client:
        for _ in range(3):
            assert post(client, query="usb cable", locale="us").status_code == 200
        assert client.get("/health").status_code == 200
    assert loads == [1]


# --------------------------------------------------------------------------- #
# Search: valid requests and response schema
# --------------------------------------------------------------------------- #
def test_search_runs_the_existing_pipeline_and_returns_top_results(
    config: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    ranker = FakeRanker()
    service = make_service(config, ranker)
    seen: list[tuple[str, str | None]] = []
    real = dependencies.process_query

    def spy(query: str, locale: str | None = None, **kwargs: Any) -> Any:
        seen.append((query, locale))
        assert kwargs["processor"] is service.processor
        return real(query, locale, **kwargs)

    monkeypatch.setattr(dependencies, "process_query", spy)
    resp = post(client_for(service), query="  sony wireless headphones  ", locale="us")
    assert resp.status_code == 200
    body = SearchResponse.model_validate(resp.json())
    assert seen == [("sony wireless headphones", "us")]
    call = ranker.calls[0]
    assert call["locale"] == "us" and call["user_id"] is None
    assert call["top_k"] == config.api.results_per_query == 10
    assert call["query"].original_query == "sony wireless headphones"
    assert body.query.original_query == "sony wireless headphones"
    assert body.query.language == "en" and body.locale == "us"
    assert len(body.results) == 10 and [r.rank for r in body.results] == list(range(1, 11))
    assert body.candidates_retrieved == 120
    assert body.ranking_method == "non_personalized" and body.personalization_applied is False
    assert body.fallback_reason == "anonymous user (no history)"
    assert body.user.segment == "anonymous" and body.user.recognised is False
    assert body.processing_time_ms > 0
    assert {"query_processing", "retrieval", "ranking", "total"} <= set(body.timing_ms)
    first = resp.json()["results"][0]
    assert set(first) == PRODUCT_FIELDS  # no invented fields (no price, image or URL)
    assert first["score_type"] == "xgboost" and first["score"] == pytest.approx(0.99)
    assert "SIMULATED" in body.notice


@pytest.mark.parametrize("locale", ["us", "es", "jp", "JP"])
def test_every_supported_locale_is_searchable(config: AppConfig, locale: str) -> None:
    ranker = FakeRanker()
    resp = post(client_for(make_service(config, ranker)), query="usb", locale=locale)
    assert resp.status_code == 200
    assert resp.json()["locale"] == locale.lower() == ranker.calls[0]["locale"]


def test_query_corrections_and_price_expression_are_reported(config: AppConfig) -> None:
    resp = post(client_for(make_service(config)), query="headphones under $50", locale="us")
    query = resp.json()["query"]
    assert query["retrieval_query"] == "headphones"
    price = query["price_filter"]
    assert price["max_price"] == 50.0 and price["currency"] == "USD"
    assert price["applied"] is False and "no prices" in price["note"]


def test_empty_retrieval_returns_an_empty_result_list(config: AppConfig) -> None:
    resp = post(client_for(make_service(config, FakeRanker(results=[]))), query="zzz", locale="us")
    assert resp.status_code == 200
    body = resp.json()
    assert body["results"] == [] and body["candidates_retrieved"] == 0


# --------------------------------------------------------------------------- #
# Validation and errors
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("payload", "field"),
    [
        ({}, "query"),
        ({"query": "", "locale": "us"}, "query"),
        ({"query": "    ", "locale": "us"}, "query"),
        ({"query": 42, "locale": "us"}, "query"),
        ({"query": "usb"}, "locale"),
        ({"query": "usb", "locale": "fr"}, "locale"),
        ({"query": "usb", "locale": "us", "user_id": "bad id!"}, "user_id"),
        ({"query": "usb", "locale": "us", "user_id": "u" * 65}, "user_id"),
        ({"query": "usb", "locale": "us", "top_k": 50}, "top_k"),
    ],
)
def test_invalid_requests_are_rejected_with_422(
    config: AppConfig, payload: dict[str, Any], field: str
) -> None:
    ranker = FakeRanker()
    resp = client_for(make_service(config, ranker)).post("/search", json=payload)
    assert resp.status_code == 422
    body = resp.json()
    assert body["detail"] == "Invalid request"
    assert field in {e["field"] for e in body["errors"]}
    assert ranker.calls == []


def test_query_longer_than_the_configured_limit_is_rejected(config: AppConfig) -> None:
    ranker = FakeRanker()
    limit = config.api.max_query_chars
    client = client_for(make_service(config, ranker))
    assert post(client, query="a" * limit, locale="us").status_code == 200
    resp = post(client, query="a" * (limit + 1), locale="us")
    assert resp.status_code == 422 and str(limit) in resp.json()["detail"]
    assert len(ranker.calls) == 1


def test_internal_errors_do_not_leak_details(config: AppConfig) -> None:
    ranker = FakeRanker(error=RuntimeError("secret C:/internal/path"))
    client = client_for(make_service(config, ranker), raise_server_exceptions=False)
    resp = post(client, query="usb", locale="us")
    assert resp.status_code == 500
    assert resp.json() == {"detail": "Internal server error"}
    assert "secret" not in resp.text and "Traceback" not in resp.text


def test_unavailable_locale_returns_503_and_others_still_work(config: AppConfig) -> None:
    service = make_service(config, locales={"jp": ComponentHealth(status=UNAVAILABLE)})
    client = client_for(service)
    resp = post(client, query="usb", locale="jp")
    assert resp.status_code == 503 and "jp" in resp.json()["detail"]
    assert post(client, query="usb", locale="us").status_code == 200


def test_missing_query_processor_returns_503(config: AppConfig) -> None:
    service = make_service(
        config,
        processor=None,
        components={"query_processor": ComponentHealth(status=UNAVAILABLE)},
    )
    resp = post(client_for(service), query="usb", locale="us")
    assert resp.status_code == 503 and "query processing" in resp.json()["detail"]


# --------------------------------------------------------------------------- #
# Users, personalisation and cold start
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("user_id", [None, "", "   "])
def test_anonymous_search(config: AppConfig, user_id: str | None) -> None:
    ranker = FakeRanker()
    resp = post(client_for(make_service(config, ranker)), query="usb", locale="us", user_id=user_id)
    assert resp.status_code == 200
    assert ranker.calls[0]["user_id"] is None
    assert resp.json()["user"]["requested_user_id"] is None


def test_known_simulated_user_is_ranked_personally(config: AppConfig) -> None:
    ranker = FakeRanker()
    client = client_for(make_service(config, ranker))
    body = post(client, query="usb", locale="us", user_id="sim-us-00001").json()
    assert ranker.calls[0]["user_id"] == "sim-us-00001"
    assert body["ranking_method"] == "personalized" and body["personalization_applied"] is True
    assert body["fallback_reason"] is None
    assert body["user"] == {
        "requested_user_id": "sim-us-00001",
        "recognised": True,
        "user_locale": "us",
        "segment": "established",
        "history_interactions": 40,
    }


def test_sparse_user_gets_the_baseline_ranking_with_a_reason(config: AppConfig) -> None:
    body = post(
        client_for(make_service(config)), query="usb", locale="us", user_id="sim-us-00002"
    ).json()
    assert body["ranking_method"] == "non_personalized"
    assert body["personalization_applied"] is False and "sparse" in body["fallback_reason"]


def test_unknown_user_id_falls_back_to_anonymous_with_explanation(config: AppConfig) -> None:
    ranker = FakeRanker()
    client = client_for(make_service(config, ranker))
    body = post(client, query="usb", locale="us", user_id="sim-us-99999").json()
    assert ranker.calls[0]["user_id"] is None
    assert body["user"]["recognised"] is False and body["user"]["segment"] == "anonymous"
    assert body["user"]["requested_user_id"] == "sim-us-99999"
    assert "not a known simulated user" in body["fallback_reason"]
    assert body["personalization_applied"] is False


def test_user_from_another_locale_is_not_personalised(config: AppConfig) -> None:
    ranker = FakeRanker()
    client = client_for(make_service(config, ranker))
    body = post(client, query="usb", locale="jp", user_id="sim-us-00001").json()
    assert ranker.calls[0]["user_id"] is None
    assert "simulated us user" in body["fallback_reason"]
    assert body["personalization_applied"] is False


def test_users_endpoint_lists_observable_fields_only(config: AppConfig) -> None:
    client = client_for(make_service(config))
    body = UsersResponse.model_validate(client.get("/users", params={"locale": "us"}).json())
    assert [u.user_id for u in body.users] == ["sim-us-00001", "sim-us-00002", "sim-us-00003"]
    assert [u.personalisation_eligible for u in body.users] == [True, False, False]
    assert body.min_history_interactions == config.personalization.min_history_interactions
    raw = client.get("/users").json()["users"]
    assert len(raw) == 4
    assert set(raw[0]) == {
        "user_id",
        "locale",
        "segment",
        "history_interactions",
        "personalisation_eligible",
    }  # no latent (simulated ground-truth) preferences
    assert client.get("/users", params={"locale": "fr"}).status_code == 422


# --------------------------------------------------------------------------- #
# Frontend client <-> backend
# --------------------------------------------------------------------------- #
def test_frontend_client_round_trip(config: AppConfig) -> None:
    api = DiscovrClient("http://testserver", client=client_for(make_service(config)))
    assert api.health()["status"] == "ok"
    assert [u["user_id"] for u in api.users("es")] == ["sim-es-00001"]
    result = api.search("auriculares", "es", "sim-es-00001")
    SearchResponse.model_validate(result)
    assert result["personalization_applied"] is True
    with pytest.raises(BackendError) as err:
        api.search("usb", "fr")
    assert err.value.status_code == 422 and "locale" in err.value.message()


def test_frontend_client_reads_health_even_when_unavailable(config: AppConfig) -> None:
    service = make_service(
        config,
        processor=None,
        components={"query_processor": ComponentHealth(status=UNAVAILABLE)},
    )
    api = DiscovrClient("http://testserver", client=client_for(service))
    assert api.health()["status"] == "unavailable"  # 503 body is still returned
    with pytest.raises(BackendError) as err:
        api.search("usb", "us")
    assert err.value.status_code == 503


def test_frontend_client_does_not_need_the_ml_stack() -> None:
    code = (
        "import sys, src.api.client; "
        "heavy = {'fastapi', 'torch', 'faiss', 'xgboost', 'pandas'} & set(sys.modules); "
        "assert not heavy, heavy"
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=Path(__file__).parents[1])


def test_frontend_client_reports_an_unreachable_backend() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    transport = httpx.Client(base_url="http://api:8000", transport=httpx.MockTransport(refuse))
    api = DiscovrClient("http://api:8000", client=transport)
    with pytest.raises(BackendUnavailableError, match="http://api:8000"):
        api.search("usb", "us")
    with pytest.raises(BackendUnavailableError):
        api.health()


# --------------------------------------------------------------------------- #
# Integration: real Phase 4/5 code over tiny temporary artefacts
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def toy_models() -> dict[str, RankerModel]:
    return {"base": toy_model("base"), "personalized": toy_model("personalized", seed=1)}


def _write_interactions(directory: Path) -> None:
    directory.mkdir(parents=True)
    users = pd.DataFrame(
        [
            ("u_est", "us", "established", 5, True),
            ("u_sparse", "us", "sparse", 1, True),
            ("u_cold", "us", "cold", 0, True),
        ],
        columns=["user_id", "locale", "segment", "n_interactions", "is_synthetic"],
    )
    users.to_parquet(directory / "users.parquet")
    # the toy interaction log of tests.test_ranking: u_est 5 interactions, u_sparse 1
    rows = [
        *[("u_est", "us", "P1", "anker", "cables", "purchase", 5.0)] * 3,
        ("u_est", "us", "P2", "sony", None, "view", 1.0),
        ("u_est", "us", "P4", "jbl", "speakers", "click", 2.0),
        ("u_sparse", "us", "P2", "sony", None, "view", 1.0),
    ]
    pd.DataFrame(
        rows,
        columns=[
            "user_id",
            "locale",
            "product_id",
            "brand_key",
            "category",
            "interaction_type",
            "weight",
        ],
    ).to_parquet(directory / "interactions.parquet")


@pytest.fixture
def tiny(config: AppConfig, tmp_path: Path) -> AppConfig:
    """Tiny indexes for every locale, simulated users, no ranking models yet."""
    built = semantic_config(config, tmp_path)
    for locale in built.retrieval.locales:
        build_index(built, locale)
        build_semantic_index(built, locale, embedder=fake_embedder(built))
    _write_interactions(tmp_path / "interactions")
    enrichment = replace(built.experiments.metadata_enrichment, allowed_locales=())
    return replace(
        built,
        ranking=replace(built.ranking, dir=tmp_path / "ranking"),
        experiments=replace(built.experiments, metadata_enrichment=enrichment),
        personalization=replace(built.personalization, interactions_dir=tmp_path / "interactions"),
    )


def _hybrid(cfg: AppConfig, config: AppConfig) -> HybridSearchEngine:
    processor = QueryProcessor(config.query, fixture_vocabulary())
    semantic = SemanticSearchEngine(
        cfg, embedder=fake_embedder(cfg, HashingBackend()), processor=processor
    )
    return HybridSearchEngine(cfg, semantic=semantic, processor=processor)


def _save_models(cfg: AppConfig, models: dict[str, RankerModel]) -> None:
    for name, model in models.items():
        model.save(cfg.ranking.dir / name)


def _digests(directory: Path) -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(directory.iterdir())}


def test_loaded_service_serves_every_locale_and_user_type(
    tiny: AppConfig, config: AppConfig, toy_models: dict[str, RankerModel]
) -> None:
    _save_models(tiny, toy_models)
    before = _digests(tiny.personalization.interactions_dir)
    service = SearchService.load(tiny, hybrid=_hybrid(tiny, config))
    health = service.health()
    assert health.status == "ok", health
    assert all(h.status == OK for h in health.locales.values())
    assert health.components["simulated_users"].detail == "3 simulated users"
    client = client_for(service)

    anonymous = post(client, query="wireless headphones", locale="us").json()
    assert anonymous["ranking_method"] == "non_personalized"
    assert anonymous["results"] and anonymous["results"][0]["score_type"] == "xgboost"
    scores = [r["score"] for r in anonymous["results"]]
    assert scores == sorted(scores, reverse=True)

    est = post(client, query="wireless headphones", locale="us", user_id="u_est").json()
    assert est["ranking_method"] == "personalized" and est["personalization_applied"] is True
    assert est["user"]["history_interactions"] == 5

    sparse = post(client, query="usb cable", locale="us", user_id="u_sparse").json()
    assert sparse["ranking_method"] == "non_personalized" and "sparse" in sparse["fallback_reason"]
    cold = post(client, query="usb cable", locale="us", user_id="u_cold").json()
    assert cold["ranking_method"] == "non_personalized" and "cold-start" in cold["fallback_reason"]
    unknown = post(client, query="usb cable", locale="us", user_id="u_ghost").json()
    assert "not a known simulated user" in unknown["fallback_reason"]

    for query, locale in [("funda iphone", "es"), ("ソニー ヘッドホン", "jp")]:
        resp = post(client, query=query, locale=locale)
        assert resp.status_code == 200 and resp.json()["locale"] == locale
        assert resp.json()["candidates_retrieved"] > 0

    # searches never write simulated interactions
    assert _digests(tiny.personalization.interactions_dir) == before


def test_missing_models_fall_back_to_hybrid_rrf(tiny: AppConfig, config: AppConfig) -> None:
    service = SearchService.load(tiny, hybrid=_hybrid(tiny, config))
    health = service.health()
    assert health.status == "degraded"
    assert health.components["ranker_base"].status == UNAVAILABLE
    assert all(h.status == OK for h in health.locales.values())
    body = post(client_for(service), query="wireless headphones", locale="us", user_id="u_est")
    body = body.json()
    assert body["ranking_method"] == "hybrid_rrf" and body["personalization_applied"] is False
    assert "no ranking model available" in body["fallback_reason"]
    assert [r["rrf_rank"] for r in body["results"]] == [r["rank"] for r in body["results"]]
    assert all(r["score_type"] == "rrf" for r in body["results"])


def test_corrupted_model_is_reported_and_not_used(
    tiny: AppConfig, config: AppConfig, toy_models: dict[str, RankerModel]
) -> None:
    _save_models(tiny, toy_models)
    (tiny.ranking.dir / "personalized" / "model.json").write_text("{}", "utf-8")
    service = SearchService.load(tiny, hybrid=_hybrid(tiny, config))
    assert service.health().components["ranker_personalized"].status == UNAVAILABLE
    body = post(client_for(service), query="usb cable", locale="us", user_id="u_est").json()
    assert body["ranking_method"] == "non_personalized"
    assert "personalised model unavailable" in body["fallback_reason"]


def test_ranking_failure_at_request_time_falls_back_to_hybrid_rrf(
    tiny: AppConfig,
    config: AppConfig,
    toy_models: dict[str, RankerModel],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _save_models(tiny, toy_models)

    def broken(self: RankerModel, features: pd.DataFrame) -> Any:
        raise RuntimeError("model failure")

    monkeypatch.setattr(RankerModel, "predict", broken)
    service = SearchService.load(tiny, hybrid=_hybrid(tiny, config))
    health = service.health()
    assert health.status == "degraded"
    assert health.locales["us"].status == DEGRADED  # verified by the warm-up search
    assert health.components["ranker_personalized"].status == DEGRADED
    body = post(client_for(service), query="usb cable", locale="us").json()
    assert body["ranking_method"] == "hybrid_rrf"
    assert "ranking error: RuntimeError" in body["fallback_reason"]
    assert body["results"] and all(r["score_type"] == "rrf" for r in body["results"])


def test_missing_index_disables_only_that_locale(
    tiny: AppConfig, config: AppConfig, toy_models: dict[str, RankerModel]
) -> None:
    _save_models(tiny, toy_models)
    shutil.rmtree(tiny.semantic.index_dir / "jp")
    service = SearchService.load(tiny, hybrid=_hybrid(tiny, config))
    health = service.health()
    assert health.status == "degraded" and health.searchable_locales == ["us", "es"]
    assert health.locales["jp"].status == UNAVAILABLE
    client = client_for(service)
    assert post(client, query="ヘッドホン", locale="jp").status_code == 503
    assert post(client, query="usb cable", locale="us").status_code == 200


def test_locales_not_preloaded_load_on_first_request(
    tiny: AppConfig, config: AppConfig, toy_models: dict[str, RankerModel]
) -> None:
    _save_models(tiny, toy_models)
    cfg = replace(tiny, api=replace(tiny.api, preload_locales=("us",)))
    service = SearchService.load(cfg, hybrid=_hybrid(cfg, config))
    assert service.health().locales["es"].status == NOT_LOADED
    assert service.health().status == "ok"
    assert post(client_for(service), query="funda iphone", locale="es").status_code == 200
    assert service.health().locales["es"].status == OK


def test_missing_simulated_users_make_every_search_anonymous(
    tiny: AppConfig, config: AppConfig, toy_models: dict[str, RankerModel]
) -> None:
    _save_models(tiny, toy_models)
    cfg = replace(
        tiny,
        personalization=replace(tiny.personalization, interactions_dir=Path(tiny.ranking.dir)),
    )
    service = SearchService.load(cfg, hybrid=_hybrid(cfg, config))
    assert service.health().components["simulated_users"].status == UNAVAILABLE
    body = post(client_for(service), query="usb cable", locale="us", user_id="u_est").json()
    assert body["personalization_applied"] is False
    assert "not a known simulated user" in body["fallback_reason"]


def test_serving_config_keeps_preloaded_indexes_and_never_builds(config: AppConfig) -> None:
    cfg = serving_config(config)
    assert cfg.retrieval.index.max_cached_indexes >= len(config.api.preload_locales)
    assert cfg.semantic.max_cached_indexes >= len(config.api.preload_locales)
    assert cfg.query.build_vocabulary_if_missing is False
    # the loaded YAML configuration itself is unchanged
    assert config.semantic.max_cached_indexes == 1
