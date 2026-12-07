"""Phase 7 offline experiments: A/B assignment and analysis, metadata ablation, MLflow."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from src.evaluation.ab_simulation import (
    EXPERIMENT_METRICS,
    NOT_ONLINE_NOTICE,
    allocation_check,
    assign_units,
    assign_variant,
    assignment_rows,
    assignment_value,
    cluster_bootstrap_diff,
    experiment_metrics,
    session_units,
    simulate_experiment,
)
from src.evaluation.inputs import load_locale_inputs
from src.evaluation.metadata_ablation import (
    COMPARED,
    category_coverage,
    compare_configurations,
    configured_set,
    mask_categories,
    ndcg_by_scope,
    query_subsets,
    replicate_summary,
    with_categories,
)
from src.evaluation.report import render_ab_report, render_ablation_report, verdict
from src.experiments.tracking import ExperimentTracker, flatten, metric_name
from src.ranking.candidates import (
    CandidateCacheError,
    index_fingerprints,
    load_cached_candidates,
    load_or_build_candidates,
)
from src.ranking.datasets import TrainingData, fit_rankers
from src.ranking.evaluation import SYSTEMS, per_query_metrics, score_systems
from src.ranking.features import RankingFeatureBuilder, feature_names
from src.retrieval.hybrid_evaluation import paired_bootstrap
from src.utils.config import (
    AB_VARIANTS,
    ABExperimentConfig,
    AppConfig,
    ConfigError,
    load_config,
)
from tests.test_ranking import (  # noqa: F401  (pytest fixtures are used by name)
    SMALL_XGB,
    hybrid,
    models,
    ranker_cfg,
    toy_profiles,
    toy_set,
)

THREE = ABExperimentConfig(
    "three-arm",
    "hybrid_rrf",
    (("hybrid_rrf", 1 / 3), ("xgb_base", 1 / 3), ("xgb_personalized", 1 / 3)),
)
TWO = ABExperimentConfig("two-arm", "hybrid_rrf", (("hybrid_rrf", 0.8), ("xgb_base", 0.2)))


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
def test_experiment_settings_load_from_config(config: AppConfig) -> None:
    exp = config.experiments
    assert exp.reports_dir == config.paths.reports_dir / "experiments"
    assert exp.models_dir == config.paths.models_dir / "experiments"
    ab = exp.ab_simulation
    assert ab.unit == "user" and ab.seed == 42
    first = ab.experiments[0]
    assert first.control == "hybrid_rrf" and set(first.variants) == set(AB_VARIANTS)
    assert math.isclose(sum(s for _, s in first.allocation), 1.0)
    assert config.project.random_seed not in exp.metadata_ablation.replicate_seeds


def test_ab_variants_are_the_existing_ranking_systems() -> None:
    assert AB_VARIANTS == SYSTEMS  # no new ranking algorithm can be configured


def _with_experiments(config: AppConfig, tmp_path: Path, mutate) -> Path:
    document = yaml.safe_load(config.config_path.read_text(encoding="utf-8"))
    mutate(document["experiments"])
    path = tmp_path / "experiments.yaml"
    path.write_text(yaml.safe_dump(document, allow_unicode=True), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda e: e["ab_simulation"].update(unit="household"), "unit"),
        (lambda e: e["ab_simulation"].update(experiments=[]), "non-empty"),
        (
            lambda e: e["ab_simulation"]["experiments"][0]["allocation"].update(new_ranker=1),
            "unknown variants",
        ),
        (
            lambda e: e["ab_simulation"]["experiments"][0].update(allocation={"hybrid_rrf": 1}),
            "at least two",
        ),
        (
            lambda e: e["ab_simulation"]["experiments"][0]["allocation"].update(xgb_base=0),
            "> 0",
        ),
        (
            lambda e: e["ab_simulation"]["experiments"][0]["allocation"].update(xgb_base="x"),
            "number",
        ),
        (
            lambda e: e["ab_simulation"]["experiments"][1].update(control="xgb_personalized"),
            "control",
        ),
        (lambda e: e["ab_simulation"]["experiments"][1].update(name="three-arm-ranking"), "unique"),
        (lambda e: e["ab_simulation"]["experiments"][0].update(name="Bad Name"), "lowercase"),
        (lambda e: e["metadata_ablation"].update(replicate_seeds=[1, 1]), "repeat"),
        (lambda e: e["metadata_ablation"].update(replicate_seeds=["1"]), "integers"),
        (lambda e: e.update(bootstrap_resamples=0), "bootstrap_resamples"),
    ],
)
def test_invalid_experiment_configurations_are_rejected(
    config: AppConfig, tmp_path: Path, mutate, match: str
) -> None:
    with pytest.raises(ConfigError, match=match):
        load_config(_with_experiments(config, tmp_path, mutate))


def test_allocation_weights_are_normalised(config: AppConfig, tmp_path: Path) -> None:
    def mutate(e: dict[str, Any]) -> None:
        e["ab_simulation"]["experiments"][1]["allocation"] = {"hybrid_rrf": 3, "xgb_base": 1}

    cfg = load_config(_with_experiments(config, tmp_path, mutate))
    assert cfg.experiments.ab_simulation.experiments[1].allocation == (
        ("hybrid_rrf", 0.75),
        ("xgb_base", 0.25),
    )


# --------------------------------------------------------------------------- #
# Assignment
# --------------------------------------------------------------------------- #
def test_assignment_is_deterministic_and_consistent_per_unit() -> None:
    units = [f"sim-us-{i:05d}" for i in range(300)]
    first = assign_units(THREE, 42, units)
    assert first == assign_units(THREE, 42, list(reversed(units)))  # order-independent
    assert first == assign_units(THREE, 42, units[:150] + units)  # repeats map the same
    assert all(assign_variant(THREE, 42, u) == first[u] for u in units)
    # existing units keep their arm when new units join
    more = assign_units(THREE, 42, [*units, *(f"sim-us-{i:05d}" for i in range(300, 400))])
    assert all(more[u] == first[u] for u in units)
    # another seed or experiment name gives an independent assignment
    assert assign_units(THREE, 7, units) != first
    other = replace(THREE, name="another-experiment")
    assert assign_units(other, 42, units) != first
    assert all(0.0 <= assignment_value("x", 1, u) < 1.0 for u in units)


def test_all_sessions_of_a_user_share_an_arm_and_session_unit_splits_them() -> None:
    sessions = {1: "u1", 2: "u1", 3: "u2", 4: "u1"}
    by_user = session_units(sessions, "user", "us")
    assert by_user == {1: "u1", 2: "u1", 3: "u2", 4: "u1"}
    arms = {q: assign_variant(THREE, 42, by_user[q]) for q in sessions}
    assert arms[1] == arms[2] == arms[4]
    by_session = session_units(sessions, "session", "us")
    assert len(set(by_session.values())) == 4
    assert by_session[1] == "session:us:1"


@pytest.mark.parametrize("experiment", [THREE, TWO])
def test_allocation_matches_the_configured_shares(experiment: ABExperimentConfig) -> None:
    units = [f"unit-{i}" for i in range(30_000)]
    check = allocation_check(experiment, assign_units(experiment, 42, units))
    for variant, share in experiment.allocation:
        assert check["observed_share"][variant] == pytest.approx(share, abs=0.01)
    assert check["p_value"] > 0.001 and check["dof"] == len(experiment.allocation) - 1


def test_sample_ratio_mismatch_is_detected() -> None:
    skewed = {f"u{i}": "hybrid_rrf" if i < 900 else "xgb_base" for i in range(1000)}
    check = allocation_check(
        replace(TWO, allocation=(("hybrid_rrf", 0.5), ("xgb_base", 0.5))), skewed
    )
    assert check["p_value"] < 1e-6


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
def test_cluster_bootstrap_difference_and_interval() -> None:
    rng = np.random.default_rng(0)
    control = {f"c{i}": list(rng.normal(0.40, 0.05, 10)) for i in range(60)}
    same = cluster_bootstrap_diff(control, control, resamples=500, seed=1)
    assert same["mean_diff"] == 0.0 and same["ci95_low"] < 0 < same["ci95_high"]
    shifted = {f"t{i}": list(rng.normal(0.50, 0.05, 10)) for i in range(60)}
    up = cluster_bootstrap_diff(control, shifted, resamples=500, seed=1)
    assert up["ci95_low"] > 0 and up["mean_diff"] == pytest.approx(0.1, abs=0.02)
    assert up["control_units"] == 60 and up["treatment_sessions"] == 600
    assert up == cluster_bootstrap_diff(control, shifted, resamples=500, seed=1)  # seeded
    assert math.isnan(cluster_bootstrap_diff({}, shifted)["mean_diff"])


def test_cluster_bootstrap_is_wider_than_session_bootstrap_for_correlated_sessions() -> None:
    rng = np.random.default_rng(3)

    def arm(prefix: str) -> dict[str, list[float]]:  # strong per-user effect
        return {
            f"{prefix}{i}": list(rng.normal(rng.normal(0.4, 0.15), 0.01, 20)) for i in range(40)
        }

    a, b = arm("a"), arm("b")
    clustered = cluster_bootstrap_diff(a, b, resamples=500, seed=2)
    flat_a = {f"a{i}-{j}": [v] for i, vals in enumerate(a.values()) for j, v in enumerate(vals)}
    flat_b = {f"b{i}-{j}": [v] for i, vals in enumerate(b.values()) for j, v in enumerate(vals)}
    naive = cluster_bootstrap_diff(flat_a, flat_b, resamples=500, seed=2)
    assert clustered["mean_diff"] == pytest.approx(naive["mean_diff"], abs=1e-4)
    width = clustered["ci95_high"] - clustered["ci95_low"]
    assert width > 2 * (naive["ci95_high"] - naive["ci95_low"])


def test_experiment_metrics_add_recall_at_100_to_the_phase5_set() -> None:
    ranked = [f"p{i}" for i in range(100)]
    m = experiment_metrics(ranked, {"p50": 1.0, "zz": 1.0}, {"p50", "zz"})
    assert set(m) == set(EXPERIMENT_METRICS)
    assert m["recall@10"] == 0.0 and m["recall@100"] == 0.5


# --------------------------------------------------------------------------- #
# Simulation over existing ranking variants
# --------------------------------------------------------------------------- #
def _toy_per_query(n_users: int = 30, per_user: int = 5) -> tuple[dict, dict[int, str], list[int]]:
    """Per-query metrics where xgb_base is +0.1 NDCG over RRF on every query."""
    rng = np.random.default_rng(5)
    per_query: dict[str, dict[str, dict[int, dict]]] = {
        ls: {s: {} for s in SYSTEMS} for ls in ("esci", "simulated_preference")
    }
    units: dict[int, str] = {}
    qid = 0
    for u in range(n_users):
        for _ in range(per_user):
            qid += 1
            units[qid] = f"user-{u}"
            base = float(rng.uniform(0.2, 0.6))
            pool = float(rng.uniform(0.4, 0.8))
            for ls in per_query:
                for system, shift in (
                    ("hybrid_rrf", 0.0),
                    ("xgb_base", 0.1),
                    ("xgb_personalized", 0.1),
                ):
                    m = dict.fromkeys(EXPERIMENT_METRICS, base + shift)
                    m["recall@100"] = pool  # identical across systems, as in reality
                    per_query[ls][system][qid] = m
    return per_query, units, sorted(units)


def test_simulated_experiment_measures_each_arm_on_its_own_sessions() -> None:
    per_query, units, evaluated = _toy_per_query()
    res = simulate_experiment(
        THREE,
        seed=42,
        per_query=per_query,
        query_units=units,
        evaluated=evaluated,
        resamples=300,
        bootstrap_seed=1,
    )
    arms = res["assignment"]["sessions_by_variant"]
    assert sum(arms.values()) == len(evaluated)
    assert sum(res["assignment"]["units_by_variant"].values()) == 30
    block = res["label_sets"]["esci"]
    for arm, m in block["arms"].items():
        own = [q for q in evaluated if assign_variant(THREE, 42, units[q]) == arm]
        assert m["sessions"] == len(own)
        assert m["ndcg@10"] == pytest.approx(
            np.mean([per_query["esci"][arm][q]["ndcg@10"] for q in own]), abs=1e-4
        )
    paired = block["paired_reference"]["xgb_base_minus_hybrid_rrf"]
    assert paired["ndcg@10"]["mean_diff"] == pytest.approx(0.1)
    assert paired["recall@100"]["mean_diff"] == 0.0  # same candidates for every arm
    ref = paired_bootstrap(
        [per_query["esci"]["hybrid_rrf"][q]["ndcg@10"] for q in evaluated],
        [per_query["esci"]["xgb_base"][q]["ndcg@10"] for q in evaluated],
        resamples=300,
        seed=1,
    )
    assert paired["ndcg@10"] == ref
    between = block["between_arm_differences"]["xgb_base_minus_hybrid_rrf"]["ndcg@10"]
    assert between["ci95_high"] - between["ci95_low"] > (
        paired["ndcg@10"]["ci95_high"] - paired["ndcg@10"]["ci95_low"]
    )
    cf = block["counterfactual_all_sessions"]
    assert all(m["sessions"] == len(evaluated) for m in cf.values())
    assert set(res["label_sets"]) == {"esci", "simulated_preference"}  # never pooled


def test_simulation_requires_metrics_for_every_arm() -> None:
    per_query, units, evaluated = _toy_per_query(3, 2)
    for ls in per_query:
        del per_query[ls]["xgb_personalized"]
    with pytest.raises(KeyError, match="xgb_personalized"):
        simulate_experiment(
            THREE,
            seed=1,
            per_query=per_query,
            query_units=units,
            evaluated=evaluated,
            resamples=10,
            bootstrap_seed=1,
        )


def test_assignment_rows_record_one_row_per_unit() -> None:
    _, units, evaluated = _toy_per_query(4, 3)
    rows = assignment_rows(THREE, 42, units, dict.fromkeys(evaluated, "us"), evaluated)
    assert len(rows) == 4 and all(r["sessions"] == 3 and r["locale"] == "us" for r in rows)
    assert {r["variant"] for r in rows} <= set(THREE.variants)
    assert set(rows[0]) == {"experiment", "unit_id", "locale", "variant", "sessions"}


def test_existing_systems_score_the_toy_candidates(config: AppConfig, models) -> None:  # noqa: F811
    cs = toy_set()
    sessions = {1: "u_est", 2: "cold_user"}
    scored = score_systems(
        config, cs, sessions, toy_profiles(), models["base"], models["personalized"]
    )
    assert set(scored.orders) == set(SYSTEMS)
    assert scored.orders["hybrid_rrf"][1] == ["P1", "P2", "P3", "NEW"]  # RRF order kept
    labels = {1: {"P1": "E", "P2": "E"}, 2: {"P4": "E"}}
    per_query, evaluated = per_query_metrics(
        config,
        cs,
        labels,
        sessions,
        {"u_est": frozenset({"sony"})},
        {"P2": "sony"},
        scored.orders,
        metric_fn=experiment_metrics,
    )
    assert evaluated == [1, 2]
    assert set(per_query["esci"]["xgb_base"][1]) == set(EXPERIMENT_METRICS)


# --------------------------------------------------------------------------- #
# Metadata ablation
# --------------------------------------------------------------------------- #
def test_masking_removes_categories_but_keeps_every_row() -> None:
    cs = toy_set()
    off = mask_categories(cs)
    assert len(off.products) == len(cs.products) and len(off.candidates) == len(cs.candidates)
    assert off.products["product_id"].tolist() == cs.products["product_id"].tolist()
    assert off.products["categories"].isna().all()
    assert cs.products["categories"].notna().any()  # the input is not modified
    assert configured_set(cs, True) is cs
    assert off.manifest["categories_masked"] is True


def test_disabled_categories_are_missing_not_zero() -> None:
    cs = toy_set()
    sessions = {1: "u_est", 2: "u_est"}
    builder = RankingFeatureBuilder("personalized", toy_profiles())
    on = builder.build("us", cs.candidates, cs.queries, cs.products, sessions)
    off_set = mask_categories(cs)
    off = builder.build("us", off_set.candidates, off_set.queries, off_set.products, sessions)
    assert on["product_has_category"].sum() > 0 and on["category_match"].notna().any()
    assert (off["product_has_category"] == 0).all()  # availability indicator: no metadata
    assert off["category_match"].isna().all()  # unknown, never "no match"
    assert off["user_category_affinity"].isna().all()
    unaffected = [
        c
        for c in on.columns
        if c not in ("category_match", "product_has_category", "user_category_affinity")
    ]
    pd.testing.assert_frame_equal(on[unaffected], off[unaffected])
    assert list(on.columns) == list(off.columns) == list(feature_names("personalized"))


def test_locale_without_categories_is_unaffected_by_the_ablation() -> None:
    cs = toy_set()
    products = cs.products.assign(categories=None)  # e.g. es / jp: no metadata at all
    es = type(cs)(cs.split, "es", cs.candidates, cs.queries.assign(query_category=None), products)
    builder = RankingFeatureBuilder("base")
    on = builder.build("es", es.candidates, es.queries, es.products, {})
    masked = mask_categories(es)
    off = builder.build("es", masked.candidates, masked.queries, masked.products, {})
    pd.testing.assert_frame_equal(on, off)
    assert category_coverage(es)["products_with_category"] == 0


def test_category_coverage_and_query_subsets() -> None:
    cs = toy_set()
    labels = {1: {"P1": "E", "P2": "E"}, 2: {"P4": "E"}}
    cov = category_coverage(cs, labels)
    assert cov["products_with_category"] == 3 and cov["products"] == 5
    assert cov["candidate_rows"] == 6 and cov["candidate_rows_with_category"] == 3
    assert cov["queries_with_query_category"] == 1
    assert cov["candidate_rows_with_category_match_defined"] == 2  # q1: P1 and NEW
    assert cov["exact_candidates_with_category"] == 2  # P1 (q1) and P4 (q2)
    subsets = query_subsets(cs)
    assert subsets == {"with_categorised_candidate": [1, 2], "with_category_match_signal": [1]}


def test_configuration_comparison_is_paired_per_query() -> None:
    per_query, _, evaluated = _toy_per_query(5, 4)
    off = {ls: {s: dict(rows) for s, rows in systems.items()} for ls, systems in per_query.items()}
    on = {
        ls: {
            s: {
                q: {**m, "ndcg@10": m["ndcg@10"] + (0.02 if s in COMPARED else 0)}
                for q, m in rows.items()
            }
            for s, rows in systems.items()
        }
        for ls, systems in per_query.items()
    }
    res = compare_configurations(on, off, {"all_queries": evaluated}, resamples=200, seed=1)
    block = res["all_queries"]["label_sets"]["esci"]
    assert block["on_minus_off"]["xgb_base:ndcg@10"]["mean_diff"] == pytest.approx(0.02)
    assert block["on_minus_off"]["xgb_base:recall@10"]["mean_diff"] == 0.0
    assert (
        block["means"]["categories_on"]["hybrid_rrf"]
        == block["means"]["categories_off"]["hybrid_rrf"]
    )
    assert res["all_queries"]["queries"] == len(evaluated)


def test_seed_replicate_summary_reports_spread_and_sign() -> None:
    by_seed = {}
    for seed, diff in ((1, 0.002), (2, -0.003), (42, -0.001)):
        on = {"us": {"xgb_base": 0.40 + diff}, "all": {"xgb_base": 0.40 + diff}}
        off = {"us": {"xgb_base": 0.40}, "all": {"xgb_base": 0.40}}
        by_seed[seed] = {"categories_on": on, "categories_off": off}
    s = replicate_summary(by_seed)["scopes"]["all"]["xgb_base"]
    assert s["on_minus_off"] == [0.002, -0.003, -0.001]
    assert s["seeds_on_higher"] == 1 and s["seeds_off_higher"] == 2
    assert s["min_on_minus_off"] == -0.003 and s["max_on_minus_off"] == 0.002


def test_ndcg_by_scope_pools_locales() -> None:
    pq_us, _, ev_us = _toy_per_query(2, 2)
    out = ndcg_by_scope({"us": (pq_us, ev_us)})
    assert set(out) == {"us", "all"} and out["us"] == out["all"]


def test_fit_rankers_is_reproducible_per_seed(config: AppConfig) -> None:
    names = feature_names("personalized")
    rng = np.random.default_rng(0)
    n_q, per = 30, 8
    pers = pd.DataFrame(rng.normal(size=(n_q * per, len(names))), columns=list(names)).astype(
        np.float32
    )
    pers["rrf_rank"] = np.tile(np.arange(1, per + 1), n_q).astype(np.float32)
    y = (pers["rrf_rank"] <= 2).astype(np.float32).to_numpy()
    data = TrainingData(
        pers[list(feature_names("base"))], pers, y, y, np.repeat(np.arange(n_q), per)
    )
    cfg = replace(config, ranking=replace(config.ranking, xgboost={**SMALL_XGB, "subsample": 0.7}))
    a = fit_rankers(cfg, data)
    b = fit_rankers(cfg, data)
    for name in ("base", "personalized"):
        assert a[name].metadata["target"] in {"esci_gain", "simulated_preference_gain"}
        assert a[name].metadata["params"]["random_state"] == config.project.random_seed
        x = data.base if name == "base" else data.personalized
        np.testing.assert_array_equal(a[name].predict(x), b[name].predict(x))
    c = fit_rankers(cfg, data, seed=7)
    assert c["base"].metadata["params"]["random_state"] == 7


def test_with_categories_sets_the_ranking_switch(config: AppConfig) -> None:
    assert with_categories(config, False).ranking.use_metadata_categories is False
    assert with_categories(config, True).ranking.use_metadata_categories is True


# --------------------------------------------------------------------------- #
# Cache-only candidates and split protection
# --------------------------------------------------------------------------- #
def test_cached_candidates_are_reused_and_never_built(ranker_cfg, hybrid, monkeypatch) -> None:  # noqa: F811
    import src.ranking.candidates as cand

    queries = pd.DataFrame({"query_id": [5, 6], "query": ["usb c cable", "wireless mouse"]})
    with pytest.raises(CandidateCacheError, match="no cached candidates"):
        load_cached_candidates(ranker_cfg, "validation", "us", queries)
    built = load_or_build_candidates(hybrid, "validation", "us", queries)
    assert index_fingerprints(ranker_cfg, "us") == {
        "bm25": hybrid.bm25.index("us").fingerprint,
        "semantic": hybrid.semantic.index("us").fingerprint,
    }

    def fail(*args, **kwargs):
        raise AssertionError("the cache-only loader must not build")

    monkeypatch.setattr(cand, "build_candidate_set", fail)
    cached = load_cached_candidates(ranker_cfg, "validation", "us", queries)
    pd.testing.assert_frame_equal(cached.candidates, built.candidates)
    assert cached.manifest["reused_chunks"] == cached.manifest["chunks"]
    stale = replace(ranker_cfg, hybrid=replace(ranker_cfg.hybrid, rrf_k=10.0))
    with pytest.raises(CandidateCacheError, match="hybrid"):
        load_cached_candidates(stale, "validation", "us", queries)


@pytest.mark.parametrize("split", ["test", "excluded"])
def test_experiments_refuse_the_test_split(config: AppConfig, split: str) -> None:
    with pytest.raises(ValueError):
        load_locale_inputs(config, split, "us", pd.DataFrame())
    with pytest.raises(ValueError):
        load_cached_candidates(config, split, "us", pd.DataFrame({"query_id": [1]}))


# --------------------------------------------------------------------------- #
# MLflow tracking
# --------------------------------------------------------------------------- #
@pytest.fixture
def mlflow_config(config: AppConfig, tmp_path: Path):
    pytest.importorskip("mlflow")
    tracking = tmp_path / "mlruns"
    return replace(
        config.mlflow,
        tracking_dir=tracking,
        tracking_uri="sqlite:///" + (tracking / "mlflow.db").as_posix(),
        artifact_dir=tracking / "artifacts",
        enabled=True,
    )


def test_metric_names_and_flattening() -> None:
    assert metric_name("us.esci.ndcg@10") == "us.esci.ndcg_at_10"
    assert metric_name("a:b|c") == "a_b_c"
    assert flatten({"a": {"b": 1, "c": {"d": 2}}, "e": 3}) == {"a.b": 1, "a.c.d": 2, "e": 3}


def test_tracker_logs_params_metrics_artifacts_and_failures(mlflow_config, tmp_path: Path) -> None:
    import mlflow

    tracker = ExperimentTracker(mlflow_config, "unit-test", tags={"git_commit": "abc"})
    report = tmp_path / "report.md"
    report.write_text("# report", encoding="utf-8")
    with tracker.run("parent") as parent_id:
        tracker.log_params({"locale": "us", "xgboost": {"max_depth": 6}, "seeds": [1, 2]})
        n = tracker.log_metrics(
            {"us": {"esci": {"ndcg@10": 0.4, "missing": None, "nan": float("nan")}}}
        )
        assert n == 1
        tracker.log_artifact(report)
        tracker.log_dict({"seed": 42}, "experiment_config.json")
        with tracker.run("child", nested=True):
            tracker.log_metrics({"diff": -0.01})
    with pytest.raises(RuntimeError), tracker.run("broken"):
        raise RuntimeError("boom")

    runs = mlflow.search_runs(experiment_ids=[tracker.experiment_id], output_format="list")
    by_name = {r.info.run_name: r for r in runs}
    assert set(by_name) == {"parent", "child", "broken"}
    p = by_name["parent"]
    assert p.info.run_id == parent_id and p.info.status == "FINISHED"
    assert p.data.params == {"locale": "us", "xgboost.max_depth": "6", "seeds": "[1, 2]"}
    assert p.data.metrics == {"us.esci.ndcg_at_10": 0.4}
    assert p.data.tags["git_commit"] == "abc"
    assert by_name["child"].data.tags["mlflow.parentRunId"] == parent_id
    assert by_name["broken"].info.status == "FAILED"
    assert by_name["broken"].data.tags["error_type"] == "RuntimeError"
    artifacts = {a.path for a in mlflow.MlflowClient().list_artifacts(parent_id)}
    assert {"report.md", "experiment_config.json"} <= artifacts
    # a second tracker reuses the experiment instead of creating another one
    assert ExperimentTracker(mlflow_config, "unit-test").experiment_id == tracker.experiment_id
    assert tracker.experiment_name == f"{mlflow_config.experiment_name}-unit-test"


def test_disabled_tracker_is_a_no_op(mlflow_config) -> None:
    tracker = ExperimentTracker(mlflow_config, "off", enabled=False)
    with tracker.run("x") as run_id:
        tracker.log_params({"a": 1})
        assert tracker.log_metrics({"m": 1.0}) == 0
    assert run_id is None and not mlflow_config.tracking_dir.exists()


# --------------------------------------------------------------------------- #
# Reports
# --------------------------------------------------------------------------- #
def _ab_evaluation() -> dict[str, Any]:
    per_query, units, evaluated = _toy_per_query()
    result = simulate_experiment(
        THREE,
        seed=42,
        per_query=per_query,
        query_units=units,
        evaluated=evaluated,
        resamples=100,
        bootstrap_seed=1,
    )
    return {
        "generated_at": "now",
        "split": "validation",
        "candidate_depth": 100,
        "assignment": {
            "seed": 42,
            "unit": "user",
            "bootstrap_resamples": 100,
            "bootstrap_seed": 1,
            "between_arm_interval": "cluster bootstrap",
        },
        "models": {},
        "data": {
            "us": {"queries": 150, "evaluated_queries": 150, "candidates": 15000, "users": 30}
        },
        "experiments": {
            THREE.name: {
                "config": {
                    "control": THREE.control,
                    "allocation": [list(a) for a in THREE.allocation],
                },
                "results": {"us": result, "all": result},
            }
        },
    }


def test_ab_report_separates_real_simulated_and_offline_results() -> None:
    text = render_ab_report(_ab_evaluation())
    assert NOT_ONLINE_NOTICE in text
    assert "Real ESCI relevance evaluation" in text and "SIMULATED preference evaluation" in text
    assert "Offline assignment simulation" in text
    assert "Real ESCI relevance labels" in text and "SIMULATED preference target" in text
    assert "assignment noise" in text and "Paired reference" in text
    assert "## 7. Limitations" in text and "not an online test" in text.lower()
    assert "production" not in text.lower()


def test_ab_report_flags_assignment_imbalance_and_sign_flips() -> None:
    ev = _ab_evaluation()
    block = ev["experiments"][THREE.name]["results"]["us"]["label_sets"]["esci"]
    comp = "xgb_base_minus_hybrid_rrf"
    block["between_arm_differences"][comp]["recall@100"] = {
        "mean_diff": 0.04,
        "ci95_low": 0.01,
        "ci95_high": 0.07,
    }
    block["between_arm_differences"][comp]["ndcg@10"] = {
        "mean_diff": -0.03,
        "ci95_low": -0.07,
        "ci95_high": 0.01,
    }
    text = render_ab_report(ev)
    assert "The A/A check failed" in text and "us xgb_base - hybrid_rrf" in text
    assert "not in retrieval" in text and "sample-ratio p = " in text
    assert "opposite sign" in text


def test_ablation_report_renders_from_results() -> None:
    per_query, _, evaluated = _toy_per_query(5, 4)
    cmp = compare_configurations(
        per_query, per_query, {"all_queries": evaluated}, resamples=50, seed=1
    )
    cov = {
        "products": 5,
        "products_with_category": 0,
        "candidate_rows": 6,
        "candidate_rows_with_category": 0,
        "candidate_row_share_with_category": 0.0,
        "queries": 2,
        "queries_with_query_category": 0,
        "candidate_rows_with_category_match_defined": 0,
    }
    model = {
        "training": {"best_iteration": 10, "early_stopping_best_score": 0.5},
        "model_sha256": "abc",
        "category_feature_importance": {"features": {}, "total_share": 0.0},
    }
    ev = {
        "generated_at": "now",
        "split": "validation",
        "models_dir": "models/experiments/metadata_ablation",
        "coverage": {"es": {"validation": cov}},
        "training": {c: {"models": {"base": model}} for c in ("categories_off", "categories_on")},
        "reproducibility": {"base_matches_phase5": True},
        "results": {"es": cmp, "all": cmp},
    }
    text = render_ablation_report(ev)
    assert "decision A3" in text and "not *no category*" in text
    assert "bit for bit" in text and "no on - off interval excluded zero" in text
    assert "**not robustly established**" in text and "zero value" in text
    assert "## 9. Reproduce" in text


def test_verdict_labels() -> None:
    assert verdict({"mean_diff": 0.1, "ci95_low": 0.05, "ci95_high": 0.2}) == "higher"
    assert verdict({"mean_diff": -0.1, "ci95_low": -0.2, "ci95_high": -0.05}) == "lower"
    assert verdict({"mean_diff": 0.0, "ci95_low": -0.1, "ci95_high": 0.1}).startswith("no ")
    assert verdict(None) == "n/a"
