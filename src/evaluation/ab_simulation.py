"""Offline A/B test simulation over the existing ranking systems (Phase 7).

This is **not** an online A/B test. No traffic is served, no user behaviour is observed
and no interaction is generated. It replays the validation split offline:

1. Every validation query is a *session* of the SIMULATED user Phase 5 paired it with.
2. Each experiment unit (the simulated user by default, or the single session) is
   assigned to one arm by a deterministic hash of ``experiment name | seed | unit id``,
   mapped onto the configured traffic shares. The same unit always gets the same arm,
   independent of processing order, and adding units never moves existing ones.
3. Every arm is an existing Phase 5 system: ``hybrid_rrf`` (Phase 4 RRF order),
   ``xgb_base`` (model A) or ``xgb_personalized`` (deployed policy: model B for users
   with enough history, model A otherwise). All arms re-order the same cached candidates.
4. Each arm is measured only on its own sessions, against the real ESCI labels and,
   separately, the SIMULATED preference target. The difference between arms gets a 95%
   bootstrap interval that resamples *units* within each arm (sessions of one user
   are correlated).
5. Because every system can be scored on every query offline, the paired comparison on
   all queries is reported next to it as the reference (the Phase 5 method).

Recall@100 is the same for every arm on a given query (all re-rank the same 100
candidates), so its between-arm difference measures assignment noise only.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np

from src.ranking.evaluation import ranking_metrics
from src.retrieval.evaluation import recall_at_k
from src.retrieval.hybrid_evaluation import paired_bootstrap
from src.utils.config import ABExperimentConfig

EXPERIMENT_METRICS: tuple[str, ...] = (
    "ndcg@10",
    "recall@10",
    "mrr@10",
    "hit_rate@10",
    "recall@100",
)
# Identical across arms per query (same candidate pool): a pure assignment-noise check.
POOL_METRIC = "recall@100"
NOT_ONLINE_NOTICE = (
    "Offline simulation on historical validation data with SIMULATED users. It is not an "
    "online A/B test: no real users were exposed, no behaviour was observed, and the "
    "results do not establish real-world causal effects."
)


def experiment_metrics(
    ranked: Sequence[str], gains: Mapping[str, float], relevant: set[str]
) -> dict[str, float | None]:
    """Phase 5 metrics plus Recall@100 (candidate-pool recall)."""
    return ranking_metrics(ranked, gains, relevant) | {
        "recall@100": recall_at_k(ranked, relevant, 100)
    }


# --------------------------------------------------------------------------- #
# Assignment
# --------------------------------------------------------------------------- #
def assignment_value(experiment: str, seed: int, unit_id: str) -> float:
    """Deterministic pseudo-uniform number in [0, 1) for one unit of one experiment."""
    digest = hashlib.sha256(f"{experiment}|{seed}|{unit_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2.0**64


def assign_variant(experiment: ABExperimentConfig, seed: int, unit_id: str) -> str:
    """The arm of ``unit_id``: its hash value mapped onto the cumulative traffic shares."""
    value = assignment_value(experiment.name, seed, unit_id)
    cumulative = 0.0
    for variant, share in experiment.allocation:
        cumulative += share
        if value < cumulative:
            return variant
    return experiment.allocation[-1][0]  # shares sum to 1 up to float rounding


def session_units(sessions: Mapping[int, str | None], unit: str, locale: str) -> dict[int, str]:
    """Experiment unit of every query session (``user`` or ``session``)."""
    out: dict[int, str] = {}
    for qid, user in sessions.items():
        session = f"session:{locale}:{int(qid)}"
        out[int(qid)] = user if unit == "user" and user else session
    return out


def assign_units(experiment: ABExperimentConfig, seed: int, units: Iterable[str]) -> dict[str, str]:
    """Unit id -> arm, for every distinct unit."""
    return {u: assign_variant(experiment, seed, u) for u in sorted(set(units))}


def allocation_check(
    experiment: ABExperimentConfig, unit_variants: Mapping[str, str]
) -> dict[str, Any]:
    """Observed vs configured unit shares, with a chi-square sample-ratio-mismatch test."""
    from scipy.stats import chi2

    n = len(unit_variants)
    observed = dict.fromkeys(experiment.variants, 0)
    for variant in unit_variants.values():
        observed[variant] += 1
    expected = {v: share * n for v, share in experiment.allocation}
    stat = sum(
        (observed[v] - expected[v]) ** 2 / expected[v] for v in experiment.variants if expected[v]
    )
    dof = len(experiment.variants) - 1
    return {
        "units": n,
        "observed_units": observed,
        "observed_share": {v: round(c / n, 4) if n else None for v, c in observed.items()},
        "configured_share": {v: round(s, 4) for v, s in experiment.allocation},
        "chi2": round(float(stat), 4),
        "dof": dof,
        "p_value": round(float(chi2.sf(stat, dof)), 4) if n else None,
    }


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
def _unit_arrays(values_by_unit: Mapping[str, Sequence[float]]) -> tuple[np.ndarray, np.ndarray]:
    sums = np.array([float(np.sum(v)) for v in values_by_unit.values() if len(v)], dtype=float)
    counts = np.array([len(v) for v in values_by_unit.values() if len(v)], dtype=float)
    return sums, counts


def cluster_bootstrap_diff(
    control: Mapping[str, Sequence[float]],
    treatment: Mapping[str, Sequence[float]],
    *,
    resamples: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Treatment minus control session mean, for two independent arms.

    ``control`` / ``treatment`` map each unit to its sessions' metric values. The 95%
    percentile interval resamples units with replacement within each arm, so sessions
    of the same unit stay together (a cluster bootstrap; with one session per unit it is
    the ordinary two-sample bootstrap).
    """
    c_sums, c_counts = _unit_arrays(control)
    t_sums, t_counts = _unit_arrays(treatment)
    if not len(c_sums) or not len(t_sums):
        nan = float("nan")
        return {"mean_diff": nan, "ci95_low": nan, "ci95_high": nan}
    point = t_sums.sum() / t_counts.sum() - c_sums.sum() / c_counts.sum()
    rng = np.random.default_rng(seed)
    ci = rng.integers(0, len(c_sums), size=(resamples, len(c_sums)))
    ti = rng.integers(0, len(t_sums), size=(resamples, len(t_sums)))
    diffs = t_sums[ti].sum(axis=1) / t_counts[ti].sum(axis=1) - c_sums[ci].sum(axis=1) / c_counts[
        ci
    ].sum(axis=1)
    return {
        "mean_diff": round(float(point), 4),
        "ci95_low": round(float(np.percentile(diffs, 2.5)), 4),
        "ci95_high": round(float(np.percentile(diffs, 97.5)), 4),
        "control_units": len(c_sums),
        "treatment_units": len(t_sums),
        "control_sessions": int(c_counts.sum()),
        "treatment_sessions": int(t_counts.sum()),
    }


def _mean(values: Sequence[float]) -> float | None:
    return round(float(np.mean(values)), 4) if len(values) else None


# --------------------------------------------------------------------------- #
# One experiment over a set of evaluated sessions
# --------------------------------------------------------------------------- #
def simulate_experiment(
    experiment: ABExperimentConfig,
    *,
    seed: int,
    per_query: Mapping[str, Mapping[str, Mapping[int, Mapping[str, float | None]]]],
    query_units: Mapping[int, str],
    evaluated: Sequence[int],
    resamples: int,
    bootstrap_seed: int,
    metrics: Sequence[str] = EXPERIMENT_METRICS,
) -> dict[str, Any]:
    """Assign, measure each arm on its own sessions, and compare arms with the control.

    ``per_query[label_set][system][query_id]`` must hold every arm's metrics for every
    evaluated query (from :func:`src.ranking.evaluation.per_query_metrics`).
    """
    qids = sorted(int(q) for q in evaluated)
    unit_arm = assign_units(experiment, seed, (query_units[q] for q in qids))
    arm_of = {q: unit_arm[query_units[q]] for q in qids}
    arm_qids = {v: [q for q in qids if arm_of[q] == v] for v in experiment.variants}
    result: dict[str, Any] = {
        "experiment": experiment.name,
        "control": experiment.control,
        "assignment": {
            "units_by_variant": {
                v: len({query_units[q] for q in arm_qids[v]}) for v in experiment.variants
            },
            "sessions_by_variant": {v: len(arm_qids[v]) for v in experiment.variants},
            "allocation_check": allocation_check(experiment, unit_arm),
        },
        "label_sets": {},
    }
    treatments = [v for v in experiment.variants if v != experiment.control]
    for label_set, systems in per_query.items():
        missing = sorted(set(experiment.variants) - set(systems))
        if missing:
            raise KeyError(f"no per-query metrics for variants {missing}")
        arms: dict[str, Any] = {}
        for v in experiment.variants:
            rows = [systems[v][q] for q in arm_qids[v]]
            arms[v] = {"sessions": len(rows)} | {
                m: _mean([r[m] for r in rows if r.get(m) is not None]) for m in metrics
            }
        counterfactual: dict[str, Any] = {}
        for v in experiment.variants:  # every system on every session (offline only)
            rows = [systems[v][q] for q in qids]
            counterfactual[v] = {"sessions": len(rows)} | {
                m: _mean([r[m] for r in rows if r.get(m) is not None]) for m in metrics
            }
        between: dict[str, Any] = {}
        paired: dict[str, Any] = {}
        for t in treatments:
            key = f"{t}_minus_{experiment.control}"
            between[key], paired[key] = {}, {}
            for m in metrics:
                by_unit: dict[str, dict[str, list[float]]] = {experiment.control: {}, t: {}}
                for arm in (experiment.control, t):
                    for q in arm_qids[arm]:
                        value = systems[arm][q].get(m)
                        if value is not None:
                            by_unit[arm].setdefault(query_units[q], []).append(float(value))
                between[key][m] = cluster_bootstrap_diff(
                    by_unit[experiment.control],
                    by_unit[t],
                    resamples=resamples,
                    seed=bootstrap_seed,
                )
                both = [
                    q
                    for q in qids
                    if systems[t][q].get(m) is not None
                    and systems[experiment.control][q].get(m) is not None
                ]
                paired[key][m] = paired_bootstrap(
                    [systems[experiment.control][q][m] for q in both],
                    [systems[t][q][m] for q in both],
                    resamples=resamples,
                    seed=bootstrap_seed,
                )
        result["label_sets"][label_set] = {
            "arms": arms,
            "between_arm_differences": between,
            "counterfactual_all_sessions": counterfactual,
            "paired_reference": paired,
        }
    return result


def assignment_rows(
    experiment: ABExperimentConfig,
    seed: int,
    query_units: Mapping[int, str],
    query_locale: Mapping[int, str],
    evaluated: Sequence[int],
) -> list[dict[str, Any]]:
    """One row per unit: unit id, locale, arm and number of evaluated sessions."""
    sessions: dict[str, int] = {}
    locales: dict[str, str] = {}
    for q in evaluated:
        unit = query_units[int(q)]
        sessions[unit] = sessions.get(unit, 0) + 1
        locales[unit] = query_locale[int(q)]
    return [
        {
            "experiment": experiment.name,
            "unit_id": unit,
            "locale": locales[unit],
            "variant": assign_variant(experiment, seed, unit),
            "sessions": sessions[unit],
        }
        for unit in sorted(sessions)
    ]
