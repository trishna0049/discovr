"""Markdown reports of the Phase 7 offline experiments (``reports/experiments/``).

Every number in a report comes from the experiment's JSON output; the interpretation
bullets are derived from those numbers (which intervals exclude zero, by how much),
followed by fixed caveats. Three things are always kept apart: real ESCI relevance
evaluation, the SIMULATED preference evaluation, and the offline assignment simulation.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

from src.data.reporting import md_table
from src.evaluation.ab_simulation import EXPERIMENT_METRICS, NOT_ONLINE_NOTICE, POOL_METRIC
from src.ranking.report import BINARY_NOTE, LABEL_TITLES

VARIANT_TITLES = {
    "hybrid_rrf": "Phase 4 hybrid RRF order (baseline)",
    "xgb_base": "Model A: non-personalised XGBRanker",
    "xgb_personalized": "Model B policy: personalised XGBRanker for users with >= 3 "
    "interactions, model A otherwise",
}
METRIC_TITLES = {
    "ndcg@10": "NDCG@10",
    "recall@10": "Recall@10",
    "mrr@10": "MRR@10",
    "hit_rate@10": "Hit rate@10",
    "recall@100": "Recall@100",
}
SEPARATION = (
    "Three different things are reported and must not be conflated:\n\n"
    "1. **Real ESCI relevance evaluation**: human relevance judgements (E 1.0, S 0.1, "
    "C 0.01, I 0.0; unjudged = 0). They are query-level, not user-level.\n"
    "2. **SIMULATED preference evaluation**: the ESCI gain doubled when a product's "
    "brand is a latent brand of the session's synthetic user. It measures recovery of a "
    "signal DISCOVR generated itself, and says nothing about real users.\n"
    "3. **Offline assignment simulation**: how arms would be split and compared in an "
    "A/B test, replayed on historical validation queries. No user saw any ranking."
)
Add = Callable[..., None]


def _f(value: Any, digits: int = 4) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    if isinstance(value, int):
        return f"{value:,}"
    return str(value)


def _ci(c: dict[str, Any] | None) -> str:
    if not c or c.get("mean_diff") is None or c.get("ci95_low") is None:
        return "-"
    return f"{c['mean_diff']:+.4f} [{c['ci95_low']:+.4f}, {c['ci95_high']:+.4f}]"


def _excludes_zero(c: dict[str, Any] | None) -> bool:
    if not c or c.get("ci95_low") is None:
        return False
    return c["ci95_low"] > 0 or c["ci95_high"] < 0


def verdict(c: dict[str, Any] | None) -> str:
    """``higher`` / ``lower`` when the 95% interval excludes zero, else no difference."""
    if not c or c.get("ci95_low") is None:
        return "n/a"
    if c["ci95_low"] > 0:
        return "higher"
    if c["ci95_high"] < 0:
        return "lower"
    return "no detectable difference"


def _width(c: dict[str, Any] | None) -> float | None:
    if not c or c.get("ci95_low") is None:
        return None
    return c["ci95_high"] - c["ci95_low"]


def _scopes(results: dict[str, Any]) -> Iterable[str]:
    return [s for s in results if s != "all"] + (["all"] if "all" in results else [])


def _scope_title(scope: str) -> str:
    return "all locales (pooled)" if scope == "all" else scope


# --------------------------------------------------------------------------- #
# A/B simulation
# --------------------------------------------------------------------------- #
def _ab_header(ev: dict[str, Any], add: Add) -> None:
    a = ev["assignment"]
    add("# DISCOVR Phase 7: offline A/B test simulation")
    add()
    add(f"> **{NOT_ONLINE_NOTICE}**")
    add()
    add(
        f"Generated {ev['generated_at']} · split: **{ev['split']}** (the official test split "
        "is never read) · candidates: the cached Phase 4 hybrid top "
        f"{ev['candidate_depth']} of every query, re-ordered by each arm."
    )
    add()
    add("## 1. Objective")
    add()
    add(
        "Show how the existing ranking systems would be compared in an A/B test, using "
        "deterministic, reproducible assignment of simulated users to arms, and contrast "
        "that with the paired offline comparison that scores every system on every query. "
        "No ranking algorithm is new: the arms are the Phase 4 / Phase 5 systems."
    )
    add()
    add("## 2. What is real and what is simulated")
    add()
    add(SEPARATION)
    add()
    add("## 3. Configuration")
    add()
    add(
        md_table(
            ["Setting", "Value"],
            [
                ["Assignment unit", a["unit"]],
                ["Assignment seed", a["seed"]],
                ["Assignment rule", "sha256(experiment | seed | unit id) -> [0, 1) -> shares"],
                ["Bootstrap resamples", a["bootstrap_resamples"]],
                ["Bootstrap seed", a["bootstrap_seed"]],
                ["Between-arm interval", a["between_arm_interval"]],
                ["Paired reference interval", "paired bootstrap over queries (Phase 5 method)"],
            ],
        )
    )
    add()
    add(md_table(["Variant", "System"], [[v, VARIANT_TITLES[v]] for v in VARIANT_TITLES]))
    add()
    rows = [
        [
            name,
            e["config"]["control"],
            ", ".join(f"{v} {s:.1%}" for v, s in e["config"]["allocation"]),
        ]
        for name, e in ev["experiments"].items()
    ]
    add(md_table(["Experiment", "Control", "Allocation (traffic share)"], rows))
    add()
    models = ev.get("models", {})
    if models:
        add(
            md_table(
                ["Model", "Feature set", "Target", "Categories", "Model SHA-256 (prefix)"],
                [
                    [
                        n,
                        m.get("feature_set"),
                        m.get("target"),
                        "on" if m.get("metadata_categories") else "off",
                        str(m.get("model_sha256", ""))[:16],
                    ]
                    for n, m in models.items()
                ],
            )
        )
        add()
    add("## 4. Data")
    add()
    add(
        md_table(
            [
                "Locale",
                "Validation queries",
                "Evaluated (labelled)",
                "Candidates",
                "Simulated users",
            ],
            [
                [loc, d["queries"], d["evaluated_queries"], d["candidates"], d["users"]]
                for loc, d in ev["data"].items()
            ],
        )
    )
    add()
    add(
        "Each validation query is one session of the simulated user Phase 5 paired it with "
        "(deterministic). Sessions are not generated, and no interaction is written."
    )
    add()


def _ab_experiment(index: int, name: str, exp: dict[str, Any], add: Add) -> None:
    results = exp["results"]
    control = exp["config"]["control"]
    add(f"## 5.{index} Experiment `{name}` (control: `{control}`)")
    add()
    add("### Assignment")
    add()
    rows = []
    for scope in _scopes(results):
        r = results[scope]["assignment"]
        chk = r["allocation_check"]
        rows.append(
            [
                _scope_title(scope),
                ", ".join(f"{v} {n:,}" for v, n in r["units_by_variant"].items()),
                ", ".join(f"{v} {n:,}" for v, n in r["sessions_by_variant"].items()),
                f"chi2 {chk['chi2']:.2f}, p = {_f(chk['p_value'], 3)}",
            ]
        )
    add(md_table(["Scope", "Units per arm", "Sessions per arm", "Sample-ratio check"], rows))
    add()
    add(
        "The sample-ratio check compares observed unit counts with the configured shares "
        "(chi-square). A small p-value would indicate a broken assignment; with a few "
        "hundred users per locale, unequal *session* counts per arm are expected because "
        "users have different numbers of sessions."
    )
    add()
    for label_set, title in LABEL_TITLES.items():
        add(f"### {title}")
        add()
        rows = []
        for scope in _scopes(results):
            block = results[scope]["label_sets"][label_set]
            for v, m in block["arms"].items():
                rows.append(
                    [_scope_title(scope), v, m["sessions"], *(_f(m[k]) for k in EXPERIMENT_METRICS)]
                )
        add("Each arm measured on **its own** sessions only (as in an A/B test):")
        add()
        add(md_table(["Scope", "Arm", "Sessions", *METRIC_TITLES.values()], rows))
        add()
        rows = []
        for scope in _scopes(results):
            block = results[scope]["label_sets"][label_set]
            for comp, per_metric in block["between_arm_differences"].items():
                for m in EXPERIMENT_METRICS:
                    b, p = per_metric[m], block["paired_reference"][comp][m]
                    wb, wp = _width(b), _width(p)
                    ratio = f"{wb / wp:.1f}x" if wb is not None and wp else "-"
                    rows.append(
                        [
                            _scope_title(scope),
                            comp.replace("_minus_", " - "),
                            METRIC_TITLES[m],
                            _ci(b),
                            verdict(b),
                            _ci(p),
                            verdict(p),
                            ratio,
                        ]
                    )
        add(
            "Differences (treatment - control). *Between arms*: the simulated A/B estimate "
            "with a unit-level bootstrap interval. *Paired reference*: both systems scored "
            "on every session (possible only offline). *Width ratio*: between-arm interval "
            "width / paired interval width."
        )
        add()
        add(
            md_table(
                [
                    "Scope",
                    "Comparison",
                    "Metric",
                    "Between arms [95% CI]",
                    "Verdict",
                    "Paired reference [95% CI]",
                    "Verdict",
                    "Width ratio",
                ],
                rows,
            )
        )
        add()
    add(BINARY_NOTE)
    add()


def _ab_findings(ev: dict[str, Any], add: Add) -> None:
    add("## 6. Interpretation")
    add()
    for name, exp in ev["experiments"].items():
        results = exp["results"]
        between_hits = paired_hits = total = 0
        ratios: list[float] = []
        noise: list[float] = []
        imbalanced: list[str] = []
        flipped: list[str] = []
        for scope in _scopes(results):
            block = results[scope]["label_sets"]["esci"]
            for comp, per_metric in block["between_arm_differences"].items():
                b = per_metric["ndcg@10"]
                p = block["paired_reference"][comp]["ndcg@10"]
                total += 1
                between_hits += _excludes_zero(b)
                paired_hits += _excludes_zero(p)
                if _width(b) is not None and _width(p):
                    ratios.append(_width(b) / _width(p))
                label = f"{_scope_title(scope)} {comp.replace('_minus_', ' - ')}"
                pool = per_metric[POOL_METRIC]
                if pool.get("mean_diff") is not None:
                    noise.append(abs(pool["mean_diff"]))
                    if _excludes_zero(pool):
                        srm = results[scope]["assignment"]["allocation_check"]["p_value"]
                        imbalanced.append(
                            f"{label} (Recall@100 {_ci(pool)}; sample-ratio p = {_f(srm, 2)})"
                        )
                if (
                    _excludes_zero(p)
                    and b.get("mean_diff") is not None
                    and (b["mean_diff"] > 0) != (p["mean_diff"] > 0)
                ):
                    flipped.append(f"{label} (between arms {_ci(b)}, paired {_ci(p)})")
        add(f"**`{name}`** (real ESCI labels, NDCG@10):")
        add()
        add(
            f"- The simulated A/B interval excluded zero in {between_hits} of {total} "
            f"comparisons (locales and pooled); the paired reference did in {paired_hits} of "
            f"{total}."
        )
        if ratios:
            add(
                f"- Between-arm intervals were {min(ratios):.1f}x to {max(ratios):.1f}x as wide "
                "as the paired intervals: splitting traffic leaves each system fewer "
                "sessions, and sessions of one user are correlated."
            )
        if noise:
            add(
                f"- Recall@100 is identical for every arm on any given query, so its "
                f"between-arm differences (up to {max(noise):.4f} in absolute value) are pure "
                "assignment noise: a built-in A/A check."
            )
        if imbalanced:
            add(
                f"- The A/A check failed (Recall@100 interval excludes zero) in {len(imbalanced)} "
                f"of {total} checks: "
                + "; ".join(imbalanced)
                + ". Every arm re-ranks the same cached candidates, so this is a difference "
                "between the assigned query populations, not in retrieval: by chance, one "
                "arm's sessions had candidate pools holding a larger share of their "
                "Exact-labelled products. The unit counts match the allocation (sample-ratio "
                "p above), so the assignment itself is not broken; a 95% interval excludes "
                "zero by chance in about 1 of 20 checks. Between-arm differences in those "
                "scopes mix the ranking effect with this imbalance."
            )
        if flipped:
            add(
                "- The between-arm estimate has the opposite sign to a paired difference "
                "whose interval excludes zero in: " + "; ".join(flipped) + "."
            )
        add()
    add(
        "- The paired reference reproduces the Phase 5 comparison (same models, candidates "
        "and labels). The simulation adds the experiment mechanics (assignment, allocation "
        "check, between-arm intervals), not new evidence about ranking quality."
    )
    add(
        "- Differences on the SIMULATED preference target only show how well a system "
        "recovers a synthetic signal; they are not evidence about real users."
    )
    add()


def _ab_limitations(add: Add) -> None:
    add("## 7. Limitations")
    add()
    for line in (
        "Not an online test: no exposure, no behaviour, no novelty or position effects, no "
        "interference between users. Offline metrics on historical labels stand in for "
        "outcomes an online test would measure (clicks, purchases).",
        "All users and their histories are SIMULATED; each validation query is paired with "
        "one synthetic user deterministically. Real-user effects are unknown.",
        "ESCI labels are query-level and incomplete (about 20 judged products per query; "
        "unjudged = not relevant), so absolute values are lower bounds.",
        "Few units: 300 / 100 / 100 simulated users per locale. User-level assignment "
        "therefore gives wide intervals; this is a property of the simulated population, "
        "not of the method.",
        "One fixed assignment seed is reported; a different seed gives a different split "
        "and different between-arm estimates (that variability is what the between-arm "
        "intervals describe).",
        "No sequential testing, power analysis or multiple-comparison correction is applied; "
        "intervals are per comparison.",
    ):
        add(f"- {line}")
    add()


def _reproduce(add: Add, script: str, section: int) -> None:
    add(f"## {section}. Reproduce")
    add()
    add("```powershell")
    add(f"python {script}            # writes reports/experiments/ and logs to MLflow")
    add(f"python {script} --no-mlflow")
    add("mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db   # browse runs locally")
    add("```")
    add()
    add(
        "Inputs are the cached Phase 5 candidates, the saved models and the simulated "
        "interaction files; the run never retrieves, rebuilds or writes them. The same "
        "configuration and inputs give the same results."
    )
    add()


def render_ab_report(ev: dict[str, Any]) -> str:
    """Markdown report of an A/B simulation run (``ab_simulation.json``)."""
    lines: list[str] = []

    def add(text: str = "") -> None:
        lines.append(text)

    _ab_header(ev, add)
    for index, (name, exp) in enumerate(ev["experiments"].items(), 1):
        _ab_experiment(index, name, exp, add)
    _ab_findings(ev, add)
    _ab_limitations(add)
    _reproduce(add, "scripts/run_ab_simulation.py", 8)
    return "\n".join(lines).rstrip() + "\n"


# --------------------------------------------------------------------------- #
# Metadata ablation
# --------------------------------------------------------------------------- #
def _ablation_header(ev: dict[str, Any], add: Add) -> None:
    add("# DISCOVR Phase 7: metadata ablation (Phase 1 decision A3)")
    add()
    add(
        f"Generated {ev['generated_at']} · evaluation split: **{ev['split']}** · training: "
        "the Phase 5 training sample · the official test split is never read."
    )
    add()
    add("## 1. Objective")
    add()
    add(
        "Phase 1 decision A3 allows Amazon-metadata categories as optional features and asks "
        "for every model to be compared with and without them. Question: does the sparse "
        "category information (us only) add measurable ranking value?"
    )
    add()
    add("## 2. Design")
    add()
    for line in (
        "`categories_on`: the Phase 5 setting. `categories_off`: the same cached candidate "
        "sets with every product's category path removed in memory.",
        "Off means: `product_has_category` = 0 for every product (an availability "
        "indicator: *no metadata available*, not *no category*), and `category_match` and "
        "`user_category_affinity` missing (NaN). Missing values stay missing; no product, "
        "candidate or query is removed; the feature list and order are unchanged.",
        "Both models (A: non-personalised; B: personalised, simulated target) are retrained "
        "per configuration on the same training queries, candidates, labels, parameters, "
        "seed and early-stopping split. Evaluation uses all validation queries and the same "
        "candidates; differences are paired by query (bootstrap, 95%).",
        "The Phase 5 models and reports are not modified; ablation models are saved under "
        f"`{ev['models_dir']}`.",
    ):
        add(f"- {line}")
    add()
    add(SEPARATION.split("\n\n3.")[0])
    add()


def _coverage(ev: dict[str, Any], add: Add) -> None:
    add("## 3. Category coverage")
    add()
    rows = []
    for loc, splits in ev["coverage"].items():
        for split, c in splits.items():
            rows.append(
                [
                    loc,
                    split,
                    c["products_with_category"],
                    c["products"],
                    c["candidate_rows_with_category"],
                    _f(c["candidate_row_share_with_category"]),
                    c["queries_with_query_category"],
                    c["queries"],
                    c["candidate_rows_with_category_match_defined"],
                    c.get("exact_candidates_with_category", "-"),
                ]
            )
    add(
        md_table(
            [
                "Locale",
                "Split",
                "Candidate products with category",
                "Candidate products",
                "Candidate rows with category",
                "Row share",
                "Queries with a query category",
                "Queries",
                "Rows where category_match is defined",
                "Exact (E) candidates with category",
            ],
            rows,
        )
    )
    add()
    cat = ev.get("catalogue", {})
    if cat:
        add(
            f"Catalogue: {cat['products_with_category']:,} us products have a category path "
            f"({cat['title_consistent_matches']:,} title-consistent ID matches, decision A3). "
            "es and jp have none."
        )
        add()


def _training(ev: dict[str, Any], add: Add) -> None:
    add("## 4. Training")
    add()
    rows = []
    for conf, t in ev["training"].items():
        for name, m in t["models"].items():
            imp = m["category_feature_importance"]
            rows.append(
                [
                    conf,
                    name,
                    m["training"]["best_iteration"],
                    _f(m["training"]["early_stopping_best_score"]),
                    f"{imp['total_share']:.4%}",
                    str(m["model_sha256"])[:16],
                ]
            )
    add(
        md_table(
            [
                "Configuration",
                "Model",
                "Best iteration",
                "Early-stopping NDCG@10",
                "Category features' gain share",
                "SHA-256 (prefix)",
            ],
            rows,
        )
    )
    add()
    rep = ev.get("reproducibility", {})
    if rep:
        same = all(rep.values())
        add(
            "Reproducibility: retraining `categories_on` "
            + (
                "reproduced the saved Phase 5 models bit for bit (identical model checksums)."
                if same
                else f"did not reproduce every saved Phase 5 model exactly ({rep}); both "
                "configurations are therefore compared with their retrained models."
            )
        )
        add()


def _ablation_results(ev: dict[str, Any], add: Add) -> None:
    add("## 5. Results (all validation queries)")
    add()
    results = ev["results"]
    for label_set, title in LABEL_TITLES.items():
        add(f"### {title}")
        add()
        rows = []
        for scope in _scopes(results):
            block = results[scope]["all_queries"]["label_sets"][label_set]
            for key, c in block["on_minus_off"].items():
                system, metric = key.split(":")
                rows.append(
                    [
                        _scope_title(scope),
                        system,
                        METRIC_TITLES[metric],
                        _f(block["means"]["categories_off"][system][metric]),
                        _f(block["means"]["categories_on"][system][metric]),
                        _ci(c),
                        verdict(c),
                    ]
                )
        add(
            md_table(
                ["Scope", "System", "Metric", "Off", "On", "On - off [95% CI]", "Verdict"],
                rows,
            )
        )
        add()
    add(BINARY_NOTE)
    add()
    add("## 6. Queries where categories can matter (us)")
    add()
    us = results.get("us", {})
    rows = []
    for subset, block in us.items():
        if subset == "all_queries":
            continue
        for system in ("xgb_base", "xgb_personalized"):
            c = block["label_sets"]["esci"]["on_minus_off"][f"{system}:ndcg@10"]
            rows.append([subset, block["queries"], system, _ci(c), verdict(c)])
    if rows:
        add(md_table(["Subset", "Queries", "System", "NDCG@10 on - off [95% CI]", "Verdict"], rows))
        add()
        add(
            "`with_categorised_candidate`: at least one candidate has a category path. "
            "`with_category_match_signal`: additionally, Phase 2 detected a query category, "
            "so `category_match` can be defined. Real ESCI labels."
        )
        add()


def _seed_replicates(ev: dict[str, Any], add: Add) -> None:
    rep = ev.get("seed_replicates")
    if not rep:
        return
    add("## 7. Robustness: training seeds")
    add()
    add(
        f"The primary comparison trains with seed {rep['primary_seed']}. Both configurations "
        f"were retrained with seeds {', '.join(map(str, rep['replicate_seeds']))}: same "
        "training data and parameters; only XGBoost's random state and the early-stopping "
        "query split change. Nothing is selected or tuned from these runs. Mean NDCG@10, "
        "real ESCI labels, all validation queries:"
    )
    add()
    rows = []
    for scope, systems in rep["summary"]["scopes"].items():
        for system, s in systems.items():
            n = len(s["on_minus_off"])
            rows.append(
                [
                    _scope_title(scope),
                    system,
                    " / ".join(f"{d:+.4f}" for d in s["on_minus_off"]),
                    f"{s['mean_on_minus_off']:+.4f}",
                    f"{s['min_on_minus_off']:+.4f} to {s['max_on_minus_off']:+.4f}",
                    f"{s['seeds_on_higher']} / {s['seeds_off_higher']} of {n}",
                ]
            )
    seeds = ", ".join(map(str, rep["summary"]["seeds"]))
    add(
        md_table(
            [
                "Scope",
                "System",
                f"On - off per seed ({seeds})",
                "Mean",
                "Range",
                "Seeds: on higher / off higher",
            ],
            rows,
        )
    )
    add()
    rows = [
        [
            s,
            *(
                f"{b[c]['base']} / {b[c]['personalized']}"
                for c in ("categories_off", "categories_on")
            ),
        ]
        for s, b in rep["best_iteration"].items()
    ]
    add(
        md_table(
            ["Seed", "Best iteration off (A / B)", "Best iteration on (A / B)"],
            rows,
        )
    )
    add()


def _ablation_findings(ev: dict[str, Any], add: Add) -> None:
    rep = ev.get("seed_replicates")
    add(f"## {8 if rep else 7}. Interpretation")
    add()
    results = ev["results"]
    detected, total = [], 0
    for scope in _scopes(results):
        block = results[scope]["all_queries"]["label_sets"]["esci"]["on_minus_off"]
        for key, c in block.items():
            if key.endswith(":ndcg@10"):
                total += 1
                if _excludes_zero(c):
                    detected.append(f"{_scope_title(scope)} {key.split(':')[0]} ({_ci(c)})")
    if detected:
        add(
            f"- Primary seed, NDCG@10 (real ESCI labels): the on - off interval excluded zero "
            f"in {len(detected)} of {total} comparisons: " + "; ".join(detected) + ". These "
            "intervals cover query sampling only, not the randomness of model training."
        )
    else:
        add(
            f"- Primary seed, NDCG@10 (real ESCI labels): no on - off interval excluded zero "
            f"({total} comparisons over locales, pooled scope and both models)."
        )
    controls = []
    for loc in ("es", "jp"):
        if loc in results and not ev["coverage"].get(loc, {}).get("validation", {}).get(
            "products_with_category"
        ):
            c = results[loc]["all_queries"]["label_sets"]["esci"]["on_minus_off"][
                "xgb_base:ndcg@10"
            ]
            controls.append(f"{loc} {_ci(c)}")
    if controls:
        iters = {
            c: t["models"]["base"]["training"]["best_iteration"]
            for c, t in ev["training"].items()
            if "base" in t.get("models", {})
        }
        stop = (
            f" (base model best iteration: off {iters['categories_off']}, on "
            f"{iters['categories_on']})"
            if {"categories_off", "categories_on"} <= set(iters)
            else ""
        )
        add(
            "- es and jp have **no** category data, so the features cannot act there. One "
            "XGBoost model scores all locales, so masking the us category values changes the "
            "shared trees for every locale: the category columns stay in the feature list but "
            "become constant or missing, a few split choices change, boosting compounds them, "
            f"and early stopping picks a different iteration{stop}. Their model A differences "
            "(" + "; ".join(controls) + ") show how large a difference this training "
            "sensitivity alone produces."
        )
    if rep:
        scopes = rep["summary"]["scopes"]
        no_data = [
            loc
            for loc in ("es", "jp")
            if loc in scopes
            and not ev["coverage"].get(loc, {}).get("validation", {}).get("products_with_category")
        ]
        if "us" in scopes and no_data:
            for system in scopes["us"]:
                others = ", ".join(
                    f"{loc} {scopes[loc][system]['mean_on_minus_off']:+.4f}" for loc in no_data
                )
                add(
                    f"- `{system}`, mean on - off NDCG@10 over all seeds: us "
                    f"{scopes['us'][system]['mean_on_minus_off']:+.4f}, where the category "
                    f"features can act, vs {others}, where they cannot. A category effect "
                    "would show up as a us difference beyond the es/jp one."
                )
        pooled = scopes.get("all", {})
        for system, s in pooled.items():
            if s.get("on_range"):
                primary = results["all"]["all_queries"]["label_sets"]["esci"]["means"][
                    "categories_on"
                ][system]["ndcg@10"]
                add(
                    f"- Training variance alone: pooled `{system}` with categories on scored "
                    f"NDCG@10 {s['on_range'][0]:.4f} to {s['on_range'][1]:.4f} across seeds; "
                    f"the Phase 5 model (seed {rep['primary_seed']}) scored {primary:.4f}, one "
                    "draw from that range."
                )
        for system, s in pooled.items():
            n = len(s["on_minus_off"])
            sign = (
                "changes sign across seeds"
                if s["seeds_on_higher"] and s["seeds_off_higher"]
                else "has the same sign in every seed"
            )
            add(
                f"- Pooled `{system}`: on - off NDCG@10 ranged from {s['min_on_minus_off']:+.4f} "
                f"to {s['max_on_minus_off']:+.4f} over {n} training seeds (mean "
                f"{s['mean_on_minus_off']:+.4f}; on higher in {s['seeds_on_higher']}, off "
                f"higher in {s['seeds_off_higher']}); the difference {sign}."
            )
    shares = [
        m["category_feature_importance"]["total_share"]
        for m in ev["training"].get("categories_on", {}).get("models", {}).values()
    ]
    if shares:
        add(
            f"- In the primary `categories_on` models the three category features carry "
            f"{min(shares):.4%} to {max(shares):.4%} of the total gain."
        )
    add(
        "- A difference that also appears where no category data exists, or whose sign "
        "depends on the training seed, is not evidence of value either way."
    )
    pooled = rep["summary"]["scopes"].get("all", {}) if rep else {}
    consistent = [
        system
        for system, s in pooled.items()
        if s["seeds_off_higher"] == 0 and (s.get("min_on_minus_off") or 0) > 0
    ]
    add()
    if consistent:
        add(
            "**Conclusion:** on - off NDCG@10 was positive for every training seed for "
            + ", ".join(f"`{s}`" for s in consistent)
            + ". Check the us vs es/jp comparison above before attributing it to the "
            "category features."
        )
    else:
        width = ""
        base = pooled.get("xgb_base", {})
        if base.get("on_range"):
            width = (
                f" (pooled model A NDCG@10 varied by "
                f"{base['on_range'][1] - base['on_range'][0]:.4f} across seeds)"
            )
        add(
            "**Conclusion:** a ranking benefit of the sparse category features is **not "
            "robustly established**. This does not show that they have zero value: an effect "
            f"smaller than the training-seed variation{width} cannot be resolved with this "
            "design. It concerns *this* coverage (about 2% of us products) and these three "
            "features, not richer category data."
        )
    add()
    add(f"## {9 if rep else 8}. Limitations")
    add()
    for line in (
        "Category metadata covers only us products with a title-consistent Amazon "
        "Reviews 2023 ID match; es and jp have none, by decision A3.",
        "Only the Phase 2 product-role query category (us) and the product's category path "
        "are used; no other metadata field is tested.",
        "One training sample (3,000 queries); parameters were fixed a priori and not "
        "re-tuned for either configuration. The seed replicates are few and measure "
        "training variance only; the bootstrap intervals measure query sampling only.",
        "ESCI labels are incomplete (unjudged = not relevant), so absolute values are lower "
        "bounds; model B's target and user features are SIMULATED.",
    ):
        add(f"- {line}")
    add()


def render_ablation_report(ev: dict[str, Any]) -> str:
    """Markdown report of a metadata ablation run (``metadata_ablation.json``)."""
    lines: list[str] = []

    def add(text: str = "") -> None:
        lines.append(text)

    _ablation_header(ev, add)
    _coverage(ev, add)
    _training(ev, add)
    _ablation_results(ev, add)
    _seed_replicates(ev, add)
    _ablation_findings(ev, add)
    _reproduce(add, "scripts/run_metadata_ablation.py", 10 if ev.get("seed_replicates") else 9)
    return "\n".join(lines).rstrip() + "\n"
