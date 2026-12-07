"""Markdown report for Phase 5 (``reports/ranking/personalization_report.md``).

Every number comes from ``ranking_evaluation.json``. The report keeps three kinds of
information apart: real dataset facts (ESCI queries and judgements), SIMULATED data
(users, interactions, the preference target) and model predictions.
"""

from __future__ import annotations

from typing import Any

from src.data.reporting import md_table
from src.ranking.evaluation import METRICS, SYSTEMS
from src.ranking.model import METADATA_CATEGORIES_KEY, trained_with_metadata_categories
from src.utils.config import USER_SEGMENTS

LABEL_TITLES = {
    "esci": "Real ESCI relevance labels",
    "simulated_preference": "SIMULATED preference target (synthetic users)",
}
BINARY_NOTE = (
    "MRR@10, Recall@10 and Hit rate@10 are identical in the real-ESCI and "
    "simulated-preference tables by construction: both use Exact (E) as the binary "
    "relevance criterion. Only NDCG@10 reflects the different graded relevance targets "
    "(real ESCI gains vs. the simulated preference gains)."
)


def metadata_categories(ev: dict[str, Any]) -> tuple[bool, bool]:
    """``(enabled, recorded)``: were metadata category features on for this run?

    ``recorded`` is False for evaluation files written before the setting was stored;
    the value then comes from the models' metadata (legacy models used the categories).
    """
    if METADATA_CATEGORIES_KEY in ev:
        return bool(ev[METADATA_CATEGORIES_KEY]), True
    return all(trained_with_metadata_categories(m) for m in ev["models"].values()), False


def _f(value: Any, digits: int = 4) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    if isinstance(value, int):
        return f"{value:,}"
    return str(value)


def _ci(c: dict[str, Any]) -> str:
    if not c or "mean_diff" not in c:
        return "-"
    return f"{c['mean_diff']:+.4f} [{c['ci95_low']:+.4f}, {c['ci95_high']:+.4f}]"


def _verdict(c: dict[str, Any]) -> str:
    if not c or "ci95_low" not in c:
        return "n/a"
    if c["ci95_low"] > 0:
        return "higher"
    if c["ci95_high"] < 0:
        return "lower"
    return "no detectable difference"


def _header(ev: dict[str, Any], add) -> None:
    add("# DISCovr — Phase 5 personalisation & learning-to-rank: evaluation report\n")
    add(
        f"Generated {ev['generated_at']} by `scripts/evaluate_personalized_ranking.py`. "
        f"Split: **`{ev['split']}`** (Phase 1 query-level validation split, all queries). "
        "The official test split is not read. All numbers are development-set results; no "
        "setting was selected on them.\n"
    )
    add(f"> **{ev['notice']}**\n")
    add("## 1. What is real, what is simulated, what is predicted\n")
    categories_on, _ = metadata_categories(ev)
    categories = (
        "; Amazon metadata categories (us, title-consistent matches only)" if categories_on else ""
    )
    add(
        "| kind | content |\n|---|---|\n"
        "| **Real data** | ESCI queries, products and relevance labels (E/S/C/I); Phase 4 "
        f"hybrid candidates (retrieval output){categories} |\n"
        "| **Simulated** | users, their latent brand preferences, interactions (view → "
        "purchase), the query → user pairing (sessions) and the *simulated preference "
        "target* |\n"
        "| **Model predictions** | XGBRanker scores and the rankings they produce |\n"
    )
    mult = ev["personalization"]["preference_gain_multiplier"]
    add(
        f"Simulated preference target: ESCI gain x {mult} when the product's brand is one "
        "of the session user's *latent* brands (irrelevant and unjudged products stay at 0). "
        "Real-label results measure ranking quality against ESCI; simulated-target results "
        "only show whether a ranker recovers a preference signal that the simulation itself "
        "planted. **Neither is evidence about real users.**\n"
    )


def _data_and_models(ev: dict[str, Any], add) -> None:
    add("## 2. Simulated interaction data\n")
    inter = ev.get("interactions") or {}
    rows = []
    for loc, s in sorted(inter.get("locales", {}).items()):
        seg, types = s["users_by_segment"], s["interactions_by_type"]
        rows.append(
            (
                loc,
                s["users"],
                seg["cold"],
                seg["sparse"],
                seg["established"],
                s["interactions"],
                s["distinct_products"],
                s["distinct_brands"],
                " / ".join(f"{types[t]:,}" for t in types),
            )
        )
    add(
        md_table(
            [
                "locale",
                "users",
                "cold",
                "sparse",
                "established",
                "interactions",
                "products",
                "brands",
                "view / click / wishlist / cart / purchase",
            ],
            rows,
        )
    )
    add(
        f"\nTotal: {_f(inter.get('users'))} simulated users, "
        f"{_f(inter.get('interactions'))} simulated interactions. Product pool = branded "
        "products among the hybrid candidates of the sampled *training* queries (no labels, "
        "no validation or test queries).\n"
    )
    add("## 3. Models\n")
    rows = []
    for name, m in ev["models"].items():
        t = m["training"]
        rows.append(
            (
                name,
                m["target"],
                len(m["feature_names"]),
                t["queries"],
                t["rows"],
                t["early_stopping_queries"],
                t["best_iteration"],
                _f(t["early_stopping_best_score"]),
                t["fit_seconds"],
            )
        )
    add(
        md_table(
            [
                "model",
                "target",
                "features",
                "train queries",
                "train rows",
                "early-stop queries",
                "best iteration",
                "early-stop NDCG@10 (train side)",
                "fit s",
            ],
            rows,
        )
    )
    params = ev["models"]["base"]["params"]
    add(
        "\nXGBRanker parameters (both models, fixed a priori): "
        + ", ".join(f"`{k}={v}`" for k, v in params.items())
        + f". Candidates per query: Phase 4 hybrid top {ev.get('candidate_depth', 100)}.\n"
    )
    categories_on, recorded = metadata_categories(ev)
    source = (
        "recorded in the evaluation output"
        if recorded
        else "not recorded in this evaluation file; the models were trained by code that "
        "always loaded the us categories"
    )
    add(
        "Amazon-metadata category features (Phase 1 decision A3; optional, project "
        "default `experiments.metadata_enrichment.enabled: false`): "
        f"**{'ON' if categories_on else 'OFF'}** for this run ({source}). The Phase 5 "
        "experiment opts in explicitly with `ranking.use_metadata_categories: true`; "
        "these results describe that configuration only.\n"
    )
    add("Top features by total gain:\n")
    for name, m in ev["models"].items():
        top = list(m["feature_importance_gain"].items())[:8]
        add(f"* **{name}**: " + ", ".join(f"`{k}` {v:.3f}" for k, v in top))
    add("")


def _results(ev: dict[str, Any], add) -> None:
    min_hist = ev["personalization"]["min_history_interactions"]
    add("## 4. Results by locale (identical candidate sets)\n")
    add(
        "`hybrid_rrf` = Phase 4 order; `xgb_base` = model A (no user features, ESCI target); "
        "`xgb_personalized` = model B (user features, simulated preference target) for "
        f"users with at least {min_hist} interactions, model A otherwise (deployed policy).\n"
    )
    add(f"{BINARY_NOTE}\n")
    for loc, res in ev["locales"].items():
        add(
            f"### {loc} — {res['evaluated_queries']:,} queries, {res['candidates']:,} "
            f"candidates ({res['candidates_per_query_mean']} per query)\n"
        )
        segs = res["sessions_by_segment"]
        add(
            "Sessions by simulated user history: "
            + ", ".join(f"{s} {segs[s]:,}" for s in USER_SEGMENTS)
            + f"; model B used for {res['personalised_policy_queries']:,} sessions.\n"
        )
        for ls, block in res["label_sets"].items():
            add(f"**{LABEL_TITLES[ls]}**\n")
            if ls == "simulated_preference":
                add(
                    "_MRR / Recall / Hit rate below repeat the real-label values (binary "
                    "relevance = E in both); only NDCG@10 uses the simulated gains._\n"
                )
            add(
                md_table(
                    ["system", *METRICS],
                    [(s, *(_f(block["overall"][s][m]) for m in METRICS)) for s in SYSTEMS],
                )
            )
            add("")
            add(
                md_table(
                    ["comparison (paired bootstrap, 95% CI)", "mean difference", "queries"],
                    [(k, _ci(c), _f(c.get("queries"))) for k, c in block["comparisons"].items()],
                )
            )
            add("")
    add("## 5. By simulated user-history segment (NDCG@10)\n")
    for ls in ("esci", "simulated_preference"):
        add(f"**{LABEL_TITLES[ls]}**\n")
        rows = []
        for loc, res in ev["locales"].items():
            seg = res["label_sets"][ls]["by_segment"]
            for s in USER_SEGMENTS:
                rows.append(
                    (
                        loc,
                        s,
                        _f(seg["hybrid_rrf"][s]["queries"]),
                        *(_f(seg[sys][s]["ndcg@10"]) for sys in SYSTEMS),
                    )
                )
        add(md_table(["locale", "segment", "queries", *SYSTEMS], rows))
        add("")
    add(
        "Cold-start users (no history) always get model A under the deployed policy, so "
        "`xgb_personalized` equals `xgb_base` in those rows; sparse users below the "
        "threshold fall back the same way.\n"
    )


def _cold_start_and_latency(ev: dict[str, Any], add) -> None:
    add("## 6. New products (no simulated interactions)\n")
    rows = []
    for loc, res in ev["locales"].items():
        npc = res["new_products"]
        for s in SYSTEMS:
            rows.append(
                (
                    loc,
                    s,
                    _f(npc["candidate_share_new"]),
                    _f(npc[s]["mean_rank_E_new"], 2),
                    _f(npc[s]["n_E_new"]),
                    _f(npc[s]["mean_rank_E_known"], 2),
                    _f(npc[s]["n_E_known"]),
                )
            )
    add(
        md_table(
            [
                "locale",
                "system",
                "candidate share new",
                "mean rank of E (new)",
                "n",
                "mean rank of E (known)",
                "n",
            ],
            rows,
        )
    )
    add(
        "\nLower is better. If model B penalised new products, E-labelled new products "
        "would move down relative to `xgb_base`.\n"
    )
    add("## 7. Re-ranking latency (CPU, one query at a time, ~100 cached candidates)\n")
    rows = []
    for loc, res in ev["locales"].items():
        rl = res["reranking_latency"]
        rows.append(
            (
                loc,
                _f(rl.get("base", {}).get("queries")),
                _f(rl.get("base", {}).get("p50_ms"), 2),
                _f(rl.get("base", {}).get("p95_ms"), 2),
                _f(rl.get("personalized", {}).get("p50_ms"), 2),
                _f(rl.get("personalized", {}).get("p95_ms"), 2),
            )
        )
    add(md_table(["locale", "queries", "model A p50 ms", "p95", "model B p50 ms", "p95"], rows))
    add(
        "\nFeatures + XGBoost scoring only; Phase 4 retrieval latency is in "
        "`reports/retrieval/semantic_report.md`.\n"
    )


def _findings(ev: dict[str, Any], add) -> None:
    add("## 8. Findings (measured)\n")
    keys = (
        "xgb_base_minus_hybrid_rrf:ndcg@10",
        "xgb_personalized_minus_hybrid_rrf:ndcg@10",
        "xgb_personalized_minus_xgb_base:ndcg@10",
    )
    for loc, res in ev["locales"].items():
        for ls in ("esci", "simulated_preference"):
            comps = res["label_sets"][ls]["comparisons"]
            for key in keys:
                c = comps.get(key, {})
                add(
                    f"* **{loc}**, {LABEL_TITLES[ls].lower()} — {key.replace(':', ', ')}: "
                    f"{_ci(c)} → {_verdict(c)}."
                )
    add("")
    add("## 9. Limitations\n")
    add(
        "* Users, interactions and the preference target are simulated; real-user "
        "personalisation performance is unknown. The simulation plants a brand preference, "
        "so recovering it is a pipeline check, not a discovery.\n"
        "* ESCI labels are query-level, not user-level: on real labels model B can only "
        "match or trade off against model A.\n"
        "* Unjudged candidates count as non-relevant (lower bounds); the training targets "
        "treat them the same way.\n"
        "* Categories exist only for title-consistent us Amazon-metadata matches (~2.3% of "
        "the us catalogue); category features are missing elsewhere.\n"
        "* **Deferred:** the with/without-metadata ablation required by Phase 1 decision "
        "A3 is deferred to the offline-evaluation phase (not dropped). These results are "
        "for the metadata-enabled configuration only; the effect of the category "
        "features is not measured.\n"
        "* No price feature (the catalogue has no price). One model for all locales "
        "(locale indicators as features); training uses a stratified sample of train "
        "queries.\n"
        "* Validation results are development-set results; the test split is untouched.\n"
    )


def render_personalization_report(ev: dict[str, Any]) -> str:
    """Render the Phase 5 evaluation as Markdown."""
    lines: list[str] = []
    add = lines.append
    _header(ev, add)
    _data_and_models(ev, add)
    _results(ev, add)
    _cold_start_and_latency(ev, add)
    _findings(ev, add)
    return "\n".join(lines)
