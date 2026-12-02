"""Markdown report for the BM25 evaluation (``reports/retrieval/bm25_report.md``)."""

from __future__ import annotations

from typing import Any

from src.data.reporting import md_table

MODES = ("original", "corrected_only", "merged")
METRICS = (
    "recall@5",
    "recall@10",
    "recall@20",
    "precision@5",
    "precision@10",
    "mrr@10",
    "hit_rate@10",
    "ndcg@10",
    "recall@100",
)


def _v(value: Any) -> str:
    return "\u2013" if value is None else f"{value:.4f}" if isinstance(value, float) else str(value)


def _latency(stats: dict[str, Any]) -> str:
    return " / ".join(str(stats[k]) for k in ("mean", "p50", "p95", "max"))


def _metric_table(rows: list[tuple[str, dict[str, Any]]]) -> str:
    return md_table(
        ["system", "queries", *METRICS],
        [(name, m.get("queries", 0), *(_v(m.get(k)) for k in METRICS)) for name, m in rows],
    )


def render_report(ev: dict[str, Any]) -> str:
    """Render the evaluation dictionary as Markdown."""
    cfg = ev["config"]
    lines = [
        "# DISCovr — Phase 3 BM25 retrieval: evaluation report",
        "",
        f"Generated {ev['generated_at']} by `scripts/evaluate_bm25.py`. Split: "
        f"**`{ev['split']}`** (query-level validation split from Phase 1). The official test "
        "split is not read. Validation results are **development-set** results.",
        "",
        "## 1. Methodology",
        "",
        "* **Index**: one BM25 index per product locale built from the processed ESCI "
        "catalogue — product text only "
        f"(fields: {', '.join(cfg['corpus']['fields'])}; "
        f"scope: `{cfg['corpus']['product_scope']}`). "
        "No relevance labels, no query text and no Amazon-metadata enrichment are used.",
        f"* **BM25**: k1 = {cfg['bm25']['k1']}, b = {cfg['bm25']['b']}, IDF = "
        f"`{cfg['bm25']['idf']}` (defaults chosen a priori; not tuned on validation).",
        f"* **Tokenisation**: Phase 2 normalisation + script-aware tokens; compound/alphanumeric "
        f"code expansion; Japanese `{cfg['tokenization']['japanese_mode']}`.",
        "* **Queries**: each validation query is processed by Phase 2 `process_query`; BM25 "
        "searches `retrieval_query` and, if present, the `corrected_query_variant`.",
        "* **Systems**: *original* = primary query only; *corrected_only* = corrected variant "
        "only (queries that have one); *merged* = both, combined with the "
        f"`{cfg['search']['merge_policy']}` policy (per-variant max-normalised BM25, merged by "
        "max; not RRF).",
        "* **Metrics** (`src/retrieval/evaluation.py`): relevant = label **E**. Recall@K = "
        "|E in top-K| / |E judged|; Precision@K = |E in top-K| / K; MRR@10 = 1/rank of first E "
        "in top 10; HitRate@10 = any E in top 10; NDCG@10 with gains "
        f"{ev['relevance_gains']} and IDCG from the query's judged labels. Recall@100 measures "
        "the candidate pool for later re-ranking. Queries without any E are excluded from the "
        "E-based metrics; their counts are shown as `n_*` in the JSON.",
        "* **Unjudged products count as non-relevant.** ESCI judges about 20 products per "
        "query, but BM25 ranks the whole locale catalogue, so relevant-but-unjudged products "
        "are counted as misses: absolute numbers are lower bounds, best used to compare "
        "systems on the same judgements.",
        "* **Small version**: validation queries with small-version judgements, scored with "
        "those judgements only; reported separately and never pooled with the full set.",
        "",
        "## 2. Indexes",
        "",
        md_table(
            [
                "locale",
                "documents",
                "vocabulary",
                "postings",
                "avg doc len",
                "size (MB)",
                "build (s)",
                "build peak (MiB)",
                "status",
            ],
            [
                (
                    loc,
                    r["manifest"]["stats"]["documents"],
                    r["manifest"]["stats"]["vocabulary_size"],
                    r["manifest"]["stats"]["postings"],
                    r["manifest"]["stats"]["avg_doc_len"],
                    round(r["index_bytes"] / 1e6, 1),
                    r["manifest"]["build"]["seconds"],
                    r["manifest"]["build"]["process_peak_memory_mb"],
                    r["status"],
                )
                for loc, r in ev["indexes"].items()
            ],
        ),
        "",
        "## 3. Results by locale (full validation set)",
        "",
    ]
    for loc, r in ev["locales"].items():
        m = r["metrics"]
        lines += [
            f"### {loc} — {r['queries']:,} queries; {r['queries_with_corrected_variant']} with a "
            "corrected variant",
            "",
            _metric_table([("original", m["original"]["full"]), ("merged", m["merged"]["full"])]),
            "",
        ]
    lines += [
        "## 4. Original vs corrected query (queries that have a corrected variant)",
        "",
        "All three systems on the *same* subset of queries; differences are measured, not "
        "assumed. With few such queries the differences are not statistically reliable.",
        "",
    ]
    for loc, r in ev["locales"].items():
        sub = r["with_variant_subset"]
        if not sub["original"].get("queries"):
            lines += [
                f"* {loc}: no query has a corrected variant (typo correction is US-only).",
                "",
            ]
            continue
        lines += [f"**{loc}**", "", _metric_table([(m, sub[m]) for m in MODES]), ""]
    lines += ["## 5. Small-version subset (reported separately)", ""]
    for loc, r in ev["locales"].items():
        m = r["metrics"]
        lines += [
            f"**{loc}**",
            "",
            _metric_table([("original", m["original"]["small"]), ("merged", m["merged"]["small"])]),
            "",
        ]
    lines += [
        "## 6. Coverage, zero results and latency",
        "",
        md_table(
            [
                "locale",
                "queries",
                "zero-result (original)",
                "zero-result (merged)",
                "judged pairs",
                "judged products in index",
                "Phase 2 ms (mean / p95)",
                "BM25 ms (mean / p50 / p95 / max)",
            ],
            [
                (
                    loc,
                    r["queries"],
                    r["zero_result_queries"]["original"],
                    r["zero_result_queries"]["merged"],
                    r["judged_pairs"],
                    r["judged_products_in_index"],
                    f"{r['latency_ms']['query_processing_ms']['mean']} / "
                    f"{r['latency_ms']['query_processing_ms']['p95']}",
                    _latency(r["latency_ms"]["retrieval_ms"]),
                )
                for loc, r in ev["locales"].items()
            ],
        ),
        "",
        "BM25 latency covers tokenisation, scoring all variants over the full locale index, "
        "top-K selection and merging (warm index, single process).",
        "",
    ]
    if "ablations" in ev:
        lines += ["## 7. Ablations (validation, full set, merged system)", ""]
        rows = []
        for name, a in ev["ablations"].items():
            loc = a["locale"]
            base = ev["locales"][loc]["metrics"]["merged"]["full"]
            alt = a["metrics"]["merged"]["full"]
            rows.append(
                (
                    name,
                    loc,
                    _v(base.get("ndcg@10")),
                    _v(alt.get("ndcg@10")),
                    _v(base.get("recall@10")),
                    _v(alt.get("recall@10")),
                    _v(base.get("recall@100")),
                    _v(alt.get("recall@100")),
                    round(a["index"].get("index_bytes", 0) / 1e6, 1)
                    if "index_bytes" in a["index"]
                    else "\u2013",
                )
            )
        lines += [
            md_table(
                [
                    "ablation",
                    "locale",
                    "NDCG@10 default",
                    "NDCG@10 ablation",
                    "R@10 default",
                    "R@10 ablation",
                    "R@100 default",
                    "R@100 ablation",
                    "ablation index MB",
                ],
                rows,
            ),
            "",
            "Ablations were run once on the validation split to inform defaults; they are "
            "development-set comparisons. `with_description` was not run for US (build cost "
            "and memory on a 1.2M-product index).",
            "",
        ]
    lines += ["## 8. Example rankings (validation)", ""]
    for loc, r in ev["locales"].items():
        for ex in r["examples"][:2]:
            lines += [
                f"**{loc}** — `{ex['query']}` (retrieval query `{ex['retrieval_query']}`"
                + (
                    f", corrected `{ex['corrected_query_variant']}`"
                    if ex["corrected_query_variant"]
                    else ""
                )
                + ")",
                "",
                md_table(
                    ["#", "product", "label", "title"],
                    [
                        (i, t["product_id"], t["label"], (t["title"] or "")[:90])
                        for i, t in enumerate(ex["top5"], 1)
                    ],
                ),
                "",
            ]
    lines += [
        "## 9. Known limitations",
        "",
        '* Lexical matching only: no synonyms, no stemming/lemmatisation ("headphone" vs '
        '"headphones" are different terms), no semantic matching — Phase 4.',
        "* Japanese uses script runs + character bigrams, not morphological segmentation.",
        "* Price filters are unsupported: the ESCI catalogue has no price field.",
        "* Category is a soft Phase 2 hint and is not used (the catalogue has no category).",
        "* The brand filter is off by default; see the ablation for its measured effect.",
        "* Metrics treat unjudged products as non-relevant (lower bounds).",
        "",
    ]
    return "\n".join(lines)
