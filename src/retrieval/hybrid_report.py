"""Markdown report for Phase 4 (``reports/retrieval/semantic_report.md``).

All numbers come from ``hybrid_evaluation.json``. Statements in the "Findings" section
are generated from the measured paired differences; the "Hypotheses" section is
explicitly marked as not measured.
"""

from __future__ import annotations

from typing import Any

from src.data.reporting import md_table
from src.retrieval.hybrid_evaluation import REPORT_METRICS

LOCALE_ORDER = ("us", "es", "jp")
DASH = "\u2013"


def _v(value: Any) -> str:
    if value is None:
        return DASH
    return f"{value:.4f}" if isinstance(value, float) else str(value)


def _ordered(locales: dict[str, Any]) -> list[tuple[str, Any]]:
    known = [(loc, locales[loc]) for loc in LOCALE_ORDER if loc in locales]
    return known + [(loc, r) for loc, r in locales.items() if loc not in LOCALE_ORDER]


def _table(rows: list[tuple[str, dict[str, Any]]], metrics=REPORT_METRICS) -> str:
    return md_table(
        ["system", "queries", *metrics],
        [(name, m.get("queries", 0), *(_v(m.get(k)) for k in metrics)) for name, m in rows],
    )


def _lat(stats: dict[str, Any] | None) -> str:
    if not stats or stats.get("p50") is None:
        return DASH
    return f"{stats['p50']} / {stats['p95']}"


def _ci(c: dict[str, Any]) -> str:
    return f"{c['mean_diff']:+.4f} [{c['ci95_low']:+.4f}, {c['ci95_high']:+.4f}]"


def render_semantic_report(ev: dict[str, Any]) -> str:
    """Render the Phase 4 evaluation dictionary as Markdown."""
    cfg = ev["config"]
    emb, sem, hyb = cfg["embedding"], cfg["semantic"], cfg["hybrid"]
    locales = _ordered(ev.get("locales", {}))
    lines = [
        "# DISCovr — Phase 4 semantic & hybrid retrieval: evaluation report",
        "",
        f"Generated {ev['generated_at']} by `scripts/evaluate_hybrid_retrieval.py`. Split: "
        f"**`{ev['split']}`** (Phase 1 query-level validation split). The official test split "
        "is not read. All numbers are **development-set** results; no setting was selected "
        "on them.",
        "",
        "## 1. Method",
        "",
        f"* **Encoder**: `{emb['model_name']}` at revision `{sem['model_revision']}`, CPU, "
        f"mean pooling, L2-normalised (checked), max sequence length {sem['max_seq_length']} "
        f"tokens. Queries are encoded as `{emb['query_prefix']}<text>`, products as "
        f"`{emb['passage_prefix']}<document>`.",
        "* **Documents**: identical to the Phase 3 BM25 documents "
        f"(fields: {', '.join(cfg['corpus_fields'])}; placeholder brands dropped; one "
        "document per product and locale). No relevance labels or query text are used to "
        "build embeddings or indexes.",
        f"* **Indexes**: one FAISS inner-product index per locale (types: "
        f"{', '.join(f'{k} = `{v}`' for k, v in sem['index_types'].items())}); `flat` is "
        "exact, `sq_fp16` stores vectors as 16-bit floats (chosen for `us` to fit memory).",
        f"* **Hybrid**: Reciprocal Rank Fusion, `RRF(d) = Σ w_i / (k + rank_i(d))`, "
        f"k = {hyb['rrf_k']}, weights {hyb['source_weights']} (all equal, fixed a priori). "
        f"Each source list holds the top {hyb['candidate_depth']} candidates; ranks are "
        "fused, raw scores are kept only as provenance. Sources: BM25 and semantic, each for "
        "the original Phase 2 `retrieval_query` and, when present, the "
        "`corrected_query_variant` as a separate list.",
        "* **Systems**: `bm25` = the unchanged Phase 3 default (original + corrected, "
        "`max_normalized` merge); `semantic` = dense only (variants merged by best cosine); "
        "`hybrid` = RRF of all lists; `*_original` = original query only.",
        f"* **Metrics**: as in Phase 3 (relevant = E; NDCG with gains {ev['relevance_gains']}; "
        "IDCG from the query's judged labels) plus NDCG@5. Rankings are evaluated to depth "
        f"{hyb['output_depth']}. Unjudged products count as non-relevant, which penalises any "
        "system that surfaces products outside the ~20 judged per query, so absolute "
        "numbers are lower bounds.",
        "* **Statistics**: paired bootstrap over queries (1,000 resamples, seed 42) for "
        "the difference between systems; the interval is a 95% percentile interval.",
        "",
        "## 2. Semantic indexes",
        "",
    ]
    idx_rows = []
    for loc, r in _ordered(ev.get("semantic_indexes", {})):
        m = r.get("manifest", {})
        b = m.get("build", {})
        idx_rows.append(
            (
                loc,
                f"{m.get('stats', {}).get('documents', 0):,}",
                m.get("model", {}).get("dimension"),
                m.get("index", {}).get("type"),
                round(r.get("files", {}).get("index.faiss", 0) / 1e6, 1),
                round(r.get("files", {}).get("embeddings.npy", 0) / 1e6, 1),
                b.get("encode_seconds_summed_over_chunks"),
                b.get("encode_docs_per_second_per_worker"),
                f"{b.get('encode_workers')} x {b.get('torch_threads_per_worker')}",
                b.get("worker_peak_memory_mb"),
                b.get("finalise_process_peak_memory_mb"),
                r.get("status"),
            )
        )
    lines += [
        md_table(
            [
                "locale",
                "vectors",
                "dim",
                "index",
                "index MB",
                "embeddings MB",
                "encode s (sum over chunks)",
                "docs/s per worker",
                "workers x threads",
                "worker peak MiB",
                "finalise peak MiB",
                "status",
            ],
            idx_rows,
        ),
        "",
        "Encoding seconds are summed over chunks; with two workers running in parallel the "
        "wall-clock time is roughly half. Builds are resumable, so the wall-clock time of a "
        "single session is not a meaningful build time.",
        "",
        "## 3. Main results (full validation judgements)",
        "",
    ]
    for loc, r in locales:
        m = r["metrics"]
        lines += [
            f"### {loc} — {r['queries']:,} queries ({r['queries_with_corrected_variant']} with a "
            f"corrected variant); semantic index `{r.get('index_type')}`",
            "",
            _table(
                [
                    (name, m[name]["full"])
                    for name in (
                        "bm25",
                        "semantic",
                        "hybrid",
                        "bm25_original",
                        "semantic_original",
                        "hybrid_original",
                    )
                    if name in m
                ]
            ),
            "",
        ]
        pb = r.get("paired_bootstrap", {})
        if pb:
            lines += [
                md_table(
                    ["comparison", "mean difference [95% CI]", "queries"],
                    [(k.replace(":", " · "), _ci(v), v.get("queries")) for k, v in pb.items()],
                ),
                "",
            ]
    lines += ["## 4. Small-version subset (reported separately)", ""]
    for loc, r in locales:
        m = r["metrics"]
        lines += [
            f"**{loc}**",
            "",
            _table([(n, m[n]["small"]) for n in ("bm25", "semantic", "hybrid") if n in m]),
            "",
        ]
    lines += [
        "## 5. Original vs corrected query (queries that have a corrected variant)",
        "",
        "Same subset of queries for every row. Typo correction is US-only, and the subset is "
        "small, so differences here are not statistically reliable.",
        "",
    ]
    for loc, r in locales:
        sub = r.get("with_variant_subset", {})
        if not sub:
            lines += [f"* {loc}: no query has a corrected variant.", ""]
            continue
        lines += [f"**{loc}**", "", _table(list(sub.items())), ""]
    lines += [
        "## 6. Ablations (full validation judgements; not used to pick settings)",
        "",
        "### 6.1 RRF k",
        "",
    ]
    abl_metrics = ("ndcg@5", "ndcg@10", "recall@10", "recall@100", "mrr@10")
    for loc, r in locales:
        m = r["metrics"]
        rows = [(f"k = {name.rsplit('k', 1)[1]}", m[name]["full"]) for name in m if "rrf_k" in name]
        if rows:
            lines += [f"**{loc}**", "", _table(rows, abl_metrics), ""]
    lines += ["### 6.2 Semantic candidate depth (BM25 depth fixed)", ""]
    for loc, r in locales:
        m = r["metrics"]
        rows = [
            (f"depth {name.rsplit('depth', 1)[1]}", m[name]["full"])
            for name in m
            if "semantic_depth" in name
        ]
        if rows:
            lines += [f"**{loc}**", "", _table(rows, abl_metrics), ""]
    lines += ["### 6.3 Exact vs approximate FAISS index", ""]
    rows = []
    for loc, r in locales:
        m = r["metrics"]
        if "semantic_alt_index" not in m:
            continue
        bt = r.get("batch_timing", {})
        primary, alt = r.get("index_type"), bt.get("alt_index")
        for label, sem_key, hyb_key, ms in (
            (primary, "semantic", "hybrid", bt.get("faiss_ms_per_text_batched")),
            (alt, "semantic_alt_index", "hybrid_alt_index", bt.get("alt_ms_per_text_batched")),
        ):
            rows.append(
                (
                    loc,
                    label,
                    _v(m[sem_key]["full"].get("ndcg@10")),
                    _v(m[sem_key]["full"].get("recall@100")),
                    _v(m[hyb_key]["full"].get("ndcg@10")),
                    _v(m[hyb_key]["full"].get("recall@100")),
                    ms,
                )
            )
        rows.append((loc, "top-100 overlap", _v(r.get("alt_index_overlap_at_100")), "", "", "", ""))
    if rows:
        lines += [
            md_table(
                [
                    "locale",
                    "index",
                    "semantic NDCG@10",
                    "semantic R@100",
                    "hybrid NDCG@10",
                    "hybrid R@100",
                    "search ms/query (batched)",
                ],
                rows,
            ),
            "",
            "`exact` = brute-force float32 inner product over the stored embeddings; "
            "`top-100 overlap` = mean share of the primary index's top 100 (original query) "
            "also returned by the alternative.",
            "",
        ]
    lines += [
        "## 7. Coverage, overlap and latency",
        "",
        md_table(
            [
                "locale",
                "zero-result bm25",
                "zero-result semantic",
                "zero-result hybrid",
                "BM25/semantic top-100 overlap",
                "hybrid top-10 from: both / BM25 only / semantic only",
            ],
            [
                (
                    loc,
                    r["zero_result_queries"].get("bm25"),
                    r["zero_result_queries"].get("semantic"),
                    r["zero_result_queries"].get("hybrid"),
                    _v(r.get("bm25_semantic_overlap_at_100")),
                    " / ".join(
                        str(r["hybrid_top10_provenance"][k])
                        for k in ("both", "bm25_only", "semantic_only")
                    ),
                )
                for loc, r in locales
            ],
        ),
        "",
        "Overlap = |BM25 top 100 ∩ semantic top 100| / min(sizes). Semantic search returns "
        "results for every non-empty query, so its zero-result count only reflects empty "
        "queries.",
        "",
        "**Single-query latency, warm indexes (ms, p50 / p95)** on a fixed random sample of "
        "validation queries per locale (CPU, one process):",
        "",
    ]
    lat_rows = []
    for loc, r in locales:
        lat = r.get("latency_ms")
        if not lat:
            continue
        lat_rows.append(
            (
                loc,
                lat.get("queries"),
                _lat(lat.get("hybrid.query_processing")),
                _lat(lat.get("hybrid.bm25_retrieval")),
                _lat(lat.get("hybrid.query_encoding")),
                _lat(lat.get("hybrid.semantic_search")),
                _lat(lat.get("hybrid.fusion")),
                _lat(lat.get("hybrid.total")),
                _lat(lat.get("bm25_only.total")),
                _lat(lat.get("semantic_only.total")),
            )
        )
    if lat_rows:
        lines += [
            md_table(
                [
                    "locale",
                    "queries",
                    "Phase 2",
                    "BM25",
                    "query encoding",
                    "FAISS search",
                    "fusion",
                    "hybrid end-to-end",
                    "BM25-only end-to-end",
                    "semantic-only end-to-end",
                ],
                lat_rows,
            ),
            "",
        ]
    lines += [
        md_table(
            ["locale", "evaluation s", "process peak MiB (cumulative)", "batched timings"],
            [
                (
                    loc,
                    r.get("seconds"),
                    r.get("process_peak_memory_mb"),
                    ", ".join(f"{k}={v}" for k, v in r.get("batch_timing", {}).items()),
                )
                for loc, r in locales
            ],
        ),
        "",
        "## 8. Findings (measured)",
        "",
    ]
    for loc, r in locales:
        pb = r.get("paired_bootstrap", {})
        if not pb:
            continue
        for key in ("hybrid_minus_bm25:ndcg@10", "hybrid_minus_bm25:recall@100"):
            if key in pb:
                c = pb[key]
                verdict = (
                    "higher"
                    if c["ci95_low"] > 0
                    else "lower"
                    if c["ci95_high"] < 0
                    else "not distinguishable"
                )
                lines.append(
                    f"* **{loc}** — hybrid vs BM25, {key.split(':')[1]}: {_ci(c)}; the 95% "
                    f"interval says hybrid is **{verdict}** on these judgements."
                )
    lines += [
        "",
        "## 9. Hypotheses (not measured here)",
        "",
        "* Part of semantic retrieval's measured deficit or gain may come from unjudged "
        "products: dense retrieval surfaces products ESCI never judged for the query, and "
        "these count as non-relevant. A judged-only re-ranking evaluation or fresh "
        "judgements would be needed to separate the two effects.",
        "* A longer sequence length (128+ tokens) or the larger E5 models may improve "
        "semantic quality; not evaluated because of CPU encoding cost.",
        "",
        "## 10. Known limitations",
        "",
        "* The encoder is used off the shelf (no fine-tuning on ESCI); documents are cut "
        f"to {sem['max_seq_length']} tokens (titles and brands come first, so bullet points "
        "are truncated most).",
        "* `us` uses fp16 scalar quantisation, not exact search (see 6.3 for the measured effect).",
        "* Price filters are unsupported (no price in the catalogue); category is a soft "
        "hint and is not used; the brand filter is off by default.",
        "* Validation results are development-set results; the test split is untouched.",
        "",
    ]
    return "\n".join(lines)
