# DISCovr — Phase 4 semantic & hybrid retrieval: evaluation report

Generated 2026-12-04T07:03:00+00:00 by `scripts/evaluate_hybrid_retrieval.py`. Split: **`validation`** (Phase 1 query-level validation split). The official test split is not read. All numbers are **development-set** results; no setting was selected on them.

## 1. Method

* **Encoder**: `intfloat/multilingual-e5-small` at revision `614241f622f53c4eeff9890bdc4f31cfecc418b3`, CPU, mean pooling, L2-normalised (checked), max sequence length 64 tokens. Queries are encoded as `query: <text>`, products as `passage: <document>`.
* **Documents**: identical to the Phase 3 BM25 documents (fields: product_title, product_brand, product_color, product_bullet_point; placeholder brands dropped; one document per product and locale). No relevance labels or query text are used to build embeddings or indexes.
* **Indexes**: one FAISS inner-product index per locale (types: us = `sq_fp16`, es = `flat`, jp = `flat`); `flat` is exact, `sq_fp16` stores vectors as 16-bit floats (chosen for `us` to fit memory).
* **Hybrid**: Reciprocal Rank Fusion, `RRF(d) = Σ w_i / (k + rank_i(d))`, k = 60.0, weights {'bm25_original': 1.0, 'bm25_corrected': 1.0, 'semantic_original': 1.0, 'semantic_corrected': 1.0} (all equal, fixed a priori). Each source list holds the top 100 candidates; ranks are fused, raw scores are kept only as provenance. Sources: BM25 and semantic, each for the original Phase 2 `retrieval_query` and, when present, the `corrected_query_variant` as a separate list.
* **Systems**: `bm25` = the unchanged Phase 3 default (original + corrected, `max_normalized` merge); `semantic` = dense only (variants merged by best cosine); `hybrid` = RRF of all lists; `*_original` = original query only.
* **Metrics**: as in Phase 3 (relevant = E; NDCG with gains {'E': 1.0, 'S': 0.1, 'C': 0.01, 'I': 0.0}; IDCG from the query's judged labels) plus NDCG@5. Rankings are evaluated to depth 100. Unjudged products count as non-relevant, which penalises any system that surfaces products outside the ~20 judged per query, so absolute numbers are lower bounds.
* **Statistics**: paired bootstrap over queries (1,000 resamples, seed 42) for the difference between systems; the interval is a 95% percentile interval.

## 2. Semantic indexes

| locale | vectors | dim | index | index MB | embeddings MB | encode s (sum over chunks) | docs/s per worker | workers x threads | worker peak MiB | finalise peak MiB | status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| us | 1,215,854 | 384 | sq_fp16 | 933.8 | 1,867.6 | 71,660.8 | 17 | 2 x 4 | 1,403 | 3,779 | ok |
| es | 260,011 | 384 | flat | 399.4 | 399.4 | 6,893.5 | 37.7 | 2 x 4 | 1,389 | 1,258 | ok |
| jp | 339,059 | 384 | flat | 520.8 | 520.8 | 20,225 | 16.8 | 2 x 4 | 1,384 | 1,649 | ok |

Encoding seconds are summed over chunks; with two workers running in parallel the wall-clock time is roughly half. Builds are resumable, so the wall-clock time of a single session is not a meaningful build time.

## 3. Main results (full validation judgements)

### us — 7,489 queries (171 with a corrected variant); semantic index `sq_fp16`

| system | queries | ndcg@5 | ndcg@10 | recall@5 | recall@10 | recall@20 | recall@100 | precision@5 | precision@10 | mrr@10 | hit_rate@10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bm25 | 7,489 | 0.3470 | 0.3281 | 0.1774 | 0.2611 | 0.3553 | 0.5524 | 0.3078 | 0.2559 | 0.4784 | 0.6986 |
| semantic | 7,489 | 0.3750 | 0.3542 | 0.1874 | 0.2780 | 0.3795 | 0.5987 | 0.3343 | 0.2784 | 0.5244 | 0.7547 |
| hybrid | 7,489 | 0.3988 | 0.3801 | 0.2018 | 0.3016 | 0.4131 | 0.6312 | 0.3552 | 0.2992 | 0.5456 | 0.7777 |
| bm25_original | 7,489 | 0.3457 | 0.3266 | 0.1767 | 0.2598 | 0.3536 | 0.5495 | 0.3064 | 0.2546 | 0.4763 | 0.6941 |
| semantic_original | 7,489 | 0.3736 | 0.3529 | 0.1868 | 0.2770 | 0.3785 | 0.5968 | 0.3328 | 0.2772 | 0.5230 | 0.7527 |
| hybrid_original | 7,489 | 0.3974 | 0.3787 | 0.2013 | 0.3005 | 0.4115 | 0.6287 | 0.3538 | 0.2979 | 0.5439 | 0.7745 |

| comparison | mean difference [95% CI] | queries |
|---|---|---|
| hybrid_minus_bm25 · ndcg@10 | +0.0520 [+0.0487, +0.0553] | 7,489 |
| semantic_minus_bm25 · ndcg@10 | +0.0261 [+0.0210, +0.0311] | 7,489 |
| hybrid_minus_semantic · ndcg@10 | +0.0259 [+0.0223, +0.0294] | 7,489 |
| hybrid_minus_bm25 · recall@100 | +0.0788 [+0.0749, +0.0828] | 7,489 |
| semantic_minus_bm25 · recall@100 | +0.0463 [+0.0403, +0.0521] | 7,489 |
| hybrid_minus_semantic · recall@100 | +0.0325 [+0.0289, +0.0362] | 7,489 |

### es — 1,133 queries (0 with a corrected variant); semantic index `flat`

| system | queries | ndcg@5 | ndcg@10 | recall@5 | recall@10 | recall@20 | recall@100 | precision@5 | precision@10 | mrr@10 | hit_rate@10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bm25 | 1,133 | 0.3713 | 0.3537 | 0.1663 | 0.2609 | 0.3572 | 0.5551 | 0.3343 | 0.2878 | 0.5094 | 0.7343 |
| semantic | 1,133 | 0.4171 | 0.3877 | 0.1871 | 0.2809 | 0.3879 | 0.6016 | 0.3771 | 0.3135 | 0.5677 | 0.8005 |
| hybrid | 1,133 | 0.4425 | 0.4163 | 0.1982 | 0.3062 | 0.4253 | 0.6496 | 0.4034 | 0.3407 | 0.5889 | 0.8332 |
| bm25_original | 1,133 | 0.3713 | 0.3537 | 0.1663 | 0.2609 | 0.3572 | 0.5551 | 0.3343 | 0.2878 | 0.5094 | 0.7343 |
| semantic_original | 1,133 | 0.4171 | 0.3877 | 0.1871 | 0.2809 | 0.3879 | 0.6016 | 0.3771 | 0.3135 | 0.5677 | 0.8005 |
| hybrid_original | 1,133 | 0.4425 | 0.4163 | 0.1982 | 0.3062 | 0.4253 | 0.6496 | 0.4034 | 0.3407 | 0.5889 | 0.8332 |

| comparison | mean difference [95% CI] | queries |
|---|---|---|
| hybrid_minus_bm25 · ndcg@10 | +0.0626 [+0.0523, +0.0724] | 1,133 |
| semantic_minus_bm25 · ndcg@10 | +0.0340 [+0.0187, +0.0493] | 1,133 |
| hybrid_minus_semantic · ndcg@10 | +0.0286 [+0.0172, +0.0390] | 1,133 |
| hybrid_minus_bm25 · recall@100 | +0.0946 [+0.0839, +0.1071] | 1,133 |
| semantic_minus_bm25 · recall@100 | +0.0465 [+0.0297, +0.0645] | 1,133 |
| hybrid_minus_semantic · recall@100 | +0.0481 [+0.0380, +0.0581] | 1,133 |

### jp — 1,345 queries (0 with a corrected variant); semantic index `flat`

| system | queries | ndcg@5 | ndcg@10 | recall@5 | recall@10 | recall@20 | recall@100 | precision@5 | precision@10 | mrr@10 | hit_rate@10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bm25 | 1,345 | 0.4318 | 0.4141 | 0.2029 | 0.3085 | 0.4169 | 0.6078 | 0.3844 | 0.3351 | 0.5579 | 0.7710 |
| semantic | 1,345 | 0.4395 | 0.4123 | 0.2022 | 0.3022 | 0.4144 | 0.6095 | 0.3927 | 0.3331 | 0.5747 | 0.7866 |
| hybrid | 1,345 | 0.4901 | 0.4643 | 0.2283 | 0.3401 | 0.4625 | 0.6597 | 0.4360 | 0.3750 | 0.6278 | 0.8305 |
| bm25_original | 1,345 | 0.4318 | 0.4141 | 0.2029 | 0.3085 | 0.4169 | 0.6078 | 0.3844 | 0.3351 | 0.5579 | 0.7710 |
| semantic_original | 1,345 | 0.4395 | 0.4123 | 0.2022 | 0.3022 | 0.4144 | 0.6095 | 0.3927 | 0.3331 | 0.5747 | 0.7866 |
| hybrid_original | 1,345 | 0.4901 | 0.4643 | 0.2283 | 0.3401 | 0.4625 | 0.6597 | 0.4360 | 0.3750 | 0.6278 | 0.8305 |

| comparison | mean difference [95% CI] | queries |
|---|---|---|
| hybrid_minus_bm25 · ndcg@10 | +0.0502 [+0.0403, +0.0584] | 1,345 |
| semantic_minus_bm25 · ndcg@10 | -0.0018 [-0.0165, +0.0110] | 1,345 |
| hybrid_minus_semantic · ndcg@10 | +0.0520 [+0.0426, +0.0613] | 1,345 |
| hybrid_minus_bm25 · recall@100 | +0.0519 [+0.0434, +0.0601] | 1,345 |
| semantic_minus_bm25 · recall@100 | +0.0017 [-0.0114, +0.0153] | 1,345 |
| hybrid_minus_semantic · recall@100 | +0.0502 [+0.0415, +0.0588] | 1,345 |

## 4. Small-version subset (reported separately)

**us**

| system | queries | ndcg@5 | ndcg@10 | recall@5 | recall@10 | recall@20 | recall@100 | precision@5 | precision@10 | mrr@10 | hit_rate@10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bm25 | 2,089 | 0.2645 | 0.2581 | 0.1715 | 0.2388 | 0.3163 | 0.4816 | 0.2147 | 0.1638 | 0.4005 | 0.5993 |
| semantic | 2,089 | 0.2918 | 0.2821 | 0.1841 | 0.2563 | 0.3352 | 0.5192 | 0.2382 | 0.1801 | 0.4482 | 0.6616 |
| hybrid | 2,089 | 0.3076 | 0.3031 | 0.1987 | 0.2823 | 0.3724 | 0.5589 | 0.2520 | 0.1948 | 0.4620 | 0.6860 |

**es**

| system | queries | ndcg@5 | ndcg@10 | recall@5 | recall@10 | recall@20 | recall@100 | precision@5 | precision@10 | mrr@10 | hit_rate@10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bm25 | 563 | 0.3454 | 0.3381 | 0.1732 | 0.2673 | 0.3565 | 0.5507 | 0.2977 | 0.2540 | 0.5011 | 0.7194 |
| semantic | 563 | 0.3855 | 0.3587 | 0.1944 | 0.2774 | 0.3701 | 0.5617 | 0.3353 | 0.2654 | 0.5436 | 0.7691 |
| hybrid | 563 | 0.4152 | 0.3925 | 0.2046 | 0.3054 | 0.4141 | 0.6234 | 0.3641 | 0.2943 | 0.5733 | 0.8046 |

**jp**

| system | queries | ndcg@5 | ndcg@10 | recall@5 | recall@10 | recall@20 | recall@100 | precision@5 | precision@10 | mrr@10 | hit_rate@10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bm25 | 728 | 0.3836 | 0.3715 | 0.1868 | 0.2792 | 0.3745 | 0.5716 | 0.3354 | 0.2861 | 0.5109 | 0.7363 |
| semantic | 728 | 0.3948 | 0.3714 | 0.1870 | 0.2743 | 0.3698 | 0.5582 | 0.3492 | 0.2872 | 0.5375 | 0.7582 |
| hybrid | 728 | 0.4444 | 0.4210 | 0.2156 | 0.3119 | 0.4190 | 0.6186 | 0.3882 | 0.3229 | 0.5894 | 0.8091 |

## 5. Original vs corrected query (queries that have a corrected variant)

Same subset of queries for every row. Typo correction is US-only, and the subset is small, so differences here are not statistically reliable.

**us**

| system | queries | ndcg@5 | ndcg@10 | recall@5 | recall@10 | recall@20 | recall@100 | precision@5 | precision@10 | mrr@10 | hit_rate@10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bm25_original | 171 | 0.1216 | 0.1151 | 0.0678 | 0.0987 | 0.1486 | 0.2655 | 0.1053 | 0.0877 | 0.1812 | 0.3275 |
| bm25_corrected_only | 171 | 0.2402 | 0.2370 | 0.1147 | 0.1948 | 0.2842 | 0.4821 | 0.2175 | 0.1942 | 0.3623 | 0.6257 |
| bm25 | 171 | 0.1789 | 0.1786 | 0.0972 | 0.1551 | 0.2237 | 0.3935 | 0.1637 | 0.1462 | 0.2740 | 0.5263 |
| semantic_original | 171 | 0.2395 | 0.2301 | 0.1259 | 0.1891 | 0.2767 | 0.4712 | 0.2117 | 0.1778 | 0.3670 | 0.6140 |
| semantic_corrected_only | 171 | 0.3007 | 0.2791 | 0.1543 | 0.2204 | 0.3121 | 0.5374 | 0.2819 | 0.2234 | 0.4143 | 0.6725 |
| semantic | 171 | 0.3009 | 0.2868 | 0.1526 | 0.2334 | 0.3208 | 0.5525 | 0.2772 | 0.2287 | 0.4291 | 0.7018 |
| hybrid_original | 171 | 0.2129 | 0.2049 | 0.1088 | 0.1703 | 0.2518 | 0.4647 | 0.1895 | 0.1608 | 0.3360 | 0.5614 |
| hybrid_corrected_only | 171 | 0.2741 | 0.2700 | 0.1271 | 0.2147 | 0.3402 | 0.5699 | 0.2421 | 0.2170 | 0.4283 | 0.6784 |
| hybrid | 171 | 0.2746 | 0.2675 | 0.1320 | 0.2192 | 0.3224 | 0.5772 | 0.2515 | 0.2181 | 0.4143 | 0.7018 |

* es: no query has a corrected variant.

* jp: no query has a corrected variant.

## 6. Ablations (full validation judgements; not used to pick settings)

### 6.1 RRF k

**us**

| system | queries | ndcg@5 | ndcg@10 | recall@10 | recall@100 | mrr@10 |
|---|---|---|---|---|---|---|
| k = 10 | 7,489 | 0.4013 | 0.3823 | 0.3051 | 0.6313 | 0.5484 |
| k = 30 | 7,489 | 0.4017 | 0.3830 | 0.3046 | 0.6313 | 0.5481 |
| k = 60 | 7,489 | 0.3988 | 0.3801 | 0.3016 | 0.6312 | 0.5456 |
| k = 100 | 7,489 | 0.3977 | 0.3783 | 0.2993 | 0.6313 | 0.5444 |

**es**

| system | queries | ndcg@5 | ndcg@10 | recall@10 | recall@100 | mrr@10 |
|---|---|---|---|---|---|---|
| k = 10 | 1,133 | 0.4446 | 0.4195 | 0.3093 | 0.6496 | 0.5992 |
| k = 30 | 1,133 | 0.4453 | 0.4200 | 0.3098 | 0.6496 | 0.5925 |
| k = 60 | 1,133 | 0.4425 | 0.4163 | 0.3062 | 0.6496 | 0.5889 |
| k = 100 | 1,133 | 0.4419 | 0.4150 | 0.3042 | 0.6496 | 0.5872 |

**jp**

| system | queries | ndcg@5 | ndcg@10 | recall@10 | recall@100 | mrr@10 |
|---|---|---|---|---|---|---|
| k = 10 | 1,345 | 0.4850 | 0.4596 | 0.3383 | 0.6597 | 0.6270 |
| k = 30 | 1,345 | 0.4897 | 0.4639 | 0.3416 | 0.6597 | 0.6263 |
| k = 60 | 1,345 | 0.4901 | 0.4643 | 0.3401 | 0.6597 | 0.6278 |
| k = 100 | 1,345 | 0.4892 | 0.4632 | 0.3390 | 0.6597 | 0.6270 |

### 6.2 Semantic candidate depth (BM25 depth fixed)

**us**

| system | queries | ndcg@5 | ndcg@10 | recall@10 | recall@100 | mrr@10 |
|---|---|---|---|---|---|---|
| depth 20 | 7,489 | 0.3982 | 0.3791 | 0.3018 | 0.5999 | 0.5472 |
| depth 50 | 7,489 | 0.3984 | 0.3795 | 0.3012 | 0.6243 | 0.5465 |
| depth 100 | 7,489 | 0.3988 | 0.3801 | 0.3016 | 0.6312 | 0.5456 |
| depth 200 | 7,489 | 0.3989 | 0.3805 | 0.3020 | 0.6327 | 0.5457 |

**es**

| system | queries | ndcg@5 | ndcg@10 | recall@10 | recall@100 | mrr@10 |
|---|---|---|---|---|---|---|
| depth 20 | 1,133 | 0.4440 | 0.4173 | 0.3070 | 0.6162 | 0.5902 |
| depth 50 | 1,133 | 0.4442 | 0.4175 | 0.3070 | 0.6448 | 0.5888 |
| depth 100 | 1,133 | 0.4425 | 0.4163 | 0.3062 | 0.6496 | 0.5889 |
| depth 200 | 1,133 | 0.4429 | 0.4157 | 0.3057 | 0.6521 | 0.5871 |

**jp**

| system | queries | ndcg@5 | ndcg@10 | recall@10 | recall@100 | mrr@10 |
|---|---|---|---|---|---|---|
| depth 20 | 1,345 | 0.4863 | 0.4598 | 0.3381 | 0.6385 | 0.6269 |
| depth 50 | 1,345 | 0.4884 | 0.4627 | 0.3393 | 0.6545 | 0.6254 |
| depth 100 | 1,345 | 0.4901 | 0.4643 | 0.3401 | 0.6597 | 0.6278 |
| depth 200 | 1,345 | 0.4923 | 0.4664 | 0.3418 | 0.6628 | 0.6286 |

### 6.3 Exact vs approximate FAISS index

| locale | index | semantic NDCG@10 | semantic R@100 | hybrid NDCG@10 | hybrid R@100 | search ms/query (batched) |
|---|---|---|---|---|---|---|
| us | sq_fp16 | 0.3542 | 0.5987 | 0.3801 | 0.6312 | 96.485 |
| us | exact | 0.3541 | 0.5987 | 0.3801 | 0.6311 | 12.208 |
| us | top-100 overlap | 0.9990 |  |  |  |  |
| es | flat | 0.3877 | 0.6016 | 0.4163 | 0.6496 | 8.358 |
| es | sq_fp16 | 0.3877 | 0.6017 | 0.4165 | 0.6493 | 21.47 |
| es | top-100 overlap | 0.9988 |  |  |  |  |
| jp | flat | 0.4123 | 0.6095 | 0.4643 | 0.6597 | 9.489 |
| jp | sq_fp16 | 0.4125 | 0.6098 | 0.4645 | 0.6598 | 27.71 |
| jp | top-100 overlap | 0.9990 |  |  |  |  |

`exact` = brute-force float32 inner product over the stored embeddings; `top-100 overlap` = mean share of the primary index's top 100 (original query) also returned by the alternative.

## 7. Coverage, overlap and latency

| locale | zero-result bm25 | zero-result semantic | zero-result hybrid | BM25/semantic top-100 overlap | hybrid top-10 from: both / BM25 only / semantic only |
|---|---|---|---|---|---|
| us | 23 | 0 | 0 | 0.2933 | 66796 / 3597 / 4497 |
| es | 14 | 0 | 0 | 0.2825 | 9913 / 540 / 877 |
| jp | 3 | 0 | 0 | 0.2798 | 11650 / 793 / 1007 |

Overlap = |BM25 top 100 ∩ semantic top 100| / min(sizes). Semantic search returns results for every non-empty query, so its zero-result count only reflects empty queries.

**Single-query latency, warm indexes (ms, p50 / p95)** on a fixed random sample of validation queries per locale (CPU, one process):

| locale | queries | Phase 2 | BM25 | query encoding | FAISS search | fusion | hybrid end-to-end | BM25-only end-to-end | semantic-only end-to-end |
|---|---|---|---|---|---|---|---|---|---|
| us | 200 | 0.318 / 0.472 | 22.947 / 64.788 | 19.405 / 22.581 | 588.276 / 607.407 | 0.55 / 0.804 | 670.962 / 708.03 | 45.058 / 73.597 | 611.253 / 639.248 |
| es | 200 | 0.341 / 0.451 | 4.37 / 19.643 | 23.081 / 26.404 | 20.007 / 22.849 | 0.786 / 0.88 | 58.083 / 75.667 | 12.305 / 28.614 | 50.877 / 58.732 |
| jp | 200 | 0.319 / 0.456 | 8.614 / 22.058 | 25.246 / 35.405 | 29.825 / 40.522 | 0.79 / 0.956 | 77.165 / 106.4 | 19.97 / 38.325 | 68.309 / 92.324 |

| locale | evaluation s | process peak MiB (cumulative) | batched timings |
|---|---|---|---|
| us | 1,354.9 | 5,441 | phase2_ms_per_query=0.522, bm25_ms_per_query=21.301, query_encoding_ms_per_text_batched=2.267, faiss_ms_per_text_batched=96.485, scoring_all_systems_s=29.9, collection_s=1053.5, alt_index=exact, alt_ms_per_text_batched=12.208, alt_index_build_s=0.0 |
| es | 74 | 5,441 | phase2_ms_per_query=0.213, bm25_ms_per_query=4.125, query_encoding_ms_per_text_batched=2.233, faiss_ms_per_text_batched=8.358, scoring_all_systems_s=4.7, collection_s=43.6, alt_index=sq_fp16, alt_ms_per_text_batched=21.47, alt_index_build_s=0.5 |
| jp | 106.4 | 5,441 | phase2_ms_per_query=0.253, bm25_ms_per_query=6.517, query_encoding_ms_per_text_batched=2.633, faiss_ms_per_text_batched=9.489, scoring_all_systems_s=5.6, collection_s=65.7, alt_index=sq_fp16, alt_ms_per_text_batched=27.71, alt_index_build_s=0.7 |

## 8. Findings (measured)

* **us** — hybrid vs BM25, ndcg@10: +0.0520 [+0.0487, +0.0553]; the 95% interval says hybrid is **higher** on these judgements.
* **us** — hybrid vs BM25, recall@100: +0.0788 [+0.0749, +0.0828]; the 95% interval says hybrid is **higher** on these judgements.
* **es** — hybrid vs BM25, ndcg@10: +0.0626 [+0.0523, +0.0724]; the 95% interval says hybrid is **higher** on these judgements.
* **es** — hybrid vs BM25, recall@100: +0.0946 [+0.0839, +0.1071]; the 95% interval says hybrid is **higher** on these judgements.
* **jp** — hybrid vs BM25, ndcg@10: +0.0502 [+0.0403, +0.0584]; the 95% interval says hybrid is **higher** on these judgements.
* **jp** — hybrid vs BM25, recall@100: +0.0519 [+0.0434, +0.0601]; the 95% interval says hybrid is **higher** on these judgements.

## 9. Hypotheses (not measured here)

* Part of semantic retrieval's measured deficit or gain may come from unjudged products: dense retrieval surfaces products ESCI never judged for the query, and these count as non-relevant. A judged-only re-ranking evaluation or fresh judgements would be needed to separate the two effects.
* A longer sequence length (128+ tokens) or the larger E5 models may improve semantic quality; not evaluated because of CPU encoding cost.

## 10. Known limitations

* The encoder is used off the shelf (no fine-tuning on ESCI); documents are cut to 64 tokens (titles and brands come first, so bullet points are truncated most).
* `us` uses fp16 scalar quantisation, not exact search (see 6.3 for the measured effect).
* Price filters are unsupported (no price in the catalogue); category is a soft hint and is not used; the brand filter is off by default.
* Validation results are development-set results; the test split is untouched.
