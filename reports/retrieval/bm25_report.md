# DISCovr — Phase 3 BM25 retrieval: evaluation report

Generated 2026-12-02T15:26:29+00:00 by `scripts/evaluate_bm25.py`. Split: **`validation`** (query-level validation split from Phase 1). The official test split is not read. Validation results are **development-set** results.

## 1. Methodology

* **Index**: one BM25 index per product locale built from the processed ESCI catalogue — product text only (fields: product_title, product_brand, product_color, product_bullet_point; scope: `all`). No relevance labels, no query text and no Amazon-metadata enrichment are used.
* **BM25**: k1 = 1.2, b = 0.75, IDF = `lucene` (defaults chosen a priori; not tuned on validation).
* **Tokenisation**: Phase 2 normalisation + script-aware tokens; compound/alphanumeric code expansion; Japanese `runs+bigrams`.
* **Queries**: each validation query is processed by Phase 2 `process_query`; BM25 searches `retrieval_query` and, if present, the `corrected_query_variant`.
* **Systems**: *original* = primary query only; *corrected_only* = corrected variant only (queries that have one); *merged* = both, combined with the `max_normalized` policy (per-variant max-normalised BM25, merged by max; not RRF).
* **Metrics** (`src/retrieval/evaluation.py`): relevant = label **E**. Recall@K = |E in top-K| / |E judged|; Precision@K = |E in top-K| / K; MRR@10 = 1/rank of first E in top 10; HitRate@10 = any E in top 10; NDCG@10 with gains {'E': 1.0, 'S': 0.1, 'C': 0.01, 'I': 0.0} and IDCG from the query's judged labels. Recall@100 measures the candidate pool for later re-ranking. Queries without any E are excluded from the E-based metrics; their counts are shown as `n_*` in the JSON.
* **Unjudged products count as non-relevant.** ESCI judges about 20 products per query, but BM25 ranks the whole locale catalogue, so relevant-but-unjudged products are counted as misses: absolute numbers are lower bounds, best used to compare systems on the same judgements.
* **Small version**: validation queries with small-version judgements, scored with those judgements only; reported separately and never pooled with the full set.

## 2. Indexes

| locale | documents | vocabulary | postings | avg doc len | size (MB) | build (s) | build peak (MiB) | status |
|---|---|---|---|---|---|---|---|---|
| us | 1,215,854 | 1,506,133 | 98,341,148 | 122.051 | 715.4 | 594.4 | 1,371 | ok |
| es | 260,011 | 504,892 | 19,003,064 | 116.031 | 147.1 | 112.5 | 884 | ok |
| jp | 339,059 | 1,222,646 | 43,755,567 | 186.753 | 329.5 | 251.8 | 1,371 | ok |

## 3. Results by locale (full validation set)

### us — 7,489 queries; 171 with a corrected variant

| system | queries | recall@5 | recall@10 | recall@20 | precision@5 | precision@10 | mrr@10 | hit_rate@10 | ndcg@10 | recall@100 |
|---|---|---|---|---|---|---|---|---|---|---|
| original | 7,489 | 0.1767 | 0.2598 | 0.3536 | 0.3064 | 0.2546 | 0.4763 | 0.6941 | 0.3266 | 0.5495 |
| merged | 7,489 | 0.1774 | 0.2611 | 0.3553 | 0.3078 | 0.2559 | 0.4784 | 0.6986 | 0.3281 | 0.5524 |

### es — 1,133 queries; 0 with a corrected variant

| system | queries | recall@5 | recall@10 | recall@20 | precision@5 | precision@10 | mrr@10 | hit_rate@10 | ndcg@10 | recall@100 |
|---|---|---|---|---|---|---|---|---|---|---|
| original | 1,133 | 0.1663 | 0.2609 | 0.3572 | 0.3343 | 0.2878 | 0.5094 | 0.7343 | 0.3537 | 0.5551 |
| merged | 1,133 | 0.1663 | 0.2609 | 0.3572 | 0.3343 | 0.2878 | 0.5094 | 0.7343 | 0.3537 | 0.5551 |

### jp — 1,345 queries; 0 with a corrected variant

| system | queries | recall@5 | recall@10 | recall@20 | precision@5 | precision@10 | mrr@10 | hit_rate@10 | ndcg@10 | recall@100 |
|---|---|---|---|---|---|---|---|---|---|---|
| original | 1,345 | 0.2029 | 0.3085 | 0.4169 | 0.3844 | 0.3351 | 0.5579 | 0.7710 | 0.4141 | 0.6078 |
| merged | 1,345 | 0.2029 | 0.3085 | 0.4169 | 0.3844 | 0.3351 | 0.5579 | 0.7710 | 0.4141 | 0.6078 |

## 4. Original vs corrected query (queries that have a corrected variant)

All three systems on the *same* subset of queries; differences are measured, not assumed. With few such queries the differences are not statistically reliable.

**us**

| system | queries | recall@5 | recall@10 | recall@20 | precision@5 | precision@10 | mrr@10 | hit_rate@10 | ndcg@10 | recall@100 |
|---|---|---|---|---|---|---|---|---|---|---|
| original | 171 | 0.0678 | 0.0987 | 0.1486 | 0.1053 | 0.0877 | 0.1812 | 0.3275 | 0.1151 | 0.2655 |
| corrected_only | 171 | 0.1147 | 0.1948 | 0.2842 | 0.2175 | 0.1942 | 0.3623 | 0.6257 | 0.2370 | 0.4821 |
| merged | 171 | 0.0972 | 0.1551 | 0.2237 | 0.1637 | 0.1462 | 0.2740 | 0.5263 | 0.1786 | 0.3935 |

* es: no query has a corrected variant (typo correction is US-only).

* jp: no query has a corrected variant (typo correction is US-only).

## 5. Small-version subset (reported separately)

**us**

| system | queries | recall@5 | recall@10 | recall@20 | precision@5 | precision@10 | mrr@10 | hit_rate@10 | ndcg@10 | recall@100 |
|---|---|---|---|---|---|---|---|---|---|---|
| original | 2,089 | 0.1712 | 0.2375 | 0.3146 | 0.2142 | 0.1627 | 0.3989 | 0.5960 | 0.2569 | 0.4783 |
| merged | 2,089 | 0.1715 | 0.2388 | 0.3163 | 0.2147 | 0.1638 | 0.4005 | 0.5993 | 0.2581 | 0.4816 |

**es**

| system | queries | recall@5 | recall@10 | recall@20 | precision@5 | precision@10 | mrr@10 | hit_rate@10 | ndcg@10 | recall@100 |
|---|---|---|---|---|---|---|---|---|---|---|
| original | 563 | 0.1732 | 0.2673 | 0.3565 | 0.2977 | 0.2540 | 0.5011 | 0.7194 | 0.3381 | 0.5507 |
| merged | 563 | 0.1732 | 0.2673 | 0.3565 | 0.2977 | 0.2540 | 0.5011 | 0.7194 | 0.3381 | 0.5507 |

**jp**

| system | queries | recall@5 | recall@10 | recall@20 | precision@5 | precision@10 | mrr@10 | hit_rate@10 | ndcg@10 | recall@100 |
|---|---|---|---|---|---|---|---|---|---|---|
| original | 728 | 0.1868 | 0.2792 | 0.3745 | 0.3354 | 0.2861 | 0.5109 | 0.7363 | 0.3715 | 0.5716 |
| merged | 728 | 0.1868 | 0.2792 | 0.3745 | 0.3354 | 0.2861 | 0.5109 | 0.7363 | 0.3715 | 0.5716 |

## 6. Coverage, zero results and latency

| locale | queries | zero-result (original) | zero-result (merged) | judged pairs | judged products in index | Phase 2 ms (mean / p95) | BM25 ms (mean / p50 / p95 / max) |
|---|---|---|---|---|---|---|---|
| us | 7,489 | 37 | 23 | 139,213 | 139,213 | 0.989 / 1.925 | 31.621 / 19.842 / 99.936 / 587.892 |
| es | 1,133 | 14 | 14 | 26,489 | 26,489 | 0.222 / 0.328 | 3.468 / 1.957 / 10.154 / 22.443 |
| jp | 1,345 | 3 | 3 | 33,213 | 33,213 | 0.474 / 0.734 | 12.908 / 10.256 / 31.536 / 246.489 |

BM25 latency covers tokenisation, scoring all variants over the full locale index, top-K selection and merging (warm index, single process).

## 7. Ablations (validation, full set, merged system)

| ablation | locale | NDCG@10 default | NDCG@10 ablation | R@10 default | R@10 ablation | R@100 default | R@100 ablation | ablation index MB |
|---|---|---|---|---|---|---|---|---|
| jp_runs_only | jp | 0.4141 | 0.3707 | 0.3085 | 0.2727 | 0.6078 | 0.5170 | 194.4 |
| with_description_es | es | 0.3537 | 0.3523 | 0.2609 | 0.2595 | 0.5551 | 0.5632 | 204.3 |
| with_description_jp | jp | 0.4141 | 0.4150 | 0.3085 | 0.3073 | 0.6078 | 0.6139 | 434.5 |
| brand_filter_us | us | 0.3281 | 0.3017 | 0.2611 | 0.2366 | 0.5524 | 0.4968 | 715.4 |
| brand_filter_es | es | 0.3537 | 0.3379 | 0.2609 | 0.2470 | 0.5551 | 0.5103 | 147.1 |
| brand_filter_jp | jp | 0.4141 | 0.3952 | 0.3085 | 0.2914 | 0.6078 | 0.5661 | 329.5 |

Ablations were run once on the validation split to inform defaults; they are development-set comparisons. `with_description` was not run for US (build cost and memory on a 1.2M-product index).

## 8. Example rankings (validation)

**us** — `#10 window envelopes without plastic` (retrieval query `#10 window envelopes without plastic`)

| # | product | label | title |
|---|---|---|---|
| 1 | B08Y8TWR38 | unjudged | 500#10 Double Window Security Business Mailing Envelopes - Perfect Size for Multiple Busin |
| 2 | B08Y8VX63W | unjudged | 500#10 Single Left Window SELF Seal Security Envelopes, Designed for QuickBooks Invoices & |
| 3 | B08CK95JS3 | E | ValBox 500 Count #10 Double Window Envelopes 4-1/8x9-1/2" Self Seal Security Envelopes for |
| 4 | B071VC47NS | E | Acko #10 500Pack Double Window Envelopes Quickly Self-Seal Envelopes 4 1/8 x 9 1/2,Securit |
| 5 | B08V352RY5 | E | 500 #10 Double Window SELF Seal Security Envelopes - for Invoices, Statements & Documents, |

**us** — `#15 charm` (retrieval query `#15 charm`)

| # | product | label | title |
|---|---|---|---|
| 1 | B00UIFIBEE | unjudged | Graphics and More Self-EEZ(TM) Custom Personalized Charm |
| 2 | B010W5KQHY | E | Sexy Sparkles Number, Birthday Birthstone, Anniversary Clip on Pendant Charm for Bracelet  |
| 3 | B00FKW8C9Y | unjudged | Wella Color Charm Demi Activating Lotion for Hair 15.4 oz |
| 4 | B07SKLQ1G1 | unjudged | 3-D Tenor Saxophone Charm In Polished 925 Sterling Silver 26 mm x 15 mm |
| 5 | B07J5WNQYB | unjudged | Tioneer Black Stainless Steel Reiki Dai Ko Myo Master Symbol Small Oval Charm Keychain Key |

**es** — `, máquina de depilación sin dolor` (retrieval query `, máquina de depilación sin dolor`)

| # | product | label | title |
|---|---|---|---|
| 1 | B07VBHNTKC | unjudged | zroven Máquina de depilación láser con equipo de belleza portátil Equipo de depilación lás |
| 2 | B094W2CDWC | E | PaNt IPL Depiladora de Luz Pulsada 1000000 Flashes Dispositivo Depilación Laser Profesiona |
| 3 | B07CWC94NJ | E | Depilación, calentador de cera, calentador de depilación, calentador de cera depilatoria,  |
| 4 | B08C7TX7WB | E | Máquina de Depilación Láser IPL, Depiladora de Rejuvenecimiento de La Piel Con Detección d |
| 5 | B07TX88TGS | unjudged | Recortadora De Cabello Para Dama, Depilación Eléctrica, Hipoalergénica Sin Dolor, Luz LED  |

**es** — `- iris & lilly sujetador sin tirantes` (retrieval query `- iris & lilly sujetador sin tirantes`)

| # | product | label | title |
|---|---|---|---|
| 1 | B08C323KH5 | E | Iris & Lilly BLIFM003 Sujetador sin Tirantes, Negro, 100B |
| 2 | B07WNJ45JJ | E | Marca Amazon - Iris & Lilly Sujetador de Microfibra sin Tirantes Mujer, Beige, 95G, Label: |
| 3 | B082XSPBY8 | E | Iris & Lilly Sujetador sin Tirantes Mujer, Azul (Pale Denim/Negro), 100B, Label: 38B |
| 4 | B07J57QNMV | E | Marca Amazon - IRIS & LILLY Sujetador sin Tirantes Mujer, Negro (Black Beauty), 95C, Label |
| 5 | B0833N9NWZ | E | Marca Amazon - Iris & Lilly Sujetador de Microfibra sin Tirantes Mujer, Negro (Black), 90B |

**jp** — `&ハニー シャンプー` (retrieval query `&ハニー シャンプー`)

| # | product | label | title |
|---|---|---|---|
| 1 | B079TLLKPS | E | 花蜜精 みつばちハニー 3点セット シャンプー コンディショナー ボディソープ 500ml |
| 2 | B07RZ3TPGY | E | ミルボン クロナ モイスチュアライジングスパシャンプー ハニー 200ml |
| 3 | B07T8DJ217 | S | ハニーチェ クリーミーハニー シャンプー本体 470ml |
| 4 | B089SQJ7FH | E | ハニーチェ クリーミーハニー シャンプー&トリートリートメント つめかえ ペアセット(各2個) |
| 5 | B01MXSJ5RQ | E | 生はちみつ専門店 MY HONEY REMEDY マイハニーレメディー ハニーケアシャンプー&トリートメントセット お歳暮 |

**jp** — `1.5斤食パン型空焼きなし` (retrieval query `1.5斤食パン型空焼きなし`)

| # | product | label | title |
|---|---|---|---|
| 1 | B0868J6WNW | unjudged | ２斤食パン袋 IPP規格袋 KO-06 100枚入 |
| 2 | B07Y166HRG | E | 日本製 アルタイト食パン型（蓋付・勾配のないタイプ） (1.5斤［勾配なし］) |
| 3 | B07394BPRH | unjudged | EBM 銅 段付鍋 30cm 錫引きなし |
| 4 | B001T1FFIG | unjudged | 遠藤商事 銅 山菜鍋(内側錫引きなし) 27cm ASV01027 |
| 5 | B001T1DHSQ | unjudged | 遠藤商事 銅 山菜鍋(内側錫引きなし) 33cm ASV01033 |

## 9. Known limitations

* Lexical matching only: no synonyms, no stemming/lemmatisation ("headphone" vs "headphones" are different terms), no semantic matching — Phase 4.
* Japanese uses script runs + character bigrams, not morphological segmentation.
* Price filters are unsupported: the ESCI catalogue has no price field.
* Category is a soft Phase 2 hint and is not used (the catalogue has no category).
* The brand filter is off by default; see the ablation for its measured effect.
* Metrics treat unjudged products as non-relevant (lower bounds).
