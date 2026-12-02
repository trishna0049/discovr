# DISCovr — Phase 1 preprocessing decisions

Every decision below was made after inspecting the actual raw files. Figures come
from [`data_profile.md`](data_profile.md) (raw data) and
`preprocessing_summary.json` (pipeline run of 2026-12-02). Raw files under
`data/raw/` are read-only; all writes go through a guard that refuses paths
inside that directory, and outputs are written atomically.

Re-run: `python scripts/profile_raw_data.py` then `python scripts/preprocess_data.py`.

## 1. ESCI examples

| # | Decision | Reason / evidence |
|---|---|---|
| E1 | Drop `__index_level_0__`. | Verified equal to the row position on all 2,621,288 rows: a pandas index artefact. |
| E2 | Keep `query` verbatim; add `query_normalized` (HTML-unescaped, NFKC, case-folded, whitespace-collapsed). | 2,109 rows (57 queries) have stray whitespace or entities such as `bowers &amp; wilkins`; the original text is never overwritten. |
| E3 | Rows missing a key field or exact duplicates are dropped and counted; conflicting duplicate `(query_id, product_id, locale)` labels stop the pipeline. | Current data: 0 nulls, 0 duplicate rows, 0 duplicate pairs → **0 rows dropped**. Conflicting labels would be ambiguous ground truth and need a human decision. |
| E4 | `relevance_gain`: E = 1.0, S = 0.1, C = 0.01, I = 0.0 (configurable). | Gains used for nDCG in the ESCI paper / KDD Cup 2022 Task 1. The raw `esci_label` is kept. |
| E5 | `split` → `official_split`; version flags → booleans. | `large_version` is 1 on every row (no information). |
| E6 | **Small version is a row-level flag**: filter with `small_version == True`; the large version is never discarded. | 1,118,011 rows / 48,300 queries. 8 queries mix 0/1 rows, so filtering by query would differ from the official rule. Its label mix is much harder (E 43.8 % vs 65.2 % overall). |
| E7 | Attach `query_source` from the sources CSV. | 130,652 rows, unique `query_id`, 100 % coverage both ways. |

## 2. Train / validation / test split

| # | Decision | Reason / evidence |
|---|---|---|
| S1 | Official test is preserved exactly. | 638,016 official-test rows → 638,016 `test` rows; verified by the validator. No preprocessing step is fitted on data (all rules are deterministic), so test data cannot influence preprocessing. |
| S2 | The split unit is the **query group** `(locale, query_normalized)`, not the raw `query_id`. | 13 pairs of query_ids share a normalised text (full-/half-width variants such as `ｆｉｔｂｉｔ`/`fitbit`, `ﾊﾞﾀｰｹｰｽ`/`バターケース`, HTML entities, invisible whitespace). Before this rule, 4 such groups crossed splits. |
| S3 | Validation = 10 % of official-train query groups, stratified by `(locale, in_small_version)`, seed 42. | Keeps locale and small-version proportions; deterministic. |
| S4 | **4 queries / 51 official-train rows are marked `excluded`** (kept in the file, never used for training or validation). | `79706` "piano": 31 official-test rows + 3 official-train rows. `54781` "iphone８ ケース", `118419` "オリーブオイル", `130606` "ｐｃエンジンミニ": normalised text identical to an official-test query. |
| S5 | Integrity checks are hard failures. | queries in >1 split, groups in >1 split, test rows moved, excluded test rows: **all 0**. |

Resulting split (rows / queries): train 1,784,306 / 89,713 · validation 198,915 / 9,967 ·
test 638,016 / 30,969 · excluded 51 / 4 (query 79706 is counted in both test and excluded).

## 3. ESCI products

| # | Decision | Reason / evidence |
|---|---|---|
| P1 | Composite key `(product_id, product_locale)`. | 11,567 ASINs are listed in several marketplaces with different-language text; the pair is unique (0 duplicates). |
| P2 | Stream in 50k-row batches; rewrite with 100k-row row groups. | The raw file is one 2 GB row group. Peak memory for the whole step: 1,329 MiB. |
| P3 | Strip HTML tags, unescape entities, drop zero-width/BOM characters, NFC-normalise, tidy whitespace; keep line structure in description and bullet points. | Tags in 535,595 descriptions and 11,185 bullet lists; entities in ~16k rows. Changed by cleaning: 560,244 descriptions, 92,819 bullet lists, 27,668 titles, 1,039 colours. |
| P4 | Leave U+FFFD characters untouched. | Upstream encoding loss in 880 product text fields (85 titles, 482 descriptions, 308 bullet lists, 5 brands) and 1 query; it cannot be recovered and guessing would invent text. |
| P5 | Missing text stays null; nothing is imputed. | Description null 48.4 %, colour 38.1 %, bullets 16.8 %, brand 7.9 % (17.2 % in `jp`). One title (`&#032;`, an encoded space) becomes null after cleaning. |
| P6 | Brand placeholders are flagged (`brand_is_placeholder`), removed from `brand_normalized` and `searchable_text`, but the original value is kept. | 10,497 rows such as `ノーブランド品` (5,415), `Generic`, `Unknown`, `Desconocido`; matched after NFKC so `N/Ａ` and `ﾉｰﾌﾞﾗﾝﾄﾞ` are caught. List lives in `configs/config.yaml`. |
| P7 | `searchable_text` = title · brand · colour · bullets · description, joined with `" | "`, capped at 4,000 characters on a word boundary. | 6,510 products (0.36 %) are truncated. Original fields are kept for later field-weighted retrieval. |
| P8 | Keep 41 products that no example references (`referenced_in_examples = False`). | Not silently dropped; harmless for retrieval. |
| P9 | No price or category fields. | They do not exist in the ESCI product schema. |

## 4. Amazon Reviews 2023 — Electronics metadata

| # | Decision | Reason / evidence |
|---|---|---|
| M1 | This is item metadata only; no interaction data is created or implied. | The reviews directory is empty, and reviews would not be clicks or purchases anyway. |
| M2 | Key `parent_asin`. | Unique across all 1,610,012 rows (no `asin` column exists). |
| M3 | Price parsing keeps `price_raw` and adds `price` + `price_status`; only `valid` rows have a price. | Missing (`"None"` string): 1,083,247 (67.3 %) · valid: 526,439 · `—`: 266 · `"from X"` (lower bound only): 50 · zero: 10 · unparseable: 0. Nothing imputed. |
| M4 | Valid high prices are kept, not capped. | 7,490 > $1,000 and 45 > $10,000 (max $44,630), plausible for professional equipment. Outlier handling is a modelling decision. |
| M5 | `brand` = `details.Brand` if present, else `store`; `brand_source` records which. | Both present and agree for 96.3 % (1,110,814 of 1,153,834); `store` is the only source for 446,656 items; 9,459 have neither. 0 JSON errors. 16,840 placeholder brands flagged. |
| M6 | Keep `main_category`, the `categories` list, `category_path` and `category_leaf` as-is. | `main_category` null 6.6 %, `categories` empty 8.0 %. Some level-2 nodes are internal (`samsung_tradein`, `3P ASINs 1500`); left as observed. |
| M7 | Ratings outside [1, 5] or negative counts would become null. | None found. |
| M8 | Not carried forward: `images`, `videos`, `bought_together` (100 % null), `subtitle` (99.95 % null), `author` (99.97 % null). | Media URLs and near-empty fields. `details` raw JSON is kept for future attribute extraction. |

## 5. ESCI ↔ Amazon metadata product-ID overlap

Exact match of ESCI `product_id` against metadata `parent_asin` (no fuzzy or
case-insensitive matching):

| locale | ESCI listings | exact ID matches | rate | title-consistent (token Jaccard ≥ 0.5) | median Jaccard |
|---|---|---|---|---|---|
| us | 1,215,854 | 30,220 | 2.49 % | 28,497 | 1.00 |
| es | 260,011 | 2,314 | 0.89 % | 217 | 0.22 |
| jp | 339,059 | 1,128 | 0.33 % | 75 | 0.18 |

32,871 distinct product IDs match; 58,122 examples (2.2 %) and 13,188 queries
involve a matched product.

**Decision:** the datasets stay separate. The IDs are compatible (both ASINs), and
for `us` the matches are almost always the same product. For `es`/`jp`, low title
similarity is largely a language difference (English metadata vs Spanish/Japanese
listings) and cannot confirm identity. The overlap is written to
`data/processed/joins/esci_amazon_metadata_id_overlap.parquet` for analysis only;
no metadata is attached to ESCI products.

## 6. Decisions approved after Phase 1 review (2026-12-02)

All seven open items were reviewed and approved. Where a decision needs a
setting, it lives in `configs/config.yaml` and is checked by `tests/test_config.py`.

| # | Approved decision | Where it is enforced |
|---|---|---|
| A1 | The 4 excluded queries (51 official-train rows) stay `excluded`. | `src/data/splits.py`; already in the processed outputs. |
| A2 | Primary embedding model is **`intfloat/multilingual-e5-small`** (replacing `all-MiniLM-L6-v2`). Inputs use the E5 prefixes: `"query: "` for queries, `"passage: "` for product text. Retrieval is evaluated per locale. | `embedding.model_name`, `embedding.query_prefix`, `embedding.passage_prefix`; `EmbeddingConfig.format_query()` / `format_passage()`; `experiments.report_by: [product_locale]`. |
| A3 | Amazon metadata may be used as **optional** features, limited to the 28,497 title-consistent `us` matches (verified in the overlap table: 28,497 listings, 28,497 distinct IDs). An availability indicator (`has_amazon_metadata`) marks covered products, and models are compared with and without the features (ablation). The 292 title-consistent and 3,150 unconfirmed `es`/`jp` matches are not used, nor the 1,723 unconfirmed `us` ones. | `experiments.metadata_enrichment` (off by default; `allowed_locales: [us]`; `require_title_consistent: true`). |
| A4 | Primary experiments use the **full** ESCI dataset. The small version (`small_version == True`) is for fast development and smoke tests. Results are reported separately and never pooled. | `experiments.primary_dataset: full`, `experiments.smoke_test_dataset: small`. |
| A5 | Relevance gains E = 1.0, S = 0.1, C = 0.01, I = 0.0; 10 % query-level validation split with seed 42; official test set preserved. | `preprocessing.relevance_gains`, `preprocessing.validation_fraction`, `project.random_seed`; split integrity validated on every run. |
| A6 | `searchable_text` stays stored in `products.parquet` (1.38 GiB). | No change. |
| A7 | The ~23-minute metadata preprocessing step is not optimised. | No change. |

Note: none of these decisions required regenerating the processed data. The
embedding model and the experiment protocol are used from Phase 2/3 onwards.
