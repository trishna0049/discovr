# Phase 2 — review corrections (2026-12-02)

Targeted corrections requested after the Phase 2 review. No architecture change, no
Phase 1 regeneration, no Phase 3 work. All validation-split numbers are
**development-set results** (rules were adjusted after inspecting validation output);
silver agreement is **not precision**; the official test split was not read.

## 1. Typo correction reliability

Changes (`src/query/typo.py`, `configs/config.yaml → query.typo`):

* **Confidence margin.** Candidates whose similarity is within `similarity_margin`
  (0.10) of the best candidate are competitors (singular/plural forms of the best word
  excluded). `confidence = f_best / (f_best + f_runner_up)` must be ≥ `min_confidence`
  (0.75), otherwise the corrector **abstains** (`ambiguous`). This replaces the old rule
  that only compared candidates at the same edit distance.
* **Misspelled target check.** Abstain (`target_looks_misspelled`) when the proposed word
  is one edit from a *different* word ≥ `misspelled_target_ratio` (10×) more frequent —
  catalogue titles contain frequent misspellings (`vaccum`, `trainning`).
* **Protection** (unchanged, now tested end to end): brand names, model series, colour
  words, tokens with digits (numbers, model codes), known catalogue words, plurals of
  known words, Spanish words in US queries.
* **Every proposal is preserved** in `processing_metadata.typo_proposals` (candidate,
  similarity, edit distance, frequency, runner-up, confidence, decision). **Only `applied`
  proposals** enter `corrected_terms` and can change `retrieval_query`.
* Thresholds were set once from first principles (0.10 ≈ one edit on a 10-letter word;
  0.75 = the previous 3:1 frequency requirement). Two *logic* bugs found while measuring
  were fixed (plural forms counted as competitors / as "more frequent neighbours"); no
  threshold was iterated against validation examples.

Results (development set):

| measure | before | after |
|---|---|---|
| applied corrections on US validation queries | 199 | 174 |
| abstained proposals recorded | – | 159 (49 ambiguous, 101 below similarity, 9 misspelled target) |
| perturbation: restored / wrong / not corrected | 93.2% / 1.7% / 5.1% | 90.3% / 0.9% / 8.8% |
| subjective review, fresh sample of applied corrections | 82.5% ✓ / 15% ✗ | 80.0% ✓ / 17.5% ✗ (see note) |

The fresh-sample review (AI-assistant review, not human — `manual_review.md`) shows **no
measurable precision gain on applied corrections** (n = 40, ≈ ±12 points). The new checks
remove ambiguous corrections but cannot detect the dominant remaining error: a rare word
or proper name whose only close catalogue word is unrelated (`coble`→`cable`,
`mocus`→`focus`). Options needing a decision are listed at the end.

## 2. Category extraction

Changes (`src/query/categories.py`, `query.category.min_confidence`, `function_words`):

* Every category mention has `confidence` and `evidence`: `multiword_phrase` 0.9,
  `synonym` 0.8, `single_word_head` 0.7; a match followed by another content word is a
  compound **modifier** and its confidence is halved (`memory` in "memory foam pillow"
  → 0.35). Function words, generic terms, numbers and tokens explained as attributes,
  brands or prices do not count as content words.
* The primary category is the last product-role mention with confidence ≥ 0.5.
* Category moved from `filters` to **`hints`** (`use: soft_ranking_signal`) so later
  stages cannot treat it as a mandatory filter.
* Fixed: `memory foam pillow` → no category; also `memory foam mattress topper`.
  Valid multiword categories keep strong evidence (`memory card 64gb` → *Memory Cards*).
* Effect (development set): US category coverage 17.9% → 13.4%; strict / lenient silver
  agreement 47.6% / 56.9% → 50.0% / 58.3% (n = 300 extractions). es/jp: still no category.

## 3. Attribute extraction (colour words in names)

* `query.attributes.non_colour_phrases` (per language): colour words inside configured
  fixed expressions are not colours (`black panther`, `white noise`, `blue yeti`,
  `pantera negra`, ...). Each suppression is noted (`attribute:colour_in_name:…`).
* Colour words inside a matched brand name are suppressed (`red wing` → brand Red Wing,
  no colour; `attribute:colour_in_brand:red`).
* Regression tests: black panther figure, white noise machine, white noise, blue yeti
  microphone, black panther costume **black** (colour kept), black iphone case (kept),
  pantera negra disfraz, red wing boots. Legitimate colour extraction is unchanged
  (US colour coverage 6.5% → 6.3%).
* Limitation: unlisted names containing colour words still yield a colour; `blue yeti`
  yields the brand YETI (the cooler brand) — the colour is correctly suppressed.

## 4. Japanese brand matching (`ソニーテレビ`)

Investigated a lightweight, deterministic split: a katakana run starting with an accepted
katakana brand (≥ 3 characters) whose remainder is a frequent stand-alone word in Japanese
product titles. One-off analysis on **training** queries (12,112 jp queries), using the
Exact products' brands as weak evidence:

| remainder must occur in titles at least | candidate splits | with brand evidence | agree |
|---|---|---|---|
| 20 times | 233 | 227 | 72 (31.7%) |
| 100 times | 169 | 166 | 58 (34.9%) |

Typical false splits are ordinary compounds: `レインコート` (raincoat → brand レイン),
`ヘッドセット` (headset → ヘッド), `リアルタイム`, `トップリーグ`, `ドラゴンボール`. Reliable
matching needs morphological segmentation, which is out of scope, so **nothing was
implemented**. The limitation is documented and covered by regression tests
(`ソニーテレビ` → no brand; `ソニー テレビ` → ソニー(SONY)).

## 5. Ruff configuration

* Removed the broad `"data"` entry from `extend-exclude` (it also excluded `src/data/`).
* Removed the package-wide `src/query/** = RUF001/RUF002/RUF003` suppression added in
  Phase 2; confusable characters in code are now explicit escapes (`–`, `’`,
  `×`), docstrings were reworded, and full-width test data in
  `evaluation_cases.py` is generated by a `fullwidth()` helper.
* Fixed all 23 previously hidden `src/data/` findings: 3 × `os.replace` → `Path.replace`,
  1 redundant `int()`, 10 ambiguous characters, 9 long lines (plus `ruff format`, which had
  never run on `src/data/`).
* Remaining per-file rule exceptions: `tests/**` ignores D100–D103 (docstrings) and RUF001
  — tests deliberately contain full-width/confusable inputs. No package-wide suppression.
* `ruff check .` now lints all 72 Python files (src/data, src/query, src/utils, scripts,
  tests).

## 6. Expected failures (strict xfail)

The five strict xfails from the Phase 2 report:

| # | test | why it failed | classification | status / what resolves it |
|---|---|---|---|---|
| 1 | `tests/test_query_attributes.py::test_controlled_attribute_cases[black panther figure]` | "black" extracted as a colour | bug-level limitation | **Fixed** (non-colour phrases); now a normal passing regression test |
| 2 | `tests/test_query_attributes.py::test_controlled_attribute_cases[white noise machine]` | "white" extracted as a colour | bug-level limitation | **Fixed**; now a normal passing test |
| 3 | `tests/test_query_integration.py::test_typo_cases[wireles mouse]` | "wireles" occurs in 4 catalogue titles (≥ `known_word_min_count` 3), so it is a protected known word | accepted limitation (catalogue-as-dictionary trade-off) | Still xfail. Needs a rule correcting *known but rare* words with a far more frequent neighbour, or an external English dictionary — both raise over-correction risk |
| 4 | `tests/test_query_integration.py::test_typo_cases[jewlery box]` | "jewlery" occurs in 24 titles | accepted limitation | Still xfail; same as #3 |
| 5 | `tests/test_query_integration.py::test_category_cases[memory foam pillow]` | single-word category "memory" inside a product phrase | bug | **Fixed** (modifier evidence); now passing |

New strict xfail added during the corrections:

| test | why it fails | classification | what resolves it |
|---|---|---|---|
| `tests/test_query_integration.py::test_category_cases[nintendo switch]` | "switch" is in head position and *Switches* is a real category node | accepted limitation | product-line knowledge (tokens after a brand naming a product) or query-validated category phrases |

Current suite: 506 passed, 3 strict xfails (#3, #4 and `nintendo switch`).

## 7. Evaluation reporting

`query_understanding_report.md` now carries a development-set banner, labels every
validation section as development set, states that silver agreement is not precision,
and labels the typo review as subjective AI-assistant review.

## 8. Verification of "no official test data read"

`pyarrow.parquet.read_table` was instrumented during a full vocabulary rebuild and a full
evaluation run. Every read of `examples.parquet` / `query_splits.parquet` carried a
split filter: vocabulary build `dataset_split in ['train']` (1,784,306 rows = the train
split), evaluation `dataset_split = 'validation'` (198,915 rows = the validation split).
Note: the pre-existing Phase 1 output-validation tests (`tests/test_processed_outputs.py`)
count official-test rows to verify that the test split was preserved; they do not use
test data for anything else.

## Decisions for the reviewer

1. **Typo precision** is ~80% on applied corrections (subjective, n = 40). Options offered:
   (a) accept; (b) additional query variant; (c) length ≥ 7 only; (d) disable.
   **Decision: (b)** — implemented as described in section 9.
2. Whether the `non_colour_phrases` list should be extended or derived from data (open).

## 9. Final adjustment — corrected text as an additional query variant (option b)

* `retrieval_query` is the **primary** query: normalised text minus the price expression.
  It is never changed by typo correction (`original_query` and `normalised_query` are
  never changed either).
* `corrected_query_variant` (new, optional): `retrieval_query` with every *applied*
  correction substituted, in query order. Exactly one variant per query, so multiple
  corrections never produce a combinatorial set; `None` when no correction qualifies.
* Brands, categories, price and attributes are now extracted from the uncorrected text
  (previously from the corrected text), so a correction cannot change the primary
  interpretation (e.g. `samsnug galaxy s25` no longer yields the brand Samsung; its
  variant is `samsung galaxy s25`).
* Every proposal with scores and its applied/abstained decision stays in
  `processing_metadata.typo_proposals`. Typo thresholds are unchanged.
* Config: `query.retrieval_query.apply_typo_corrections` was replaced by
  `build_corrected_variant` (default `true`).
* Schema validation: a variant requires applied corrections and must differ from
  `retrieval_query`.
* Tests (`tests/test_query_variants.py`): no correction / one / several / mixed
  applied+abstained proposals, uncertain correction → no variant, a wrong-but-confident
  correction (`saltana` → `santana`) cannot replace the original, price removed from both
  queries, no variant for es/jp, schema consistency.
* Effect (development set): typo decisions unchanged (174 applied corrections, same reviewed sample); a variant exists for 2.3% of US validation queries. Because corrections no longer feed extraction, US product-brand extractions fell from 1,705 to 1,678 (silver agreement 72.4% → 72.2%) and category extractions from 300 to 297 (strict / lenient agreement 50.5% / 58.9%); es/jp unchanged.
* No retrieval or result fusion is implemented in Phase 2.
