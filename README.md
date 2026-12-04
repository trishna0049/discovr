# DISCOVR

**AI-Powered Personalized Marketplace Discovery & Ranking Engine**

![Python](https://img.shields.io/badge/python-3.12-blue)
![Status](https://img.shields.io/badge/status-Phase%204%3A%20hybrid%20retrieval-orange)
![License](https://img.shields.io/badge/license-MIT-green)

> **Current status:** Phases 0–4 are complete (foundation, data engineering, rule-based
> query understanding, BM25 retrieval, and semantic E5 + FAISS retrieval fused with BM25
> by Reciprocal Rank Fusion). **No model has been trained and no ranking stage or API
> exists yet**; the embedding model is used off the shelf. Rows of "Core ML capabilities"
> without ✅ describe the planned system. See
> [Implementation status](#13-current-implementation-status).

---

## 1. Overview

DISCovr is an end-to-end machine-learning engineering project that builds a
marketplace search engine of the kind used by e-commerce platforms: it interprets
a shopper's query, retrieves candidate products with both keyword and semantic
search, and re-ranks them with a personalised learning-to-rank model. The project
covers the full lifecycle: data engineering, modelling, offline evaluation,
experiment tracking, model serving and monitoring.

## 2. Problem statement

Marketplace search has to return relevant products from catalogues of millions of
items in milliseconds. Keyword matching misses synonyms and intent ("earbuds for
running" vs. "sports wireless headphones"); purely semantic search misses exact
attributes such as model numbers and brands; and a single global ranking ignores
that different shoppers want different results for the same query. New users and
new products have no interaction history at all (the cold-start problem).

DISCovr addresses these problems with a multi-stage retrieve-then-rank
architecture, evaluated against the human relevance judgements in the Amazon ESCI
dataset.

## 3. Objectives

1. Build a reproducible data pipeline over the Amazon ESCI and Amazon Reviews 2023 datasets.
2. Combine lexical (BM25) and dense (Sentence Transformers + FAISS) retrieval with Reciprocal Rank Fusion.
3. Train an XGBoost learning-to-rank model with query, product and user-behaviour features.
4. Personalise rankings, with explicit cold-start strategies for new users and items.
5. Evaluate offline with standard ranking metrics (NDCG@k, MRR, Recall@k, MAP) and simulate A/B tests.
6. Track every experiment in MLflow.
7. Serve the ranking pipeline through a FastAPI service, monitor it with a Streamlit dashboard, and package everything with Docker.

## 4. Core ML capabilities

| Stage | Capability | Technique (✅ implemented, otherwise planned) |
|---|---|---|
| Query understanding ✅ | Normalisation, typo correction, brand / category / price / attribute intent | Unicode normalisation, RapidFuzz edit distance, catalogue-derived vocabularies, rules |
| Lexical retrieval ✅ | Exact keyword and attribute matching | BM25 (own NumPy CSR implementation; `rank-bm25` as test reference) |
| Semantic retrieval ✅ | Meaning-based matching across us / es / jp | Multilingual E5 embeddings (`intfloat/multilingual-e5-small`, `query:` / `passage:` prefixes) + FAISS inner-product index per locale (exact flat; fp16 scalar quantisation for us) |
| Hybrid retrieval ✅ | Merge lexical and semantic candidates | Reciprocal Rank Fusion (RRF, k = 60, equal weights) |
| Ranking | Learn relevance from labelled data | XGBoost learning-to-rank (pairwise / LambdaMART) |
| Personalisation | Adapt to user behaviour | Behavioural feature engineering (simulated users) |
| Cold start | New users / new products | Popularity and content-based fallbacks |
| Evaluation | Offline quality measurement | NDCG@k, MRR, Recall@k, MAP; A/B simulation |
| Experimentation | Reproducible comparisons | MLflow tracking |
| Serving | Online inference | FastAPI + Uvicorn |
| Monitoring | Operational visibility | Streamlit + Plotly dashboard |

## 5. Technology stack

| Area | Tools |
|---|---|
| Core | Python 3.12, Pandas, NumPy, PyArrow |
| ML / NLP | Scikit-learn, RapidFuzz, rank-bm25, Sentence Transformers, PyTorch (CPU), FAISS (CPU), XGBoost |
| Experimentation | MLflow, custom ranking metrics |
| Backend | FastAPI, Uvicorn, Pydantic, SQLite, SQLAlchemy |
| Dashboard | Streamlit, Plotly |
| Engineering | Pytest, Ruff, Docker, Docker Compose, Git |

## 6. Dataset sources and attribution

Datasets are **not** included in this repository and are excluded by `.gitignore`.
Download them yourself and respect their licences.

| Dataset | Role | Local path | Source |
|---|---|---|---|
| **Amazon ESCI Shopping Queries** | Primary search and ranking dataset: queries, products, and Exact / Substitute / Complement / Irrelevant relevance labels | `data/raw/esci/` | [amazon-science/esci-data](https://github.com/amazon-science/esci-data) |
| **Amazon Reviews 2023 (Electronics)** | Product metadata enrichment and (later) behavioural signals | `data/raw/amazon_reviews/electronics/` | [McAuley Lab, UCSD](https://amazon-reviews-2023.github.io/) |

**Citations**

- Reddy, C. K., Màrquez, L., Valero, F., Rao, N., Zaragoza, H., Bandyopadhyay, S.,
  Biswas, A., Xing, A., & Subbian, K. (2022). *Shopping Queries Dataset: A
  Large-Scale ESCI Benchmark for Improving Product Search.* arXiv:2206.06588.
  Released under the Apache License 2.0.
- Hou, Y., Li, J., He, Z., Yan, A., Chen, X., & McAuley, J. (2024). *Bridging
  Language and Items for Retrieval and Recommendation.* arXiv:2403.03952.
  Intended for research use; check the dataset page for current terms.

Expected raw files:

```
data/raw/esci/
├── shopping_queries_dataset_examples.parquet
├── shopping_queries_dataset_products.parquet
└── shopping_queries_dataset_sources.csv
data/raw/amazon_reviews/electronics/
├── metadata/full-0000{0..9}-of-00010.parquet   (10 shards)
└── reviews/                                    (to be added in a later phase)
```

## 7. High-level system architecture

```mermaid
flowchart LR
    U([User query]) --> QU[Query understanding<br/>normalisation · fuzzy matching · intent]
    QU --> HR

    subgraph HR[Hybrid retrieval]
        direction TB
        BM25[BM25<br/>lexical]
        SEM[Sentence Transformers<br/>+ FAISS index]
        RRF[Reciprocal Rank Fusion]
        BM25 --> RRF
        SEM --> RRF
    end

    HR --> CG[Candidate generation<br/>top-K products]
    CG --> LTR[Personalised learning-to-rank<br/>XGBoost]
    UP[(User profiles &<br/>behavioural features)] --> LTR
    CS[Cold-start<br/>fallbacks] --> LTR
    LTR --> R([Ranked results])

    subgraph SUP[Supporting components]
        direction TB
        EV[Offline evaluation<br/>NDCG · MRR · Recall · A/B simulation]
        ML[MLflow<br/>experiment tracking]
        API[FastAPI<br/>model serving]
        DASH[Streamlit<br/>monitoring dashboard]
        DK[Docker / Compose<br/>deployment]
    end

    LTR -. metrics .-> EV
    EV -. runs & artefacts .-> ML
    ML -. registered models .-> API
    API -. serves .-> R
    API -. logs & metrics .-> DASH
    DK -. packages .-> API
    DK -. packages .-> DASH
```

*Implemented: query understanding and hybrid retrieval (BM25, semantic E5 + FAISS, RRF),
which produce the candidate pool. Everything from learning-to-rank onwards is planned.*

## 8. Project structure

```
Discovr/
├── configs/
│   └── config.yaml          # Central application settings
├── data/                    # Git-ignored (except .gitkeep)
│   ├── raw/                 # Downloaded datasets — read-only, never modified
│   │   ├── esci/
│   │   └── amazon_reviews/electronics/{metadata,reviews}/
│   ├── processed/           # Cleaned / feature data (Phase 1+)
│   └── synthetic/           # Simulated user behaviour (later phase)
├── src/
│   ├── data/                # Data engineering (inventory.py: file checks)
│   ├── query/               # Query understanding (Phase 2)
│   ├── retrieval/           # BM25 (Phase 3), E5 + FAISS, RRF fusion (Phase 4)
│   ├── personalization/     # User features, cold start      (planned)
│   ├── ranking/             # Learning-to-rank               (planned)
│   ├── evaluation/          # Ranking metrics, A/B sim       (planned)
│   ├── experiments/         # MLflow tracking                (planned)
│   ├── api/                 # FastAPI serving                (planned)
│   └── utils/               # config.py · logger.py · seed.py
├── dashboard/               # Streamlit app                  (planned)
├── models/                  # Trained models & indexes (git-ignored)
├── notebooks/               # Exploratory analysis
├── reports/                 # Evaluation reports & figures
├── scripts/
│   ├── verify_setup.py      # Environment + dataset verification
│   ├── profile_raw_data.py  # Phase 1 raw-data profiling
│   ├── preprocess_data.py   # Phase 1 preprocessing pipeline
│   ├── build_query_vocabulary.py        # Phase 2 vocabulary cache
│   ├── evaluate_query_understanding.py  # Phase 2 evaluation
│   ├── build_bm25_index.py              # Phase 3 BM25 indexes
│   ├── evaluate_bm25.py                 # Phase 3 evaluation
│   ├── build_semantic_index.py          # Phase 4 E5 + FAISS indexes
│   └── evaluate_hybrid_retrieval.py     # Phase 4 BM25 vs semantic vs hybrid
├── tests/                   # Pytest suite
├── logs/                    # Runtime logs (git-ignored)
├── .env.example             # Optional environment overrides
├── pyproject.toml           # Packaging, pytest and ruff config
├── requirements.txt         # Full planned dependency manifest
└── LICENSE
```

## 9. Configuration

All settings live in [`configs/config.yaml`](configs/config.yaml) and are loaded
through `src.utils.config`:

```python
from src.utils.config import get_config
from src.utils.logger import setup_logging, get_logger
from src.utils.seed import set_seed

config = get_config()  # immutable, paths resolved to absolute pathlib.Paths
setup_logging(config.logging)  # timestamped console + rotating file logs (text or JSON)
set_seed(config.project.random_seed)

log = get_logger(__name__)
log.info("ESCI examples at %s", config.data.esci.examples)
```

- Relative paths resolve against the project root, never the current working directory.
- Environment variables (`DISCOVR_*`, `MLFLOW_TRACKING_URI`) override YAML values; see [`.env.example`](.env.example).
- Invalid values fail fast with a `ConfigError` naming the offending key.

## 10. Installation (Windows)

Prerequisites: **Python 3.12** (64-bit) and Git. Check with `py -3.12 --version`.

### 10.1 Create and activate a virtual environment (PowerShell)

```powershell
cd "D:\path\to\Discovr"
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

If activation is blocked by the execution policy, run once:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

### 10.2 Install dependencies

```powershell
# Phase 0 — infrastructure + test tooling only (small, fast)
pip install -e ".[dev]"

# Later phases — install groups as they are needed
pip install -e ".[data]"        # Phase 1: pandas, numpy, pyarrow
pip install -e ".[query]"       # Phase 2: rapidfuzz, pydantic
pip install -e ".[retrieval]"   # Phase 3: rank-bm25 (reference implementation in tests)
pip install -e ".[semantic]"    # Phase 4: torch (CPU), sentence-transformers, faiss-cpu
pip install -e ".[ml]"          # ranking: scikit-learn, xgboost, ...
pip install -e ".[tracking]"    # mlflow
pip install -e ".[serving]"     # fastapi, uvicorn, pydantic, sqlalchemy
pip install -e ".[dashboard]"   # streamlit, plotly

# Or everything at once
pip install -r requirements.txt
pip install -e . --no-deps
```

### 10.3 Windows compatibility notes

- **Python version:** XGBoost 3.x requires Python ≥ 3.12, so Python 3.11 is not supported.
  Python 3.12 is the reference version; 3.13 should also work.
- **PyTorch:** the default PyPI wheel on Windows is CPU-only, which is what this project
  needs. It is a large download (~250 MB). It requires the
  [Microsoft Visual C++ Redistributable](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist);
  install it if `import torch` fails with a DLL error.
- **FAISS:** `faiss-cpu` publishes Windows wheels for Python 3.10–3.14 on PyPI, so
  conda is not required. GPU FAISS is not available on Windows via pip and is not needed.
- **Docker / Linux:** on Linux the default PyTorch wheel bundles CUDA (multiple GB).
  The Dockerfile (later phase) will install from
  `https://download.pytorch.org/whl/cpu` to keep images small.
- **Hugging Face cache:** the embedding model is cached in `models/embeddings/`
  (`embedding.cache_dir`, git-ignored) at the revision pinned in `semantic.model_revision`;
  it is downloaded only if it is not cached yet.
- **transformers version:** `sentence-transformers` 6 needs `transformers` 5. Installing
  packages that pin an older `transformers` (e.g. `optimum`) breaks its import; run
  `pip check` after adding ML packages.
- **Long paths:** if installs fail with path-length errors, enable Windows long-path support.

## 11. Testing

```powershell
pytest                    # full suite, including dataset availability checks
pytest -m "not data"      # skip checks that need the raw datasets (e.g. CI)
pytest --cov=src          # with coverage
ruff check .              # lint
ruff format --check .     # formatting check
python scripts/verify_setup.py   # environment + dataset report (reads file sizes only)
```

Dataset tests check filenames and file sizes only; they never open the raw Parquet files.
Tests in `tests/test_processed_outputs.py` (also marked `data`) validate the Phase 1
outputs and are skipped until `scripts/preprocess_data.py` has been run.

## 11a. Phase 1 data pipeline

```powershell
pip install -e ".[data,dev]"
python scripts/profile_raw_data.py     # ~2 min: raw-data profile -> reports/data/
python scripts/preprocess_data.py      # ~15 min: cleaned Parquet -> data/processed/
python scripts/preprocess_data.py --steps esci_examples validate   # re-run selected steps
```

| Output | Contents |
|---|---|
| `data/processed/esci/examples.parquet` | Cleaned query–product judgements with `relevance_gain`, `official_split` and leakage-safe `dataset_split` |
| `data/processed/esci/query_splits.parquet` | One row per query: split assignment, exclusion reason, label counts |
| `data/processed/esci/products.parquet` | Cleaned product catalogue (HTML removed, brand placeholders flagged, `searchable_text`) |
| `data/processed/amazon_reviews/electronics_metadata.parquet` | Cleaned Electronics item metadata with parsed prices and resolved brands |
| `data/processed/joins/esci_amazon_metadata_id_overlap.parquet` | Exact ID matches between the two datasets (analysis only — not merged) |

Reports: [`reports/data/data_profile.md`](reports/data/data_profile.md) (raw-data profile),
[`reports/data/preprocessing_decisions.md`](reports/data/preprocessing_decisions.md)
(every cleaning decision and its rationale) and `reports/data/preprocessing_summary.json`
(row accounting, runtimes, peak memory).

### Experiment protocol (approved after Phase 1)

- **Datasets:** primary results use the full ESCI dataset; the small version
  (`small_version == True`) is for development and smoke tests only. The two are
  always reported separately.
- **Splits:** official test preserved; 10 % of official-train query groups for
  validation (seed 42); 4 leakage-prone queries are `excluded`.
- **Relevance gains:** E = 1.0, S = 0.1, C = 0.01, I = 0.0.
- **Reporting:** every retrieval and ranking metric is also broken down by `product_locale`.
- **Embeddings:** `intfloat/multilingual-e5-small`; always encode with
  `config.embedding.format_query(...)` / `format_passage(...)` so the E5 prefixes are applied.
- **Amazon metadata:** optional, off by default, `us` title-confirmed matches only,
  with a `has_amazon_metadata` indicator and a with/without ablation.

All of these are set in `configs/config.yaml` (`embedding`, `experiments`, `preprocessing`).

## 11b. Phase 2 query understanding

Raw marketplace queries are turned into a validated, structured representation
that later retrieval and ranking phases consume. One call does everything:

```python
from src.query import process_query

q = process_query("Apple iPhone 16 black 256GB under ₹80,000", locale="us")
q.brand  # "Apple"
q.attribute_values("model_identifier")  # ["iphone 16"]
q.attribute_values("colour")  # ["black"]
q.attribute_values("storage")  # ["256gb"]
q.max_price, q.currency, q.price_operator  # 80000.0, "INR", "<"
q.retrieval_query  # "apple iphone 16 black 256gb"  (primary query; price became a filter)
q.corrected_query_variant  # None here; set only when a confident typo correction exists
q.filters  # {"brand": ["Apple"], "price": {...}, "colour": ["black"], ...}
q.hints  # soft ranking signals only, e.g. {"category": {...}} (never a filter)
```

*(Illustrative: the output is produced by the rules and vocabularies below, not hard-coded.)*

### Processing flow

```mermaid
flowchart LR
    Q([raw query + locale]) --> N[Normalise<br/>HTML · NFKC width · case · whitespace]
    N --> L[Language<br/>locale + script check]
    L --> P[Price intent]
    L --> A[Attributes<br/>colour · RAM/storage · size · model id]
    L --> B[Brands<br/>catalogue vocabulary]
    L --> C[Categories<br/>Amazon metadata tree · US]
    L --> T[Typo proposals<br/>confident English only]
    P & A & B & C --> S([StructuredQuery<br/>primary retrieval_query + filters + hints])
    T -.confident corrections only.-> V([corrected_query_variant<br/>optional extra query])
```

| Module (`src/query/`) | Responsibility |
|---|---|
| `normalize.py`, `tokenize.py`, `language.py` | Normalisation identical to Phase 1 `query_normalized`; script-aware tokens (Latin / katakana / hiragana / kanji); locale-based language with a script consistency check |
| `typo.py` | Edit-distance correction (RapidFuzz, OSA) against the locale's product-title vocabulary, with protection rules |
| `brands.py`, `categories.py`, `matching.py` | Token-bounded, leftmost-longest phrase matching; compatibility roles ("case **for samsung**") |
| `price.py` | Rule-based price intent (en/es/ja surface forms) with explicit rejection reasons |
| `attributes.py` | Colour, RAM / storage / capacity, size (inch), battery, model identifiers, custom regexes |
| `vocabulary.py` | Builds and caches brand, category and word vocabularies from processed data (training queries only) |
| `schema.py` | Pydantic `StructuredQuery` and its parts |
| `processor.py` | `QueryProcessor` / `process_query()` |
| `evaluation.py`, `evaluation_cases.py`, `report.py` | Evaluation and report |

### Structured query schema (`StructuredQuery`)

| Field | Meaning |
|---|---|
| `original_query` | exactly as typed — never modified |
| `normalised_query` | normalised text (same as Phase 1 `query_normalized`) |
| `retrieval_query` | **primary** retrieval query: normalised text − price expression; typo corrections never change it |
| `corrected_query_variant` | optional **additional** query: `retrieval_query` with every confident correction applied (left to right); `None` if no correction qualifies |
| `language`, `locale` | `en`/`es`/`ja`/`und`; marketplace locale |
| `corrected_terms` | *applied* corrections with similarity, edit distance, candidate frequency and confidence |
| `brand`, `brands` | primary product brand; all mentions with role (`product` / `compatibility`) and catalogue evidence |
| `category`, `category_phrase`, `category_path`, `categories` | Amazon-metadata category node, the phrase that matched, its path, all mentions with `confidence` and `evidence` |
| `min_price`, `max_price`, `currency`, `price_operator`, `raw_price_expression` | price intent (`<`, `<=`, `>`, `>=`, `between`) |
| `attributes` | name, exact value, normalised value, unit, evidence |
| `filters` | candidate hard constraints (brand, price, attributes) built only from extracted values |
| `hints` | soft ranking signals only — the category (with confidence and evidence) lives here, never in `filters` |
| `query_tokens` | tokens of the normalised query |
| `processing_metadata` | language source/confidence, normalisation steps, components run/skipped (with reason), warnings, **all typo proposals** (applied and abstained, with scores), vocabulary fingerprint, `extensions` for later phases |

Every extracted field is optional; uncertain extractions stay empty.

### Typo correction: additional query variant (not replacement)

| Representation | Source | Changed by typo correction? |
|---|---|---|
| `original_query` | exactly as typed | never |
| `normalised_query` | normalisation only | never |
| `retrieval_query` | **primary** query: normalised − price | never |
| `corrected_query_variant` | optional extra query | yes — only confident corrections |

* Brands, categories, price and attributes are extracted from the *uncorrected* text, so
  the original query is always the primary interpretation.
* A proposal becomes a correction only if it passes the protection, similarity,
  confidence-margin and misspelled-target rules; every proposal (applied or abstained,
  with scores) is kept in `processing_metadata.typo_proposals`.
* With several confident corrections, one deterministic variant applies all of them in
  query order — no combinations are generated. No qualifying correction → no variant.
* Phase 2 does **not** retrieve or fuse results. Later phases may query with
  `retrieval_query` and, when present, `corrected_query_variant`, and decide how to
  combine them.

### Multilingual handling

* **No translation, no accent stripping, no stemming.** NFKC only folds width
  (`ｆｉｔｂｉｔ` → `fitbit`, `ﾊﾞﾀｰｹｰｽ` → `バターケース`).
* **Language** comes from the locale (us → en, es → es, jp → ja) and is marked
  *confident* only when the script agrees; no language-ID model is used.
* **Typo correction runs only for confident English** (US). Spanish and Japanese are
  never corrected; Spanish words inside US queries are protected.
* **Brands** use a per-locale vocabulary (e.g. `パナソニック(Panasonic)` matches both
  `パナソニック` and `panasonic`); Japanese suffix `用` marks compatibility.
* **Categories** exist only for US (the metadata tree is US/English Electronics); es/jp
  get no category rather than an invented or translated one.
* **Prices** support `menos de 50€`, `entre 100 y 200 euros`, `1.000 €`, `19,99€`,
  `3000円以下`, `1000円~3000円`.

### Configuration (`configs/config.yaml` → `query`)

| Key | Controls |
|---|---|
| `locales.<loc>` | language and per-locale switches for typo / brand / category |
| `typo.*` | enabled, `min_similarity`, `min_token_length`, `min_query_length`, `max_edit_distance`, known-word and candidate frequency thresholds, confidence margin (`similarity_margin`, `min_confidence`), `misspelled_target_ratio` |
| `brand.*` | enabled, minimum products, ordinary-word ratio, training-query validation thresholds, blocklist, compatibility cues / suffixes |
| `category.*` | enabled, vocabulary locales, minimum items, `min_confidence`, function words, generic terms, excluded node patterns, **synonyms** |
| `price.*` | enabled, currency symbols / words → ISO codes, quantity units, age-context words |
| `attributes.*` | enabled extractors, RAM / storage cues, storage threshold, model series, non-model codes, **colour dictionaries per language**, non-colour phrases (`black panther`), **custom regex patterns** |
| `retrieval_query.*` | `build_corrected_variant` (create the additional corrected query), remove price expressions |

Invalid values (e.g. `vocabulary_query_splits: [test]`, thresholds outside [0, 1],
bad regexes, non-ISO currency codes, unknown extractors) raise `ConfigError`.

### Vocabulary and evaluation

```powershell
pip install -e ".[query]"
python scripts/build_query_vocabulary.py          # ~90 s; cached in models/query/
python scripts/evaluate_query_understanding.py    # writes reports/query/
```

Vocabularies use the product catalogue, the metadata category tree and
**official-train queries only**; the evaluation uses the validation split; the
official test split is not read in Phase 2. Results, methodology and limitations:
[`reports/query/query_understanding_report.md`](reports/query/query_understanding_report.md)
the subjective typo review [`reports/query/manual_review.md`](reports/query/manual_review.md)
(an AI-assistant review, not a human annotation) and the review corrections
[`reports/query/phase2_review_corrections.md`](reports/query/phase2_review_corrections.md).
All validation numbers are **development-set results**; silver agreement is not precision.

### Known limitations (summary)

Typo correction abstains on ambiguous candidates, but a rare word or name with a single
unrelated close candidate is still "corrected" (~80% of reviewed applied corrections were
right); colour words in unlisted names still yield colours; category phrases are not
query-validated (`nintendo switch` → *Switches*) and exist only for US Electronics; no
Japanese word segmentation (`ソニーテレビ` is not matched — a dictionary split was measured
and rejected as unreliable); RAM vs storage without a cue is decided only for ≥ 64 GB.
Details in the report.

## 11c. Phase 3 BM25 keyword retrieval

Lexical product retrieval over the processed ESCI catalogue, driven by the Phase 2
structured query. **Only BM25 exists in this phase** — no semantic search, FAISS,
hybrid fusion or learning-to-rank.

```python
from src.query import process_query
from src.retrieval import search_products

structured = process_query("sony wh1000xm4 headphones", locale="us")
response = search_products(structured, top_k=10)  # or search_products("...", "us")
for hit in response.results:
    print(hit.rank, hit.product_id, round(hit.score, 3), hit.matched_query_variant, hit.title)
```

### Architecture (`src/retrieval/`)

| Module | Responsibility |
|---|---|
| `tokenization.py` | `analyze()` — one term analyser for documents and queries, built on Phase 2 normalisation and script-aware tokens |
| `corpus.py` | Streams locale documents from `products.parquet` (column selection, row-group skipping) |
| `bm25.py` | BM25 over CSR postings (NumPy); Lucene or rank-bm25-compatible Okapi IDF; deterministic top-K |
| `index.py` | Chunked index build, atomic publish, manifest/versioning, validation, memory-mapped loading |
| `search.py` | `BM25SearchEngine` / `search_products()`: original + corrected variants, filters, merging |
| `results.py` | Pydantic `RetrievedProduct`, `SearchResponse` |
| `evaluation.py`, `report.py` | Metrics, validation-split evaluation, Markdown report |

`rank-bm25` is not used for serving: measured on 100k US products it took ~99 ms per
query (linear in corpus size, ≈ 1.2 s for 1.2M products) and keeps one Python dict per
document. It is used in the tests as a reference: in `idf: okapi` mode our scores equal
`rank_bm25.BM25Okapi` exactly.

### Corpus

One document per `(product_id, product_locale)`, in catalogue order. Default fields:
`product_title`, `product_brand` (skipped when `brand_is_placeholder`), `product_color`,
`product_bullet_point`; `product_description` is optional (see the ablation in the report).
Missing fields are skipped; nothing is invented. The ESCI catalogue has **no price and no
category field**. Index text uses product content only — no relevance labels, no query
text, no Amazon-metadata enrichment.

### Tokenisation

| Locale | Strategy |
|---|---|
| us (en) | Phase 2 normalisation (NFKC, case folding); word tokens; product codes kept whole and expanded (`wh-1000xm4` → `wh1000xm4`, `wh`, `1000xm4`; `rtx4070` → `rtx`, `4070`); decimals kept whole; no stemming |
| es | Same; accents preserved (`inalámbricos`), nothing translated, no stemming |
| jp | Kana/kanji script runs **plus character bigrams** (CJK-bigram baseline). This is **not** morphological segmentation; bigrams also create meaningless pairs |

### Indexes and commands

One index per locale under `models/bm25/<locale>/` (git-ignored): CSR postings,
document lengths, sorted 64-bit term hashes, a `docs.parquet` id map and a
`manifest.json` (format/tokenizer version, corpus settings, source-file identity,
statistics, file checksums). Loading memory-maps the arrays and refuses corrupted,
stale or incompatible indexes with a clear error. `k1`, `b` and the IDF variant are
applied at query time (no rebuild needed).

```powershell
python scripts/build_bm25_index.py build                 # all locales (skips valid ones)
python scripts/build_bm25_index.py build --locale es     # one locale
python scripts/build_bm25_index.py build --rebuild       # force rebuild (atomic)
python scripts/build_bm25_index.py inspect --verify      # metadata + checksum validation
python scripts/build_bm25_index.py load --locale us --query "usb c cable"
python scripts/evaluate_bm25.py --ablations              # validation evaluation -> reports/retrieval/
```

### Query variants, filters and merging

* The Phase 2 `retrieval_query` is always searched; the `corrected_query_variant` is
  searched **in addition** when Phase 2 produced one (never instead).
* Merging (`max_normalized`): each variant's BM25 scores are divided by that variant's top
  score; a product's score is `max(original, corrected_weight * corrected)`; ties are broken
  by the raw original score, then document id. Results are deduplicated per product and
  keep both raw scores and the source variant (`original` / `corrected` / `both`). This is
  not RRF — fusion of lexical and semantic results is Phase 4.
* Filters: locale (separate indexes) and, optionally, the Phase 2 product-role brand
  (`retrieval.search.apply_brand_filter`, off by default). Price is reported as
  unsupported (no catalogue price); the category is a soft hint and is not used.

### Result schema

`SearchResponse`: original / normalised / retrieval query, corrected variant, locale,
`top_k`, `total_candidates`, candidates per variant, unknown terms, applied and
unsupported filters, ignored hints, merge policy, timings, index version and fingerprint,
the full `StructuredQuery`, and `results`. Each `RetrievedProduct`: `rank`, `product_id`,
`product_locale`, `title`, `brand`, `snippet`, `score` (merge score in [0, 1]),
`bm25_score`, `original_query_score`, `corrected_query_score`, `matched_query_variant`,
`metadata`.

### Evaluation

`scripts/evaluate_bm25.py` evaluates on the **validation** split only (the code refuses
`test`), per locale and separately for the small-version subset: Recall@5/10/20,
Precision@5/10, MRR@10, HitRate@10, NDCG@10 (graded gains E 1.0, S 0.1, C 0.01, I 0.0) and
Recall@100 (candidate pool). Relevant = E; unjudged products count as non-relevant, so
absolute values are lower bounds. Results, latency, index sizes and ablations:
[`reports/retrieval/bm25_report.md`](reports/retrieval/bm25_report.md).

### Known limitations

Lexical only (no synonyms, stemming or semantics); Japanese bigrams are a baseline, not
segmentation; no price filter (no catalogue price); category not used; brand filter off by
default; metrics are lower bounds because ESCI judges ~20 products per query.

## 11d. Phase 4 semantic and hybrid retrieval

Dense retrieval with a multilingual E5 encoder and one FAISS index per locale, fused with
the Phase 3 BM25 results by Reciprocal Rank Fusion (RRF). The fused list is the candidate
pool for the later learning-to-rank stage. The Phase 2 query processing and Phase 3 BM25
scoring are reused unchanged.

```python
from src.retrieval import search_hybrid, search_semantic

dense = search_semantic("wireless earbuds for running", locale="us", top_k=10)
hybrid = search_hybrid("wireless earbuds for running", locale="us", top_k=10)
for hit in hybrid.results:
    print(hit.rank, hit.product_id, round(hit.rrf_score, 4), sorted(hit.sources), hit.title)
```

### Architecture (`src/retrieval/`)

```mermaid
flowchart LR
    Q([Query]) --> P2[Phase 2<br/>StructuredQuery]
    P2 -- retrieval_query --> B1[BM25 top 100]
    P2 -- corrected variant --> B2[BM25 top 100]
    P2 -- retrieval_query --> S1[E5 + FAISS top 100]
    P2 -- corrected variant --> S2[E5 + FAISS top 100]
    B1 & B2 & S1 & S2 --> RRF[RRF<br/>k = 60, equal weights]
    RRF --> C([Fused candidates<br/>top 100, per-source provenance])
```

| Module | Responsibility |
|---|---|
| `embedding.py` | `TextEmbedder`: loads the pinned E5 model, adds `query: ` / `passage: ` prefixes, L2-normalises and checks unit norm |
| `semantic_index.py` | Resumable chunked encoding with parallel worker processes, FAISS index build, atomic publish, manifest with model signature and SHA-256 checksums, validated loading |
| `semantic.py` | `SemanticSearchEngine` / `search_semantic()`: original + corrected variants searched separately, merged by best cosine |
| `fusion.py` | `reciprocal_rank_fusion()`: pure function, no I/O; deterministic tie-breaking; keeps every source's rank and raw score |
| `hybrid.py` | `HybridSearchEngine` / `search_hybrid()`: builds the four source lists and fuses them; `candidate_lists()` exposes them for later re-ranking |
| `hybrid_results.py` | Pydantic `SemanticSearchResponse`, `HybridSearchResponse`, `HybridProduct` (`rrf_score` plus `sources` with rank and score per list) |
| `hybrid_evaluation.py`, `hybrid_report.py` | Validation evaluation of BM25 vs semantic vs hybrid, paired bootstrap intervals, ablations, latency, Markdown report |

### Embeddings and indexes

* **Model:** `intfloat/multilingual-e5-small` (384 dimensions), Hugging Face revision pinned
  in `semantic.model_revision`, CPU only. Passages are cut to 64 tokens
  (`semantic.max_seq_length`). This was a speed choice: 64 tokens kept a cosine of 0.975 to
  the full 512-token embedding at about twice the throughput of 128 tokens. No fine-tuning.
* **Documents:** exactly the Phase 3 BM25 documents (title, brand without placeholders,
  colour, bullet points; one per product and locale). No labels or query text are used.
* **Similarity:** inner product on unit vectors (= cosine).
* **Index types:** `semantic.index.types`. es and jp use exact `IndexFlatIP`. us uses
  float16 scalar quantisation (`sq_fp16`) because a float32 flat index (1.87 GB) did not fit
  in RAM next to the BM25 index.

| Locale | Vectors | Index | Files on disk (index + embeddings + ids) | Load time | Checksums |
|---|---|---|---|---|---|
| us | 1,215,854 | `sq_fp16` | 2,872 MB | 1.6 s | ✅ verified |
| es | 260,011 | `flat` | 815 MB | 0.4 s | ✅ verified |
| jp | 339,059 | `flat` | 1,063 MB | 1.2 s | ✅ verified |

Indexes live in `models/semantic/<locale>/`, and the model cache in `models/embeddings/`.
Both are git-ignored. Encoding at 64 tokens ran at about 38 products/s per worker
process (2 workers × 4 threads). A build is resumable: finished chunks are kept in
`models/semantic/.work/` and reused after an interruption.

```powershell
python scripts/build_semantic_index.py build                  # all locales (skips valid ones)
python scripts/build_semantic_index.py build --locale jp      # one locale; resumes finished chunks
python scripts/build_semantic_index.py stop --locale jp       # controlled stop of a running build
python scripts/build_semantic_index.py inspect --verify       # manifests + SHA-256 checksums
python scripts/build_semantic_index.py load --locale es --query "zapatillas nike"
python scripts/evaluate_hybrid_retrieval.py                   # validation evaluation -> reports/retrieval/
```

On Windows, set `PYTHONIOENCODING=utf-8` before `load` with a Japanese query. Otherwise
the console's cp1252 encoding cannot print the results.

### Hybrid fusion (RRF)

`RRF(d) = Σ_i w_i / (k + rank_i(d))` over the source lists that contain `d`, with
`hybrid.rrf_k = 60` and all `hybrid.source_weights = 1.0`. Up to four lists of 100
candidates each are used: BM25 and semantic, each for the original Phase 2
`retrieval_query` and, when Phase 2 produced one, the `corrected_query_variant`. Only
ranks are fused, because BM25 scores and cosines are on unrelated scales. Raw scores are
kept as provenance. The top 100 fused candidates are kept (`hybrid.output_depth`). These
settings are the standard defaults, fixed before evaluation and not tuned on validation
results.

### Evaluation results (validation split)

`scripts/evaluate_hybrid_retrieval.py` reads only the Phase 1 **validation** split. The
code refuses `test`, and the official test split was not read. Metrics and the relevance
definition are the same as Phase 3 (relevant = E; graded NDCG gains E 1.0, S 0.1,
C 0.01, I 0.0). Unjudged products count as non-relevant, so absolute values are lower
bounds. This affects dense retrieval most, because it surfaces more products that ESCI
never judged. `bm25` is the unchanged Phase 3 system.

| Locale | Queries | System | NDCG@10 | Recall@10 | Recall@100 | MRR@10 | HitRate@10 |
|---|---|---|---|---|---|---|---|
| us | 7,489 | BM25 | 0.3281 | 0.2611 | 0.5524 | 0.4784 | 0.6986 |
| | | Semantic | 0.3542 | 0.2780 | 0.5987 | 0.5244 | 0.7547 |
| | | **Hybrid RRF** | **0.3801** | **0.3016** | **0.6312** | **0.5456** | **0.7777** |
| es | 1,133 | BM25 | 0.3537 | 0.2609 | 0.5551 | 0.5094 | 0.7343 |
| | | Semantic | 0.3877 | 0.2809 | 0.6016 | 0.5677 | 0.8005 |
| | | **Hybrid RRF** | **0.4163** | **0.3062** | **0.6496** | **0.5889** | **0.8332** |
| jp | 1,345 | BM25 | 0.4141 | 0.3085 | 0.6078 | 0.5579 | 0.7710 |
| | | Semantic | 0.4123 | 0.3022 | 0.6095 | 0.5747 | 0.7866 |
| | | **Hybrid RRF** | **0.4643** | **0.3401** | **0.6597** | **0.6278** | **0.8305** |

Hybrid minus BM25 (paired bootstrap, 1,000 resamples, 95% interval):

| Locale | NDCG@10 | Recall@100 |
|---|---|---|
| us | +0.0520 [+0.0487, +0.0553] | +0.0788 [+0.0749, +0.0828] |
| es | +0.0626 [+0.0523, +0.0724] | +0.0946 [+0.0839, +0.1071] |
| jp | +0.0502 [+0.0403, +0.0584] | +0.0519 [+0.0434, +0.0601] |

What the measurements show:

* Hybrid RRF scores above both single systems on every metric shown, in all three
  locales. None of the intervals above includes zero.
* Semantic-only beats BM25 in us and es. In jp they are indistinguishable (NDCG@10
  difference −0.0018 [−0.0165, +0.0110]). Even so, fusing them gains +0.05 NDCG@10,
  because the two systems find different products: only about 28–29% of their top-100
  lists overlap.
* Semantic search returned results for every query. BM25 returned nothing for 23 us,
  14 es and 3 jp queries.
* Hybrid end-to-end latency, single query, warm indexes, p50 / p95: es 58 / 76 ms,
  jp 77 / 106 ms, **us 671 / 708 ms**. On us, FAISS search alone takes 588 ms p50. The
  `sq_fp16` index decodes vectors at search time. In the batched ablation it took
  96.5 ms per query against 12.2 ms for exact float32 search over the same embeddings,
  with 99.9% top-100 overlap. Index settings were kept as configured. The fp16 index
  trades speed for memory on this machine.
* Ablations (RRF k ∈ {10, 30, 60, 100}, semantic depth ∈ {20, 50, 100, 200}, exact vs
  quantised index) are reported side by side. No setting was selected from them.

Full tables (small-version subset, original vs corrected query, ablations, coverage,
latency, memory) are in
[`reports/retrieval/semantic_report.md`](reports/retrieval/semantic_report.md). Raw
numbers are in [`reports/retrieval/hybrid_evaluation.json`](reports/retrieval/hybrid_evaluation.json).

### Known limitations

Off-the-shelf encoder (no ESCI fine-tuning); passages truncated to 64 tokens, so bullet
points are cut most. us uses quantised search, which is slower on this CPU (see above).
Unjudged products depress the absolute metrics, dense retrieval's most of all. Same filter
limits as Phase 3: no price, category unused, brand filter off by default.

## 12. Development roadmap

| Phase | Scope | Status |
|---|---|---|
| 0 | Project foundation: structure, configuration, logging, seeding, tests | ✅ Complete |
| 1 | Data engineering: profiling, streamed cleaning, leakage-safe query splits, ID-overlap analysis | ✅ Complete |
| 2 | Query understanding: normalisation, typo correction, brand / category / price / attribute extraction | ✅ Complete |
| 3 | BM25 keyword retrieval: locale indexes, query variants, validation evaluation | ✅ Complete |
| 4 | Semantic retrieval (multilingual E5 + FAISS, evaluated per locale) and hybrid RRF fusion with BM25 | ✅ Complete |
| 5 | Learning-to-rank with XGBoost; ranking metrics | ⏳ Planned |
| 6 | Personalisation: simulated user behaviour, behavioural features, cold start | ⏳ Planned |
| 7 | Offline evaluation, A/B simulation, MLflow experiment tracking | ⏳ Planned |
| 8 | FastAPI serving with SQLite / SQLAlchemy persistence | ⏳ Planned |
| 9 | Streamlit monitoring dashboard | ⏳ Planned |
| 10 | Docker and Docker Compose deployment | ⏳ Planned |

## 13. Current implementation status

**Implemented (Phase 0)**

- Package layout under `src/` with one sub-package per pipeline stage.
- YAML configuration with validation, pathlib path resolution and environment overrides (`src/utils/config.py`).
- Structured, timestamped logging with text or JSON output and log rotation (`src/utils/logger.py`).
- Reproducible seeding for `random`, and NumPy / PyTorch when installed (`src/utils/seed.py`).
- Dataset inventory using file metadata only (`src/data/inventory.py`) and `scripts/verify_setup.py`.
- Pytest suite and Ruff linting configuration.

**Implemented (Phase 1 — data engineering)**

- Memory-conscious profiling of all raw files (`src/data/profiling.py`, `scripts/profile_raw_data.py`).
- ESCI cleaning: schema validation, text/HTML normalisation, brand-placeholder detection, `searchable_text` (`src/data/esci.py`, `src/data/text.py`).
- Query-level train/validation/test assignment that preserves the official test split and removes near-duplicate query leakage (`src/data/splits.py`).
- Amazon Electronics metadata cleaning with explicit price-status parsing (`src/data/amazon_metadata.py`, `src/data/prices.py`).
- Empirical ESCI ↔ metadata product-ID overlap analysis; datasets kept separate (`src/data/overlap.py`).
- Atomic Parquet writing with raw-data write protection and output validation (`src/data/parquet_io.py`, `src/data/validation.py`).

**Implemented (Phase 2 — query understanding)**

- `process_query()` / `QueryProcessor` producing a validated Pydantic `StructuredQuery` (`src/query/`).
- Normalisation consistent with Phase 1, script-aware tokenisation, locale-based language resolution.
- Typo correction (English), brand, category (US), price and attribute extraction, all configurable.
- Vocabularies built from processed data and training queries only, cached under `models/query/`.
- Evaluation with controlled cases, silver-standard agreement and coverage (`reports/query/`).

**Implemented (Phase 3 — BM25 keyword retrieval)**

- Locale-specific BM25 indexes over the processed catalogue with chunked builds, atomic publishing, versioned manifests and validated memory-mapped loading (`src/retrieval/`).
- `search_products()` / `BM25SearchEngine` on top of the Phase 2 structured query, with original + corrected query variants and deterministic merging.
- Validation-split evaluation per locale and for the small version (`reports/retrieval/`).

**Implemented (Phase 4 — semantic and hybrid retrieval)**

- Multilingual E5 embeddings (pinned revision, `query:` / `passage:` prefixes, L2-normalised) over the Phase 3 BM25 documents (`src/retrieval/embedding.py`).
- One FAISS index per locale (exact flat for es / jp, fp16 scalar quantisation for us), built with resumable chunked encoding and parallel workers, published atomically with checksummed manifests (`src/retrieval/semantic_index.py`, `scripts/build_semantic_index.py`). All three indexes are built and verified.
- `search_semantic()` and `search_hybrid()`: Reciprocal Rank Fusion of BM25 and semantic lists for the original and corrected query variants, with per-source provenance (`src/retrieval/semantic.py`, `fusion.py`, `hybrid.py`).
- Validation-split comparison of BM25, semantic and hybrid per locale, with bootstrap intervals, ablations and latency (`scripts/evaluate_hybrid_retrieval.py`, `reports/retrieval/semantic_report.md`). Hybrid improves NDCG@10 over BM25 by +0.050 to +0.063 in every locale.

**Not yet implemented**

Learning-to-rank, personalisation, cold-start handling, A/B simulation, MLflow
tracking, the API, the dashboard and Docker packaging. No model has been trained (the
embedding model is used off the shelf).

## License

Code is released under the [MIT License](LICENSE). Datasets are subject to their own licences (see section 6).
