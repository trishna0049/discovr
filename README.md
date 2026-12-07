# DISCOVR

**AI-Powered Personalized Marketplace Discovery & Ranking Engine**

![Python](https://img.shields.io/badge/python-3.12-blue)
![Status](https://img.shields.io/badge/status-Phase%207%3A%20offline%20experiments-blue)
![License](https://img.shields.io/badge/license-MIT-green)

> **Current status:** Phases 0–7 are implemented: foundation, data engineering, rule-based
> query understanding, BM25 retrieval, semantic E5 + FAISS retrieval fused with BM25 by
> Reciprocal Rank Fusion, an XGBoost learning-to-rank stage with personalisation on
> **simulated** users and cold-start fallback, a FastAPI search API, a Streamlit search UI
> and a Docker Compose setup for **local** use (Phase 6), and offline experimentation
> (Phase 7): an **offline** A/B test simulation, the decision A3 metadata ablation and
> local MLflow tracking. The application is not publicly deployed and does not run online
> A/B tests. Rows of "Core ML capabilities" without ✅ are future work. See
> [Phase 7](#11g-phase-7-offline-experimentation-ab-simulation-and-mlflow-tracking) and
> [Implementation status](#13-current-implementation-status).

---

## 1. Overview

DISCovr is an end-to-end machine-learning engineering project that builds a
marketplace search engine of the kind used by e-commerce platforms: it interprets
a shopper's query, retrieves candidate products with both keyword and semantic
search, and re-ranks them with a personalised learning-to-rank model. The project
covers data engineering, modelling, offline evaluation, offline experimentation with
local experiment tracking, and local model serving with a search UI. Production
monitoring, online A/B testing and hosted deployment are not part of it.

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
5. Evaluate offline with standard ranking metrics (NDCG@10, MRR@10, Recall@k, Hit rate@10) and compare systems in an offline A/B simulation.
6. Track the offline experiments in a local MLflow store.
7. Serve the ranking pipeline through a FastAPI service with a Streamlit search UI, packaged with Docker for local use. (A monitoring dashboard is future work.)

## 4. Core ML capabilities

| Stage | Capability | Technique (✅ implemented, otherwise planned) |
|---|---|---|
| Query understanding ✅ | Normalisation, typo correction, brand / category / price / attribute intent | Unicode normalisation, RapidFuzz edit distance, catalogue-derived vocabularies, rules |
| Lexical retrieval ✅ | Exact keyword and attribute matching | BM25 (own NumPy CSR implementation; `rank-bm25` as test reference) |
| Semantic retrieval ✅ | Meaning-based matching across us / es / jp | Multilingual E5 embeddings (`intfloat/multilingual-e5-small`, `query:` / `passage:` prefixes) + FAISS inner-product index per locale (exact flat; fp16 scalar quantisation for us) |
| Hybrid retrieval ✅ | Merge lexical and semantic candidates | Reciprocal Rank Fusion (RRF, k = 60, equal weights) |
| Ranking ✅ | Learn relevance from labelled data | XGBoost `XGBRanker` (`rank:ndcg`) re-ranking the hybrid top 100 |
| Personalisation ✅ (simulated users) | Adapt to user behaviour | User / brand / category affinity features from a synthetic interaction log |
| Cold start ✅ | New users / new products | Non-personalised ranker (then RRF) for users without history; missing (not zero) popularity for new products |
| Evaluation ✅ (offline) | Offline quality measurement | NDCG@10, MRR@10, Recall@10/100, Hit rate@10 with paired bootstrap intervals |
| Experimentation ✅ (offline, local) | Reproducible comparisons | Offline A/B simulation (deterministic assignment of simulated users, unit-level bootstrap), decision A3 metadata ablation, local MLflow tracking (SQLite store) |
| Serving ✅ (local) | Online inference | FastAPI + Uvicorn search API; Streamlit search UI; Docker Compose |
| Monitoring | Operational visibility | Future work (not implemented) |

## 5. Technology stack

| Area | Tools |
|---|---|
| Core | Python 3.12, Pandas, NumPy, PyArrow |
| ML / NLP | RapidFuzz, rank-bm25 (test reference), Sentence Transformers, PyTorch (CPU), FAISS (CPU), XGBoost |
| Experimentation | Custom ranking metrics, paired and unit-level bootstrap, SciPy, MLflow (local SQLite store) |
| Backend | FastAPI, Uvicorn, Pydantic |
| Frontend | Streamlit, httpx |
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

    HR --> CG[Candidate generation<br/>hybrid top 100]
    CG --> LTR[Learning-to-rank<br/>XGBoost models A / B]
    UP[(SIMULATED user<br/>interaction profiles)] --> LTR
    CS[Cold-start<br/>fallbacks] --> LTR
    LTR --> R([Ranked results])

    subgraph APP[Local application]
        direction TB
        API[FastAPI<br/>search API]
        UI[Streamlit<br/>search UI]
        DK[Docker Compose]
    end

    subgraph OFF[Offline evaluation and experiments]
        direction TB
        EV[Validation metrics<br/>NDCG · MRR · Recall · Hit rate]
        AB[Offline A/B simulation<br/>+ metadata ablation]
        ML[(MLflow<br/>local store)]
    end

    UI -- HTTP --> API
    API --> QU
    LTR --> API
    CG -. cached candidates .-> EV
    EV --> AB
    AB -. params · metrics · reports .-> ML
```

*Everything shown is implemented. The application runs locally only. The A/B
simulation is offline: it replays validation queries with simulated users, and no
online test is run. Monitoring, request persistence and hosted deployment are future
work. Detailed flows: [Phase 6](#11f-phase-6-api-user-interface-and-local-deployment)
and [Phase 7](#11g-phase-7-offline-experimentation-ab-simulation-and-mlflow-tracking).*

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
│   └── synthetic/           # SIMULATED users / interactions (Phase 5)
├── src/
│   ├── data/                # Data engineering (inventory.py: file checks)
│   ├── query/               # Query understanding (Phase 2)
│   ├── retrieval/           # BM25 (Phase 3), E5 + FAISS, RRF fusion (Phase 4)
│   ├── personalization/     # Simulated users, interaction profiles (Phase 5)
│   ├── ranking/             # Features, XGBRanker, cold start, evaluation (Phase 5)
│   ├── evaluation/          # Offline A/B simulation, metadata ablation, reports (Phase 7)
│   ├── experiments/         # Local MLflow tracking (Phase 7)
│   ├── api/                 # FastAPI app, schemas, service, HTTP client (Phase 6)
│   └── utils/               # config.py · logger.py · seed.py · memory.py
├── dashboard/
│   └── app.py               # Streamlit search UI (Phase 6)
├── models/                  # Trained models & indexes (git-ignored)
├── notebooks/               # Exploratory analysis
├── reports/                 # Evaluation reports (data, query, retrieval, ranking, experiments)
├── scripts/
│   ├── verify_setup.py      # Environment + dataset verification
│   ├── profile_raw_data.py  # Phase 1 raw-data profiling
│   ├── preprocess_data.py   # Phase 1 preprocessing pipeline
│   ├── build_query_vocabulary.py        # Phase 2 vocabulary cache
│   ├── evaluate_query_understanding.py  # Phase 2 evaluation
│   ├── build_bm25_index.py              # Phase 3 BM25 indexes
│   ├── evaluate_bm25.py                 # Phase 3 evaluation
│   ├── build_semantic_index.py          # Phase 4 E5 + FAISS indexes
│   ├── evaluate_hybrid_retrieval.py     # Phase 4 BM25 vs semantic vs hybrid
│   ├── generate_interactions.py         # Phase 5 training candidates + simulated users
│   ├── train_ranker.py                  # Phase 5 XGBRanker models A and B
│   ├── evaluate_personalized_ranking.py # Phase 5 RRF vs model A vs model B
│   ├── run_ab_simulation.py             # Phase 7 offline A/B simulation
│   └── run_metadata_ablation.py         # Phase 7 decision A3 metadata ablation
├── tests/                   # Pytest suite
├── mlruns/                  # Local MLflow store (Phase 7, git-ignored)
├── logs/                    # Runtime logs (git-ignored)
├── Dockerfile               # api + frontend image targets (Phase 6)
├── docker-compose.yml       # local backend + frontend (Phase 6)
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
pip install -e ".[ml]"          # Phase 5 ranking: xgboost (plus scikit-learn, ...)
pip install -e ".[tracking]"    # Phase 7: mlflow (local experiment tracking)
pip install -e ".[serving]"     # Phase 6: fastapi, uvicorn, httpx (+ sqlalchemy, unused yet)
pip install -e ".[dashboard]"   # Phase 6: streamlit (+ plotly, unused yet)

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
  The [`Dockerfile`](Dockerfile) installs from `https://download.pytorch.org/whl/cpu`
  to keep the image smaller.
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

## 11e. Phase 5 personalisation and learning-to-rank (lean)

An XGBoost `XGBRanker` re-ranks the **unchanged** Phase 4 hybrid candidates. A second
model adds user-preference features built from a **simulated** interaction log. The
Phase 4 RRF order stays available as the baseline and the last fallback.

> **Real vs simulated.** ESCI provides real queries, products and relevance labels, but
> no user histories. Every user, interaction and preference in this phase is
> **synthetic**. It is generated by DISCovr, stored apart from ESCI under
> `data/synthetic/`, and is **not** real customer behaviour.

```python
from src.ranking import PersonalizedRanker
from src.utils.config import get_config

ranker = PersonalizedRanker.load(get_config())
resp = ranker.search("wireless earbuds for running", locale="us", user_id="sim-us-00200")
print(resp.strategy, resp.user_segment, resp.fallback_reason)  # personalized established None
for p in resp.results:
    print(p.rank, p.product_id, p.ranking_score, p.rrf_rank, sorted(p.sources))
```

### Architecture and workflow

```mermaid
flowchart LR
    Q([query, locale, user]) --> P2[Phase 2<br/>StructuredQuery]
    P2 --> H[Phase 4 hybrid<br/>RRF top 100]
    H --> F[Features<br/>query-product + product]
    U[(SIMULATED<br/>interaction profiles)] --> F
    F --> S{user history ≥ 3?}
    S -- yes --> B[Model B<br/>personalised XGBRanker]
    S -- no --> A[Model A<br/>non-personalised XGBRanker]
    A -. no model .-> R[RRF order]
    B --> O([ranked products + provenance])
    A --> O
    R --> O
```

```powershell
python scripts/generate_interactions.py          # training candidates (cached) + simulated users
python scripts/train_ranker.py                   # models A and B -> models/ranking/{base,personalized}
python scripts/evaluate_personalized_ranking.py  # validation evaluation -> reports/ranking/
```

| Module | Responsibility |
|---|---|
| `personalization/simulation.py` | Deterministic simulated users, latent brand preferences, interactions, query → user sessions, simulated preference target |
| `personalization/profiles.py` | User, brand, category and product aggregates from the observable interaction log (never the latent preferences) |
| `ranking/candidates.py` | Stratified query sampling, Phase 4 candidate pools cached in resumable chunks, query / product records, us categories |
| `ranking/features.py` | `RankingFeatureBuilder`: fixed feature order, explicit `NaN` for missing values |
| `ranking/model.py` | `train_ranker()`, query-group construction and checks, checksummed save / load, feature importance |
| `ranking/ranker.py` | `PersonalizedRanker` / `rank_candidates()`: strategy choice, re-ranking, fallback, provenance |
| `ranking/evaluation.py`, `report.py` | Validation metrics, segments, bootstrap intervals, new-product check, latency, Markdown report |

### Data used

| | Size | Source |
|---|---|---|
| Training queries | 3,000: us 1,500, es 750, jp 750 | Fixed-seed sample of the Phase 1 **train** split, stratified by query-length tercile |
| Candidate depth | 100 per query (300,000 training rows) | Phase 4 hybrid RRF output, unchanged; 250-query chunks, resumable |
| Validation queries | **All** 9,967: us 7,489, es 1,133, jp 1,345 | Phase 1 validation split; the official test split is never read |
| Simulated users | 500: us 300, es 100, jp 100 | Generated as 20% cold (no history), 20% sparse (1–4 interactions), 60% established (5+) |
| Simulated interactions | 15,250 (view 6,891 / click 4,243 / wishlist 1,380 / cart 1,551 / purchase 1,185) | Generated with seed 42 |
| Product categories | 26,437 us products with a category path (~2.2% of the us catalogue), out of 28,497 title-consistent matches | Amazon metadata, title-consistent exact-ID matches only (Phase 1 decision A3) |

**Simulation assumptions** (`personalization` in `configs/config.yaml`):

- Each user gets 1–3 latent preferred brands, drawn from the brands of the training
  candidate pool. That pool is retrieval output only: no labels, no validation or test queries.
- A user's preference strength is drawn from U(0.5, 0.9). It is the share of their
  interactions that go to preferred brands; the rest are spread uniformly over the pool.
- The funnel is deeper for preferred brands: purchase is 10% of their interactions,
  against 3% for other brands. Interaction weights are view 1, click 2, wishlist 3,
  cart 4, purchase 5.
- Timestamps are synthetic.
- Each query is paired with one simulated user, deterministically. With probability 0.7
  the user is one whose latent brands appear in the query's top-20 candidates.
- Latent preferences are stored in a separate file and are never used as features.

### Features

| Group | Features |
|---|---|
| Retrieval (query–product) | `rrf_score`, `rrf_rank`, `n_sources`, `bm25_score`, `bm25_rank`, `bm25_score_ratio`, `sem_score`, `sem_rank`, `sem_score_gap` |
| Query–product matches | `brand_match`, `category_match` (us), `attribute_match`, `title_term_overlap`, `query_n_terms` |
| Product | `product_has_brand`, `product_has_category`, `title_n_terms`, `doc_len`, `locale_es`, `locale_jp` |
| User / interaction (**model B only**, simulated) | `user_log_interactions`, `user_conversion_share`, `user_brand_affinity`, `user_top_brand_match`, `user_category_affinity`, `user_product_log_weight`, `product_log_popularity`, `brand_log_popularity` |

Missing values are `NaN`, never 0. A product nobody interacted with has *unknown*
popularity, not zero popularity. There is no price feature, because the catalogue has no price.

### Models

Both models use `XGBRanker(objective="rank:ndcg", ndcg_exp_gain=False)`. The parameters
are fixed a priori (`learning_rate=0.05`, `max_depth=6`, up to 500 trees). Training uses
one query group per query. Groups with no relevant candidate are dropped (145). Early
stopping uses 10% of the **training** queries.

| Model | Features | Training target | Best iteration |
|---|---|---|---|
| A — non-personalised | 20 base features | ESCI gains (E 1.0, S 0.1, C 0.01, I 0.0; unjudged 0) | 44 |
| B — personalised | 20 base + 8 user features | **Simulated preference target**: ESCI gain × 2 when the product's brand is a latent brand of the session's simulated user | 37 |

### Cold start

| Situation | Behaviour |
|---|---|
| New user (no history) or anonymous user | Model A (query–product features only); no preference is invented |
| 1–2 interactions | Model A |
| 3 or more interactions (`personalization.min_history_interactions`) | Model B |
| No model available, or scoring fails | Phase 4 RRF order (`strategy = "hybrid_rrf"` with a reason) |
| New product (no interactions) | Keeps its retrieval and content features; popularity is `NaN`, not 0 |

**Two different "sparse" thresholds.** The policy depends only on the interaction count
(3 or more → model B). The *segment labels* come from the simulator, which generated
"sparse" users with 1–4 interactions. So a user with 3 or 4 interactions is labelled
`sparse` (in the reports, `/users` and the API's `user.segment`) but is ranked by model
B: 51 of the 100 simulated sparse users (us 31, es 10, jp 10). The per-segment tables use
the labels; `personalised_policy_queries` counts the sessions that used model B.

### Results (validation, identical candidate sets, real ESCI labels)

| Locale | System | NDCG@10 | MRR@10 | Recall@10 | Hit rate@10 |
|---|---|---|---|---|---|
| us | Phase 4 hybrid RRF | 0.3801 | 0.5457 | 0.3016 | 0.7777 |
| | Model A (non-personalised) | **0.3973** | 0.5594 | **0.3170** | **0.7910** |
| | Model B (personalised policy) | 0.3972 | **0.5598** | 0.3168 | 0.7898 |
| es | Phase 4 hybrid RRF | 0.4163 | 0.5889 | 0.3062 | 0.8332 |
| | Model A | **0.4438** | **0.6217** | **0.3264** | **0.8561** |
| | Model B | 0.4420 | 0.6187 | 0.3251 | 0.8526 |
| jp | Phase 4 hybrid RRF | 0.4643 | 0.6278 | 0.3401 | 0.8305 |
| | Model A | 0.4770 | 0.6320 | 0.3501 | **0.8379** |
| | Model B | **0.4775** | **0.6346** | **0.3508** | **0.8379** |

NDCG@10 differences (paired bootstrap, 95% interval):

| Locale | Model A − RRF | Model B − Model A (real labels) | Model B − Model A (simulated target) |
|---|---|---|---|
| us | +0.0172 [+0.0152, +0.0192] | −0.0000 [−0.0007, +0.0006] | −0.0000 [−0.0007, +0.0006] |
| es | +0.0274 [+0.0221, +0.0329] | −0.0018 [−0.0037, +0.0001] | −0.0017 [−0.0036, +0.0002] |
| jp | +0.0127 [+0.0090, +0.0166] | +0.0005 [−0.0012, +0.0021] | +0.0006 [−0.0010, +0.0023] |

**Where learning-to-rank helps.** Model A beats the Phase 4 RRF order in every locale,
on all four metrics. None of the NDCG@10 intervals includes zero. It mostly learns
how to weight the RRF score, query–title term overlap and the cosine gap. Users of
every history segment benefit equally, because model A ignores users.

**Where personalisation does not (yet) help.** Model B is statistically
indistinguishable from model A, on the real labels and also on the simulated target.
The simulated preference signal turned out to be very sparse:

- Only 3.9% of us validation queries (292 of 7,489), and about 4–5% in es and jp, have a
  relevant candidate from the session user's latent brands.
- 500 users with roughly 1,000 latent brands, out of about 87,000 brands in the pools,
  rarely overlap with a query's candidates.
- All user features together carry about 1% of model B's total gain.

The simulation was not re-tuned to make model B win. On real ESCI labels, which are
query-level and not user-level, personalisation is not expected to help.

Re-ranking adds about 25 ms (model A) or 30 ms (model B) at p50 per query, for 100
candidates on CPU. Per-segment results, the new-product check and latency are in
[`reports/ranking/personalization_report.md`](reports/ranking/personalization_report.md),
and raw numbers in [`reports/ranking/ranking_evaluation.json`](reports/ranking/ranking_evaluation.json).

### Known limitations

- Users, interactions and the preference target are simulated. Real-user
  personalisation performance is unknown, and the simulated preference signal is too
  sparse to move the metrics.
- ESCI labels are not user-specific.
- Unjudged candidates count as non-relevant, in training and in evaluation, so all
  values are lower bounds.
- Categories cover about 2.2% of us products (26,437) and no es or jp products. Both models
  use the Amazon-metadata category features (`category_match`, `product_has_category`;
  model B also `user_category_affinity`). `product_has_category` plays the role of the
  `has_amazon_metadata` indicator.
- **Metadata setting (Phase 1 decision A3).** Metadata enrichment stays **off by
  default** for the project (`experiments.metadata_enrichment.enabled: false`). The
  Phase 5 ranking experiment opts in explicitly with
  `ranking.use_metadata_categories: true`, and its models and results were produced
  that way. `null` means "follow the project default". The `allowed_locales` and
  `require_title_consistent` rules always apply.
  - Saved models record the setting they were trained with. Models trained before the
    setting existed always used the categories.
  - A model whose setting differs from the current config is never scored.
    `PersonalizedRanker` drops it with a warning and a `fallback_reason`, and
    `scripts/evaluate_personalized_ranking.py` stops with an error.
  - Turning categories off therefore needs retraining and a rebuild of the candidate
    cache (its manifest pins the number of category products).
- **The Phase 1 decision A3 metadata ablation** was deferred here and has been run in
  [Phase 7](#11g-phase-7-offline-experimentation-ab-simulation-and-mlflow-tracking): a
  ranking benefit of the sparse category features is not robustly established
  (differences are within training-seed variation).
- **Training variance.** Phase 7 retrained the models with five more seeds (same data
  and parameters). Model A's NDCG@10 then varies by about 0.008. The model reported above
  (seed 42) sits near the low end of that range, so its gain over RRF is not an
  optimistic draw. The paired intervals above cover query sampling, not this variance.
- One model serves all locales, with locale indicators as features. Training uses a
  3,000-query sample.

## 11f. Phase 6 API, user interface and local deployment

Phase 6 connects the existing pipeline to a small application. It adds **no new search
or ranking logic**: the API calls the Phase 2 `process_query()` and the Phase 5
`PersonalizedRanker`, which runs the Phase 4 hybrid retrieval and the XGBoost models.
Everything runs **locally** (virtual environment or Docker Compose). Nothing is
publicly deployed.

### Architecture and request flow

```mermaid
flowchart LR
    UI[Streamlit UI<br/>dashboard/app.py] -- HTTP JSON --> API[FastAPI<br/>src/api]
    API --> QP["process_query()<br/>Phase 2"]
    QP --> PR["PersonalizedRanker.search()<br/>Phase 5"]
    PR --> HY[Hybrid retrieval<br/>BM25 + E5/FAISS + RRF, Phase 4]
    HY --> PR
    PR --> ST{Strategy}
    ST -->|>= 3 interactions| B[Model B<br/>personalised]
    ST -->|anonymous / cold / sparse| A[Model A<br/>non-personalised]
    ST -->|no model, or scoring error| R[Hybrid RRF order]
    B & A & R --> API
```

1. `POST /search` validates the request (query, `us`/`es`/`jp` locale, optional simulated user id).
2. The service resolves the user. An unknown id, or a simulated user of another locale, is searched anonymously and the response says why.
3. `process_query()` builds the `StructuredQuery`: normalised query, typo-corrected variant, brand, category and price.
4. `PersonalizedRanker.search()` retrieves the hybrid top 100 (BM25 and semantic lists for the original and corrected variants, fused with RRF). It then picks the ranking strategy and re-ranks.
5. The API returns the top 10 with scores, retrieval provenance, the ranking method, any fallback reason and timings.

| Module | Role |
|---|---|
| `src/api/main.py` | Application factory, startup (lifespan) loading, error handlers, `python -m src.api.main` |
| `src/api/routes.py` | `GET /health`, `GET /users`, `POST /search` |
| `src/api/dependencies.py` | `SearchService`: loads components once, records their verified state, wraps the pipeline |
| `src/api/schemas.py` | Pydantic request / response models |
| `src/api/client.py` | Small `httpx` client used by the UI (no FastAPI / ML imports) |
| `dashboard/app.py` | Streamlit search UI |

**Loading.** Everything is loaded once at startup, before the server accepts requests:
- the cached query vocabulary;
- the E5 encoder;
- the BM25 and FAISS indexes of every locale in `api.preload_locales`;
- both XGBoost models;
- the simulated users and interactions;
- the us category lookup.

This takes about 35 s on the development laptop. Each preloaded locale then runs one warm-up search through the whole pipeline. Nothing is ever built or trained at startup: the vocabulary build is disabled for serving, and a missing or corrupted artefact is *reported* by `/health`, never replaced. With all three locales the API process uses about **4 GB of RAM**. Set `DISCOVR_API_PRELOAD_LOCALES=us` to preload fewer locales; the others then load on their first request. Requests are served one at a time (a lock around the pipeline), which is enough for a local demo.

### Endpoints

| Endpoint | Description |
|---|---|
| `GET /health` | Status of each component and locale, as verified while loading (`ok` / `degraded` / `unavailable` / `not_loaded`). Overall `ok`, or `degraded` when a fallback is in use (HTTP 200); `unavailable` when nothing can search (HTTP 503). |
| `GET /users?locale=us` | Selectable simulated users: id, locale, segment, observable interaction count and whether they qualify for personalisation. Latent (ground-truth) preferences are never exposed. |
| `POST /search` | The search. `422` for invalid input (empty or over 200 characters, unknown locale, malformed user id, extra fields); `503` if the locale or the query processor is unavailable; `500` with a generic message for unexpected errors (details only in the server log). |
| `GET /docs` | Interactive OpenAPI documentation (FastAPI). |

### Example request and response

```powershell
curl.exe -s -X POST http://127.0.0.1:8000/search -H "Content-Type: application/json" `
  -d '{\"query\": \"wireless earbuds\", \"locale\": \"us\", \"user_id\": \"sim-us-00299\"}'
```

Real response from the local API (abbreviated to 1 of the 10 results):

```json
{
  "query": {
    "original_query": "wireless earbuds",
    "normalised_query": "wireless earbuds",
    "retrieval_query": "wireless earbuds",
    "corrected_query_variant": null,
    "corrections": [],
    "language": "en",
    "brand": null,
    "category": "Earbud Headphones",
    "price_filter": null
  },
  "locale": "us",
  "user": {"requested_user_id": "sim-us-00299", "recognised": true, "user_locale": "us",
           "segment": "established", "history_interactions": 70},
  "candidates_retrieved": 100,
  "ranking_method": "personalized",
  "personalization_applied": true,
  "fallback_reason": null,
  "results": [
    {
      "rank": 1,
      "product_id": "B087243CPK",
      "title": "Wireless Earbuds for iPhone Android Bluetooth 5.0 Earbuds wi...",
      "brand": "EARTEANA",
      "score": 0.43463,
      "score_type": "xgboost",
      "rrf_rank": 1,
      "rrf_score": 0.0267094,
      "retrieval_sources": {
        "bm25_original": {"rank": 18, "score": 18.207547},
        "semantic_original": {"rank": 12, "score": 0.906307}
      }
    }
  ],
  "timing_ms": {"query_processing": 0.922, "retrieval": 1358.897, "ranking": 350.634,
                "lookup": 50.583, "total": 1761.449},
  "processing_time_ms": 1761.449,
  "notice": "User IDs, interaction histories and personalisation refer to SIMULATED users (Phase 5); they are not real customer behaviour."
}
```

Each result's fields:
- **Product fields** come from the processed ESCI catalogue: id, title and brand.
- **`score`** is the final ranking score. It is the XGBoost score, or the RRF score when the hybrid order is used; `score_type` says which.
- **`rrf_rank`** is the product's position in the Phase 4 hybrid order.
- **`retrieval_sources`** gives the rank and raw score in each BM25 / semantic list.
- **No price, image or URL:** the catalogue has none. A price phrase in a query (e.g. `laptop under $500`) is reported in `query.price_filter` with `"applied": false`.

Typical latency on the development laptop (CPU) is about 0.1 to 0.4 s for es / jp and 0.7 to 1.8 s for us. Most of the us time is the FAISS search over the fp16-quantised us index, which decodes vectors at search time. In a 10-query check, median FAISS search took about 780 ms against about 27 ms for BM25 and 21 ms for query encoding (Phase 4 measured 588 ms against 23 ms).

### Supported locales

| Locale | UI label | Query language | Typo correction | Category extraction |
|---|---|---|---|---|
| `us` | English (US) | en | yes | yes (Amazon Electronics categories) |
| `es` | Spanish (ES) | es | no | no |
| `jp` | Japanese (JP) | ja | no | no |

These capabilities are those of Phase 2 (`query.locales` in the config).

### Personalisation and cold start

The strategy is chosen by the unchanged Phase 5 `PersonalizedRanker`. The API adds only the user-id rules (rows 5 and 6 below).

| Situation | Ranking used | `fallback_reason` (example) |
|---|---|---|
| Simulated user of the request's locale with ≥ 3 interactions (`personalization.min_history_interactions`) | Model B (personalised) | none |
| Anonymous request (no user id) | Model A (non-personalised) | `anonymous user (no history)` |
| Simulated user with no interactions (cold) | Model A | `cold-start user (no history)` |
| Simulated user with 1–2 interactions | Model A | `sparse history (2 < 3 interactions)` |
| Id that is not a simulated user | Model A, as anonymous | `user_id 'x' is not a known simulated user, so the search ran anonymously; ...` |
| Simulated user of another locale | Model A, as anonymous | `sim-us-00299 is a simulated us user; personalisation is only used in the user's own locale, ...` |
| A model file missing or corrupted | The next fallback (B → A → RRF) | e.g. `...; no ranking model available` |
| Model scoring fails at request time | Hybrid RRF order | `ranking error: <ExceptionType>` |

- **Segment label vs policy:** `user.segment` is the simulator's label. A user labelled `sparse` with 3 or 4 interactions gets model B (see [cold start](#cold-start)).
- **Read-only data:** searches never write interactions. The simulated data under `data/synthetic/` is only read.
- **Simulated users only:** every user id refers to a *simulated* user.
- **No claim of better relevance:** in the Phase 5 evaluation, model B and model A were broadly comparable overall (no detectable NDCG@10 difference in any locale). The application shows personalisation working mechanically. It does not claim that personalisation improves real-world relevance.

### Running locally (virtual environment)

Prerequisites:
- the Phase 1–5 artefacts: the query vocabulary under `models/query/`, the BM25 and FAISS indexes under `models/bm25/` and `models/semantic/`, the E5 model in `models/embeddings/`, the ranking models under `models/ranking/`, and the simulated data under `data/synthetic/interactions/`;
- the Phase 1 processed files under `data/processed/`, which the indexes check by size and modification time;
- about 4 GB of free RAM.

```powershell
.\.venv\Scripts\Activate.ps1
pip install -e ".[data,query,semantic,ml,serving,dashboard]"

# Terminal 1 - backend (host / port from configs/config.yaml -> api)
python -m src.api.main            # or: uvicorn src.api.main:app --port 8000
# wait for "Application startup complete", then check:
curl.exe http://127.0.0.1:8000/health

# Terminal 2 - frontend
streamlit run dashboard/app.py    # opens http://localhost:8501
```

The UI calls `http://127.0.0.1:8000` by default. Set `DISCOVR_API_URL` to use another backend.

### Running with Docker

Requires Docker Desktop with about 6 GB of memory available to its VM.

```powershell
docker compose up --build         # first build downloads PyTorch CPU etc. (10-20 minutes)
# the API loads for about 45 s; the UI starts once its health check passes
# UI:  http://localhost:8501      API: http://localhost:8000/docs
docker compose down
```

- **`Dockerfile` targets:** `api` (Python 3.12 slim with CPU PyTorch, FAISS, XGBoost and FastAPI) and `frontend` (Streamlit and httpx only).
- **Read-only mounts:** `docker-compose.yml` bind-mounts `models/`, `data/processed/` and `data/synthetic/` read-only, so the containers cannot change them. `data/processed` is mounted only because the saved indexes check the size and modification time of the files they were built from; their contents are not read.
- **No downloads at run time:** the E5 model is used from the mounted cache (`HF_HUB_OFFLINE=1`).
- **Startup order:** the frontend waits until the API health check passes (`GET /health` → HTTP 200). Both ports bind to `127.0.0.1` only.
- **Fewer locales:** `$env:DISCOVR_API_PRELOAD_LOCALES = "us"; docker compose up` preloads only us.

### Tests

`tests/test_api.py`, `tests/test_frontend.py` and `tests/api_fixtures.py` cover:
- health states;
- valid searches in every locale;
- the response schema;
- validation errors;
- anonymous, established, sparse, cold, unknown and other-locale users;
- missing or corrupted models and scoring failures (fallback to hybrid RRF);
- an unavailable locale index, lazy locale loading and missing simulated users;
- empty results and hidden internal errors;
- the UI (rendering, user selection, empty state, unreachable backend).

The unit tests use a fake ranker. The integration tests run the real Phase 4/5 code over tiny temporary indexes with a hashing encoder and toy models, so no large index or model is loaded.

### Known limitations

- **Personalisation:** simulated users only. Personalisation is not shown to improve real relevance (see Phase 5).
- **Catalogue fields:** no prices, images or product URLs exist in the catalogue, so none are shown. Price expressions are parsed but not applied.
- **Concurrency:** requests are processed one at a time. This is a local demo service, not tuned for concurrency or throughput.
- **Startup:** about 35 s and about 4 GB of RAM with all locales preloaded.
- **Health:** `/health` reflects what was verified at startup (and at lazy locale loads). It is not continuous monitoring.
- **Typo correction:** inherits the Phase 2 limits, e.g. `wireles mouse` is not corrected, while `wireless keybaord` is.
- **Not implemented:** no authentication, persistence, request logging dashboard or hosted deployment. These are future possibilities, not features of this phase.

## 11g. Phase 7 offline experimentation, A/B simulation and MLflow tracking

Phase 7 adds offline experimentation around the existing systems. It adds **no new
ranking algorithm**: the compared systems are the Phase 4 hybrid RRF order, model A and
the model B policy. They are scored on the **cached** Phase 5 candidate sets (no
retrieval, no index rebuild), with the saved models. The official test split is never
read, and no interaction is generated.

> **Offline only.** The A/B simulation replays historical validation queries with
> SIMULATED users. It is **not** an online A/B test: no user saw any ranking, no
> behaviour was observed, and the results establish no real-world causal effect. DISCOVR
> does not support production A/B testing.

Three kinds of result are always kept apart:
1. **Real ESCI relevance evaluation**: human, query-level judgements.
2. **SIMULATED preference evaluation**: recovery of a signal DISCOVR generated itself.
3. **Offline assignment simulation**: how arms would be split and compared in an A/B test.

```mermaid
flowchart LR
    C[(Cached Phase 5<br/>validation candidates)] --> S[score_systems<br/>RRF · model A · model B policy]
    M[(Saved Phase 5 models)] --> S
    S --> Q[Per-query metrics<br/>real ESCI · SIMULATED target]
    Q --> AB[A/B simulation<br/>assign users -> arms<br/>between-arm + paired CIs]
    T[(Cached training<br/>candidates)] --> AL[Metadata ablation<br/>categories on / off<br/>retrain · evaluate · seeds]
    AB --> R[reports/experiments/]
    AL --> R
    AB -. params · metrics · artefacts .-> F[(MLflow<br/>mlruns/mlflow.db)]
    AL -.-> F
```

| Module | Role |
|---|---|
| `src/evaluation/ab_simulation.py` | Assignment (hash of experiment, seed and unit), allocation check, per-arm metrics, unit-level (cluster) bootstrap, paired reference |
| `src/evaluation/metadata_ablation.py` | Category masking, coverage, retraining per configuration, paired comparison, seed-replicate summary |
| `src/evaluation/inputs.py` | Cache-only loading of candidates, labels, sessions and the simulated log |
| `src/evaluation/report.py` | Markdown reports |
| `src/experiments/tracking.py` | Local MLflow wrapper (runs, parameters, metrics, artefacts, failures, reproducibility tags) |
| `src/ranking/evaluation.py`, `datasets.py`, `candidates.py` | Reused Phase 5 code. Scoring, per-query metrics and training data were factored into functions; Phase 5 results are reproduced exactly (below). Adds a cache-only candidate loader. |

### Offline A/B simulation

- **Sessions:** each validation query is a session of the simulated user Phase 5 paired
  it with (deterministic).
- **Assignment:** the unit is the simulated user by default (`unit: user`), so all of a
  user's sessions are in the same arm; `unit: session` assigns each session on its own.
  A unit's arm is `sha256(experiment | seed | unit id)` mapped onto the traffic shares.
  The same unit always gets the same arm, independent of order, and adding units never
  moves existing ones.
- **Allocation:** configurable weights per experiment (normalised), two or more arms, one
  control. A chi-square sample-ratio check compares observed and configured unit shares.
  The assignment is saved to `reports/experiments/ab_assignment.csv`.
- **Measurement:** each arm is measured only on its own sessions: NDCG@10, Recall@10,
  MRR@10, Hit rate@10 and Recall@100, per locale and pooled, on both label sets.
- **Intervals:** arm differences get a 95% bootstrap interval that resamples users within
  each arm, because sessions of one user are correlated. The **paired reference** scores
  both systems on every session, which is only possible offline. It reproduces the
  Phase 5 comparison.
- **Built-in A/A check:** all arms re-rank the same 100 candidates, so Recall@100 is
  identical for every arm on a given query. A between-arm Recall@100 difference is
  therefore pure assignment noise.

Results for `rrf-vs-xgb-base` (50/50, NDCG@10, real ESCI labels, model A − RRF):

| Scope | Users per arm | Simulated A/B [95% CI] | Paired reference [95% CI] | A/A check: Recall@100 difference |
|---|---|---|---|---|
| us | 150 / 150 | +0.0106 [−0.0061, +0.0279] | +0.0172 [+0.0152, +0.0192] | −0.0018 [−0.0175, +0.0154] |
| es | 49 / 51 | +0.0528 [+0.0147, +0.0909] | +0.0274 [+0.0221, +0.0329] | **+0.0388 [+0.0043, +0.0746]** |
| jp | 48 / 52 | +0.0420 [+0.0041, +0.0803] | +0.0127 [+0.0090, +0.0166] | **+0.0428 [+0.0087, +0.0787]** |
| pooled | 247 / 253 | +0.0199 [+0.0056, +0.0355] | +0.0177 [+0.0160, +0.0194] | +0.0089 [−0.0046, +0.0243] |

What the simulation shows:
- **Wider intervals.** With 100–300 simulated users per locale, between-arm intervals are
  several times wider than the paired ones (about 9× pooled).
- **us misses the effect.** The us A/B interval includes zero, although the paired
  comparison detects model A's gain clearly.
- **es and jp are inflated by imbalance.** Their A/B estimates exclude zero but are
  inflated, and the A/A check fails there.
  - **The arms got different queries.** The model A arm received, by chance, sessions
    whose cached candidate pools already held a larger share of their Exact-labelled
    products (Recall@100 es 0.670 vs 0.631, jp 0.681 vs 0.638).
  - **Retrieval did not change.** The candidates are the same for every arm, and the
    same sessions give the same Recall@100 under the RRF order.
  - **The assignment itself is fine.** The user counts match the 50/50 allocation
    (sample-ratio p = 0.84 es, 0.69 jp).
  - **Some failures are expected.** A 95% A/A interval excludes zero by chance in about
    1 of 20 checks. Across both experiments, 2 of the 12 A/A checks failed, both in
    this experiment.
- **Three-arm experiment.** Pooled, model A − RRF is +0.0095 [−0.0067, +0.0267] and the
  model B policy − RRF is +0.0214 [+0.0033, +0.0410]. The paired references are +0.0177
  and +0.0176. In jp, the model A arm's point estimate even has the wrong sign (−0.0339,
  interval includes zero; paired +0.0127).
- **Takeaway.** Offline, the paired comparison is the right instrument. The simulation
  demonstrates the experiment mechanics and how noisy a small traffic-split test is.

### Metadata ablation (Phase 1 decision A3)

- **Configurations:**
  - `categories_on` is the Phase 5 setting.
  - `categories_off` uses the same cached candidates with every category path removed in
    memory. `product_has_category` = 0 for every product: an *availability* indicator,
    meaning no metadata, not "no category". `category_match` and `user_category_affinity`
    stay missing (NaN). No product, candidate or query is dropped, and the feature list
    is unchanged.
- **Training and evaluation:** both models are retrained per configuration on the same
  3,000 training queries with the same parameters and seed. They are evaluated on all
  9,967 validation queries with paired bootstrap intervals.
- **Fixed across configurations and seeds:** training and validation queries, candidate
  sets, labels, query → simulated-user sessions, feature definitions and column order,
  and XGBoost parameters. Every non-category feature value is identical between the two
  configurations.
- **What a replicate seed changes:** only XGBoost's `random_state` (row and column
  subsampling at 0.8) and which 286 of the 2,855 usable training queries are held out
  for early stopping. Another seed's hold-out overlaps seed 42's in only 25–34 queries.
- **Reproducibility:** retraining `categories_on` reproduces the Phase 5 models bit for
  bit (identical checksums).
- **Coverage:** us only. 26,437 catalogue products have a category path; 2.5% of us
  validation candidate rows; 1,331 of 7,489 us validation queries have a query category.
  es and jp have none.

| Pooled, NDCG@10, real ESCI labels | Model A: on − off | Model B policy: on − off |
|---|---|---|
| Seed 42 (primary) | −0.0076 [−0.0088, −0.0063] | −0.0038 [−0.0047, −0.0028] |
| 6 training seeds: range (mean) | −0.0076 to +0.0014 (−0.0026) | −0.0037 to +0.0042 (+0.0009) |
| Mean over seeds: us vs es / jp | −0.0025 vs −0.0029 / −0.0033 | +0.0012 vs −0.0003 / +0.0003 |

Conclusion: **a ranking benefit of the sparse category features is not robustly
established.** This does not show that they have zero value.
- **Seed 42 reflects training sensitivity.** Its significant negative differences
  appear just as strongly in es and jp, which have no category data.
  - **Why es and jp move too.** One XGBoost model scores all three locales, so masking
    the us category values changes the shared trees for every locale. The category
    columns stay in the feature list but become constant (`product_has_category`) or
    missing.
  - **How small changes grow.** Masking alters a few split choices; boosting compounds
    them, and early stopping on a flat validation curve then picks a very different
    iteration (base model: 249 off vs 44 on).
  - **Instability within one configuration.** Best iterations also vary widely across
    seeds within a configuration (on: 37–238 for the two models).
- **The sign depends on the seed.** Over six training seeds, the on − off difference
  changes sign.
- **No us-specific effect.** The us difference, where categories can act, is no larger
  than the es/jp difference, where they cannot.
- **Detection limit.** An effect smaller than the seed-to-seed variation (about 0.008
  NDCG@10 for model A) cannot be resolved with this design. The category features carry
  about 0.025% of the models' gain.
- **Scope of the conclusion.** It concerns this coverage (about 2% of us products) and
  these three features, not richer category data.

### MLflow tracking (local)

- **Store:** the SQLite file `mlruns/mlflow.db`, with artefacts in `mlruns/artifacts/`
  (both git-ignored). There is no server. MLflow 3 refuses its old plain-directory
  store by default, hence SQLite. `MLFLOW_TRACKING_URI` overrides the store, and
  `mlflow.enabled` / `--no-mlflow` turn tracking off.
- **Experiments:** `discovr-ab-simulation` and `discovr-metadata-ablation`. Each has one
  parent run per execution, with child runs per experiment or configuration.
- **Parameters:** split, locales, seeds, assignment unit and allocation, category
  setting, query counts, candidate depth, XGBoost parameters and model checksums.
- **Metrics:** per scope and label set, e.g. `us.esci.arm.xgb_base.ndcg_at_10` and
  between-arm or paired differences with interval bounds.
- **Artefacts:** the JSON and Markdown reports, the assignment CSV and the resolved
  experiment configuration.
- **Tags:** git commit and local-change flag, config hash, package versions.
- **Failures:** a failing run ends as `FAILED`, with the error type.
- **Never logged:** datasets, interaction logs, models and indexes.

### Running, inspecting and reproducing

```powershell
pip install -e ".[data,query,semantic,ml,tracking]"
python scripts/run_ab_simulation.py          # ~1 min -> reports/experiments/ab_simulation*.{json,md}, ab_assignment.csv
python scripts/run_ab_simulation.py --experiment rrf-vs-xgb-base --locale es --no-mlflow
python scripts/run_metadata_ablation.py      # ~9 min (6 seeds x 2 configurations) -> metadata_ablation*.{json,md}
mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db   # http://127.0.0.1:5000, local only
```

- **Prerequisites:** the Phase 5 artefacts (cached candidates in
  `models/ranking/candidates/`, the saved models, `data/synthetic/interactions/`) and the
  Phase 1 processed files. The scripts never retrieve or rebuild: a missing or stale
  cache raises an error naming the Phase 5 script to run.
- **Determinism:** runs are deterministic. Repeating a run with the same configuration
  gives identical results apart from timestamps and runtimes.
- **Ablation models:** saved to `models/experiments/metadata_ablation/`. The Phase 5
  models and reports are never touched.
- **Configuration:** `experiments.reports_subdir`, `models_subdir`,
  `bootstrap_resamples`, `experiments.ab_simulation` (seed, unit, experiments with
  control and allocation), `experiments.metadata_ablation.replicate_seeds`, and the
  `mlflow` section. Invalid settings, such as an unknown variant, fewer than two arms, a
  non-positive weight or a control outside the arms, raise `ConfigError`.

### Known limitations

- **Not an online test:** no exposure, behaviour, novelty or position effects.
  Historical labels stand in for online outcomes.
- **Simulated users:** few of them (300 / 100 / 100 per locale), all simulated, so
  user-level arms are small and real-user effects are unknown.
- **One assignment seed** is reported. Another seed gives a different split; the
  between-arm intervals describe that variability.
- **No advanced test methods:** no sequential testing, power analysis or
  multiple-comparison correction.
- **What the intervals cover:** the bootstrap intervals cover query or user sampling, not
  model-training variance. The ablation's seed replicates (6 seeds) measure the latter
  only roughly.
- **Not built in this phase:** online experimentation, an experiment-assignment
  service, monitoring and request logging remain future work.

## 12. Development roadmap

| Phase | Scope | Status |
|---|---|---|
| 0 | Project foundation: structure, configuration, logging, seeding, tests | ✅ Complete |
| 1 | Data engineering: profiling, streamed cleaning, leakage-safe query splits, ID-overlap analysis | ✅ Complete |
| 2 | Query understanding: normalisation, typo correction, brand / category / price / attribute extraction | ✅ Complete |
| 3 | BM25 keyword retrieval: locale indexes, query variants, validation evaluation | ✅ Complete |
| 4 | Semantic retrieval (multilingual E5 + FAISS, evaluated per locale) and hybrid RRF fusion with BM25 | ✅ Complete |
| 5 | Personalisation and learning-to-rank (lean): simulated users and interactions, user / product / query-product features, XGBRanker A and B, cold start, validation evaluation | ✅ Complete |
| 6 | Application integration: FastAPI search API, Streamlit search UI, Docker Compose for local use (personalisation itself was folded into Phase 5) | ✅ Complete (local only) |
| 7 | Offline experimentation: offline A/B simulation, Phase 1 A3 metadata ablation, local MLflow tracking | ✅ Complete (offline, local) |
| 8 | Request persistence and a monitoring dashboard | ⏳ Possible future work |
| — | Online A/B testing, hosted / cloud deployment | Possible future work; not planned in detail |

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

**Implemented (Phase 5 — personalisation and learning-to-rank, lean)**

- SIMULATED users (500) and interactions (15,250), deterministic and stored apart from ESCI under `data/synthetic/` (`src/personalization/simulation.py`, `scripts/generate_interactions.py`).
- User / brand / category profiles from the observable interaction log (`src/personalization/profiles.py`).
- Candidate pools from the unchanged Phase 4 hybrid top 100, stratified training subset (3,000 queries), resumable chunk cache (`src/ranking/candidates.py`).
- Feature builder with explicit missing values (`src/ranking/features.py`); XGBRanker training with query groups, early stopping on training queries and checksummed save / load (`src/ranking/model.py`).
- `PersonalizedRanker` with cold-start fallback (personalised → non-personalised → RRF) and full retrieval provenance (`src/ranking/ranker.py`).
- Full-validation comparison of RRF, model A and model B per locale and user segment (`scripts/evaluate_personalized_ranking.py`, `reports/ranking/`). Model A improves NDCG@10 over RRF by +0.013 to +0.027; model B shows no detectable difference from model A.

**Implemented (Phase 6 — API, user interface and local deployment)**

- FastAPI application with `GET /health`, `GET /users` and `POST /search` over the existing `process_query()` and `PersonalizedRanker`; components loaded once at startup and their verified state reported by `/health` (`src/api/`).
- Application rules for user ids: unknown ids and users of another locale are searched anonymously with an explanation; requests never write interactions.
- Streamlit search UI with locale and simulated-user selection, search summary, ranked results, empty and error states (`dashboard/app.py`).
- `Dockerfile` (api and frontend targets) and `docker-compose.yml` with read-only artefact mounts and a health check, for local use.

**Implemented (Phase 7 — offline experimentation)**

- Offline A/B test simulation over the existing ranking systems: deterministic, order-independent assignment of simulated users (or sessions) to arms with configurable allocation; sample-ratio check; per-arm metrics with user-level bootstrap intervals next to the paired reference; built-in A/A check (`src/evaluation/ab_simulation.py`, `scripts/run_ab_simulation.py`).
- Phase 1 decision A3 metadata ablation: categories on vs off with identical data, retraining and paired evaluation, coverage analysis and a training-seed robustness check (`src/evaluation/metadata_ablation.py`, `scripts/run_metadata_ablation.py`).
- Local MLflow tracking with a SQLite store (`src/experiments/tracking.py`); reports in `reports/experiments/`.
- Cache-only candidate loading and Phase 5 scoring / training code factored into reusable functions, with the Phase 5 results reproduced exactly.

**Not implemented**

Online A/B testing, request persistence, a monitoring dashboard and any hosted
deployment. Real-user personalisation is untested: all users and interactions are
simulated.

## License

Code is released under the [MIT License](LICENSE). Datasets are subject to their own licences (see section 6).
