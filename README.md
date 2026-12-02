# DISCOVR

**AI-Powered Personalized Marketplace Discovery & Ranking Engine**

![Python](https://img.shields.io/badge/python-3.12-blue)
![Status](https://img.shields.io/badge/status-Phase%200%3A%20foundation-orange)
![License](https://img.shields.io/badge/license-MIT-green)

> **Current status:** Phase 0 (project foundation) is complete. **No machine-learning
> model, retrieval method or API has been implemented yet.** Everything under
> "Core ML capabilities" describes the planned system. See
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

## 4. Core ML capabilities (planned)

| Stage | Capability | Planned technique |
|---|---|---|
| Query understanding | Normalisation, spelling tolerance, intent signals | Text normalisation, RapidFuzz fuzzy matching |
| Lexical retrieval | Exact keyword and attribute matching | BM25 (`rank-bm25`) |
| Semantic retrieval | Meaning-based matching across us / es / jp | Multilingual E5 embeddings (`intfloat/multilingual-e5-small`, `query:` / `passage:` prefixes) + FAISS ANN index |
| Hybrid retrieval | Merge lexical and semantic candidates | Reciprocal Rank Fusion (RRF) |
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

*All components in this diagram are planned; none are implemented yet.*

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
│   ├── query/               # Query understanding            (planned)
│   ├── retrieval/           # BM25, dense, FAISS, fusion     (planned)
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
│   └── verify_setup.py      # Environment + dataset verification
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
pip install -e ".[ml]"          # retrieval & ranking: torch, faiss-cpu, xgboost, ...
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
- **Hugging Face cache:** Sentence Transformer models download to
  `%USERPROFILE%\.cache\huggingface` by default. Set `HF_HOME` to keep them on another drive.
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

## 12. Development roadmap

| Phase | Scope | Status |
|---|---|---|
| 0 | Project foundation: structure, configuration, logging, seeding, tests | ✅ Complete |
| 1 | Data engineering: profiling, streamed cleaning, leakage-safe query splits, ID-overlap analysis | ✅ Complete |
| 2 | Query understanding and BM25 lexical retrieval | ⏳ Planned |
| 3 | Semantic retrieval: multilingual E5 + FAISS, evaluated per locale; hybrid RRF fusion | ⏳ Planned |
| 4 | Learning-to-rank with XGBoost; ranking metrics | ⏳ Planned |
| 5 | Personalisation: simulated user behaviour, behavioural features, cold start | ⏳ Planned |
| 6 | Offline evaluation, A/B simulation, MLflow experiment tracking | ⏳ Planned |
| 7 | FastAPI serving with SQLite / SQLAlchemy persistence | ⏳ Planned |
| 8 | Streamlit monitoring dashboard | ⏳ Planned |
| 9 | Docker and Docker Compose deployment | ⏳ Planned |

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

**Not yet implemented**

Query understanding, BM25, embeddings, FAISS, hybrid fusion, learning-to-rank,
personalisation, cold-start handling, evaluation metrics, A/B simulation, MLflow
tracking, the API, the dashboard and Docker packaging. No model has been trained.

## License

Code is released under the [MIT License](LICENSE). Datasets are subject to their own licences (see section 6).
