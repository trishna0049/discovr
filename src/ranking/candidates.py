"""Phase 4 hybrid candidate pools for learning-to-rank (offline and online).

The ranking stage re-orders the **unchanged** Phase 4 candidate set: the RRF fusion of
the BM25 and semantic lists of the original (and corrected) query, cut to
``hybrid.output_depth`` (100). For each query three record types are produced, by the
same functions offline (training / evaluation) and online (:class:`PersonalizedRanker`):

* candidate rows — product id, RRF rank / score and, per source list, rank and raw score
  (``NaN`` when the product is not in that list);
* a query record — Phase 2 signals used by features (analysed terms, product-role brand
  keys, attribute terms, product-role category) and the top BM25 / cosine score;
* product records — brand key, analysed title terms, title and document length (Phase 3
  BM25 document table) and, for ``us`` only, the Amazon category path of the product.

Categories: the ESCI catalogue has no category field. Following Phase 1 decision A3
(``experiments.metadata_enrichment``), categories are *optional* features taken from the
Amazon Reviews 2023 metadata for the **title-consistent exact-ID matches in the allowed
locales (us)** only: 28,497 products, about 2.3% of the US catalogue. Every other
product has no category. Whether this stage uses them at all is
:func:`metadata_categories_enabled`: ``ranking.use_metadata_categories`` when set
(the Phase 5 experiment sets ``true``), otherwise the project default
``experiments.metadata_enrichment.enabled`` (``false``). When disabled, no product has a
category (``product_has_category`` = 0, ``category_match`` missing).

Offline pools are cached under ``models/ranking/candidates/<split>/<locale>/`` in chunks
of ``ranking.candidate_chunk_queries`` queries; a manifest per chunk pins the hybrid
settings and index fingerprints, so an interrupted run resumes from the finished chunks.
Only ``train`` and ``validation`` queries can be loaded (``test`` is refused).
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from src.query.schema import StructuredQuery
from src.retrieval.evaluation import check_split
from src.retrieval.fusion import SOURCES, FusedCandidate, RankedList, reciprocal_rank_fusion
from src.retrieval.tokenization import analyze
from src.utils.config import AppConfig, RetrievalTokenizationConfig
from src.utils.logger import get_logger

logger = get_logger(__name__)

CANDIDATE_FORMAT = 2
ALLOWED_SPLITS = ("train", "validation")
SOURCE_SHORT = {
    "bm25_original": "bm25",
    "bm25_corrected": "bm25_corr",
    "semantic_original": "sem",
    "semantic_corrected": "sem_corr",
}
CANDIDATE_COLUMNS = (
    "query_id",
    "product_id",
    "rrf_rank",
    "rrf_score",
    "n_sources",
    *(f"{SOURCE_SHORT[s]}_{f}" for s in SOURCES for f in ("rank", "score")),
)
LENGTH_STRATA = 3  # query-length terciles used to stratify the training sample


def _allowed(split: str) -> str:
    check_split(split)
    if split not in ALLOWED_SPLITS:
        raise ValueError(f"split must be one of {ALLOWED_SPLITS}, got {split!r}")
    return split


# --------------------------------------------------------------------------- #
# Records shared by the offline and online paths
# --------------------------------------------------------------------------- #
def fuse_lists(config: AppConfig, lists: Mapping[str, RankedList]) -> list[FusedCandidate]:
    """The Phase 4 RRF fusion (same k, weights, depths as :class:`HybridSearchEngine`)."""
    hy = config.hybrid
    return reciprocal_rank_fusion(
        list(lists.values()),
        k=hy.rrf_k,
        weights=hy.source_weights,
        depth=hy.candidate_depth,
        top_n=hy.output_depth,
    )


def candidate_rows(query_id: int, fused: Sequence[FusedCandidate]) -> dict[str, list[Any]]:
    """Columnar candidate rows of one query in RRF order (missing sources -> NaN)."""
    cols: dict[str, list[Any]] = {c: [] for c in CANDIDATE_COLUMNS}
    for rank, cand in enumerate(fused, 1):
        cols["query_id"].append(int(query_id))
        cols["product_id"].append(cand.product_id)
        cols["rrf_rank"].append(rank)
        cols["rrf_score"].append(float(cand.rrf_score))
        cols["n_sources"].append(len(cand.sources))
        for source in SOURCES:
            hit = cand.sources.get(source)
            short = SOURCE_SHORT[source]
            cols[f"{short}_rank"].append(float(hit.rank) if hit else np.nan)
            cols[f"{short}_score"].append(float(hit.score) if hit else np.nan)
    return cols


def _unique(terms: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(terms))


def query_category(structured: StructuredQuery) -> str | None:
    """Casefolded product-role category of the query (Phase 2, us only), else None."""
    for mention in structured.categories:
        if mention.role == "product":
            return mention.category.casefold()
    return None


def query_record(
    query_id: int,
    structured: StructuredQuery,
    lists: Mapping[str, RankedList],
    tokenization: RetrievalTokenizationConfig,
) -> dict[str, Any]:
    """Phase 2 signals of one query used by the ranking features."""
    attribute_terms = []
    for attr in structured.attributes:
        terms = _unique(analyze(attr.value, tokenization))
        if terms:
            attribute_terms.append(" ".join(terms))
    bm25 = lists.get("bm25_original")
    sem = lists.get("semantic_original")
    return {
        "query_id": int(query_id),
        "query": structured.original_query,
        "retrieval_query": structured.retrieval_query,
        "has_corrected_variant": structured.corrected_query_variant is not None,
        "query_terms": _unique(analyze(structured.retrieval_query, tokenization)),
        "query_brand_keys": sorted({b.brand_key for b in structured.brands if b.role == "product"}),
        "query_category": query_category(structured),
        "attribute_terms": attribute_terms,
        "bm25_top_score": float(bm25.scores[0]) if bm25 and len(bm25.scores) else np.nan,
        "sem_top_score": float(sem.scores[0]) if sem and len(sem.scores) else np.nan,
    }


def product_records(
    docs: pa.Table,
    doc_len: np.ndarray,
    product_ids: Iterable[str],
    tokenization: RetrievalTokenizationConfig,
    categories: Mapping[str, Sequence[str]] | None = None,
) -> pd.DataFrame:
    """Brand, title terms, lengths and category path of ``product_ids``.

    ``categories`` maps product id to its casefolded category path (root first); products
    without an entry get ``None`` (no category known).
    """
    wanted = pa.array(sorted(set(product_ids)), type=pa.string())
    mask = pc.is_in(docs["product_id"], value_set=wanted)
    positions = np.flatnonzero(mask.to_numpy(zero_copy_only=False))
    rows = docs.take(pa.array(positions)).select(["product_id", "title", "brand_key"])
    frame = rows.to_pandas()
    terms = [_unique(analyze(t, tokenization)) for t in frame["title"]]
    frame["title_terms"] = terms
    frame["title_n_terms"] = [len(t) for t in terms]
    frame["doc_len"] = np.asarray(doc_len)[positions].astype(float)
    cats = categories or {}
    frame["categories"] = [list(cats[p]) if p in cats else None for p in frame["product_id"]]
    return frame.drop(columns=["title"]).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Product categories (Amazon metadata, title-consistent us matches only)
# --------------------------------------------------------------------------- #
def metadata_categories_enabled(config: AppConfig) -> bool:
    """Does the ranking stage use Amazon-metadata categories (Phase 1 decision A3)?

    ``ranking.use_metadata_categories`` decides when it is ``True`` / ``False`` (an
    explicit, recorded opt-in or opt-out of this stage); ``None`` follows the project
    default ``experiments.metadata_enrichment.enabled``.
    """
    explicit = config.ranking.use_metadata_categories
    if explicit is None:
        return config.experiments.metadata_enrichment.enabled
    return explicit


def load_product_categories(config: AppConfig, locale: str) -> dict[str, tuple[str, ...]]:
    """product_id -> casefolded category path, for locales allowed by decision A3.

    Empty when metadata categories are disabled (:func:`metadata_categories_enabled`) or
    the locale is not allowed. Read-only on the Phase 1 outputs; the small lookup is
    cached under ``models/ranking/categories/<locale>.parquet``.
    """
    rules = config.experiments.metadata_enrichment
    if not metadata_categories_enabled(config) or locale not in rules.allowed_locales:
        return {}
    cache = config.ranking.dir / "categories" / f"{locale}.parquet"
    if not cache.is_file():
        overlap = pq.read_table(
            config.data.outputs.id_overlap,
            columns=["product_id", "product_locale", "title_consistent"],
            filters=[("product_locale", "=", locale)],
        )
        if rules.require_title_consistent:
            overlap = overlap.filter(overlap["title_consistent"])
        ids = sorted(set(overlap["product_id"].to_pylist()))
        meta = pq.read_table(
            config.data.outputs.amazon_metadata,
            columns=["parent_asin", "categories"],
            filters=[("parent_asin", "in", ids)] if ids else None,
        )
        frame = pd.DataFrame(
            {
                "product_id": meta["parent_asin"].to_pylist(),
                "categories": [
                    [c.casefold() for c in cats] if cats else None
                    for cats in meta["categories"].to_pylist()
                ],
            }
        ).dropna(subset=["categories"])
        frame = frame.drop_duplicates("product_id").sort_values("product_id")
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_suffix(".tmp")
        frame.to_parquet(tmp, index=False)
        tmp.replace(cache)
    frame = pd.read_parquet(cache)
    return {
        p: tuple(c)
        for p, c in zip(frame["product_id"], frame["categories"], strict=True)
        if c is not None and len(c)
    }


# --------------------------------------------------------------------------- #
# Query sampling and labels (train / validation only)
# --------------------------------------------------------------------------- #
def split_queries(
    config: AppConfig, split: str, locale: str, limit: int | None = None, seed: int = 0
) -> pd.DataFrame:
    """Queries of ``split`` and ``locale``, sorted by query_id.

    With ``limit``, a deterministic sample stratified by query length: queries are put in
    ``LENGTH_STRATA`` length terciles (characters, so it works for every script) and each
    tercile contributes in proportion to its size, drawn with ``seed``.
    """
    _allowed(split)
    table = pq.read_table(
        config.data.outputs.esci_query_splits,
        columns=["query_id", "query", "product_locale"],
        filters=[("dataset_split", "=", split), ("product_locale", "=", locale)],
    )
    frame = table.to_pandas().sort_values("query_id", kind="stable").reset_index(drop=True)
    if limit is None or limit >= len(frame):
        return frame
    lengths = frame["query"].str.len().to_numpy()
    edges = np.quantile(lengths, np.linspace(0, 1, LENGTH_STRATA + 1)[1:-1])
    strata = np.searchsorted(edges, lengths, side="right")
    rng = np.random.default_rng([seed, 5])
    sizes = np.bincount(strata, minlength=LENGTH_STRATA)
    quota = np.floor(limit * sizes / sizes.sum()).astype(int)
    quota[np.argsort(-(limit * sizes / sizes.sum() - quota))[: limit - quota.sum()]] += 1
    chosen = []
    for s in range(LENGTH_STRATA):
        members = np.flatnonzero(strata == s)
        chosen.extend(rng.choice(members, size=min(quota[s], len(members)), replace=False))
    return frame.iloc[np.sort(chosen)].reset_index(drop=True)


def load_labels(
    config: AppConfig, split: str, locale: str, query_ids: Iterable[int]
) -> dict[int, dict[str, str]]:
    """ESCI labels of ``query_ids``: query_id -> {product_id: label} (split checked)."""
    _allowed(split)
    ids = sorted({int(q) for q in query_ids})
    if not ids:
        return {}
    table = pq.read_table(
        config.data.outputs.esci_examples,
        columns=["query_id", "product_id", "esci_label"],
        filters=[
            ("dataset_split", "=", split),
            ("product_locale", "=", locale),
            ("query_id", "in", ids),
        ],
    )
    out: dict[int, dict[str, str]] = {}
    for qid, pid, label in zip(
        table["query_id"].to_pylist(),
        table["product_id"].to_pylist(),
        table["esci_label"].to_pylist(),
        strict=True,
    ):
        out.setdefault(int(qid), {})[pid] = label
    return out


# --------------------------------------------------------------------------- #
# Offline candidate sets
# --------------------------------------------------------------------------- #
class CandidateSet:
    """Candidate rows, query records and product records of one split and locale."""

    def __init__(
        self,
        split: str,
        locale: str,
        candidates: pd.DataFrame,
        queries: pd.DataFrame,
        products: pd.DataFrame,
        manifest: dict[str, Any] | None = None,
    ) -> None:
        self.split = _allowed(split)
        self.locale = locale
        self.candidates = candidates
        self.queries = queries
        self.products = products
        self.manifest = manifest or {}

    def save(self, directory: Path) -> None:
        """Write the three tables, then the manifest (the manifest marks completion)."""
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "manifest.json").unlink(missing_ok=True)
        for name, frame in (
            ("candidates", self.candidates),
            ("queries", self.queries),
            ("products", self.products),
        ):
            tmp = directory / f".{name}.parquet.tmp"
            frame.to_parquet(tmp, index=False)
            tmp.replace(directory / f"{name}.parquet")
        (directory / "manifest.json").write_text(
            json.dumps(self.manifest, indent=2, default=str), "utf-8"
        )

    @classmethod
    def load(cls, directory: Path, split: str, locale: str) -> CandidateSet:
        """Read a cached candidate set."""
        manifest = json.loads((directory / "manifest.json").read_text("utf-8"))
        return cls(
            split,
            locale,
            pd.read_parquet(directory / "candidates.parquet"),
            pd.read_parquet(directory / "queries.parquet"),
            pd.read_parquet(directory / "products.parquet"),
            manifest,
        )

    @classmethod
    def concat(cls, parts: Sequence[CandidateSet], manifest: dict[str, Any]) -> CandidateSet:
        """Join chunk sets of one split / locale (products deduplicated)."""
        first = parts[0]
        return cls(
            first.split,
            first.locale,
            pd.concat([p.candidates for p in parts], ignore_index=True),
            pd.concat([p.queries for p in parts], ignore_index=True),
            pd.concat([p.products for p in parts], ignore_index=True)
            .drop_duplicates("product_id")
            .reset_index(drop=True),
            manifest,
        )


def candidates_dir(config: AppConfig, split: str, locale: str) -> Path:
    """Cache directory of the candidate set of ``split`` / ``locale``."""
    return config.ranking.dir / "candidates" / _allowed(split) / locale


def _ids_digest(query_ids: Sequence[int]) -> str:
    blob = ",".join(str(int(q)) for q in sorted(query_ids)).encode()
    return hashlib.sha256(blob).hexdigest()


def expected_manifest(
    engine: Any, split: str, locale: str, query_ids: Sequence[int], n_categories: int = 0
) -> dict[str, Any]:
    """Settings a cached candidate chunk must match to be reused."""
    fingerprints = {
        "bm25": engine.bm25.index(locale).fingerprint,
        "semantic": engine.semantic.index(locale).fingerprint,
    }
    return _expected_manifest(engine.config, fingerprints, split, locale, query_ids, n_categories)


def _expected_manifest(
    cfg: AppConfig,
    fingerprints: Mapping[str, str],
    split: str,
    locale: str,
    query_ids: Sequence[int],
    n_categories: int,
) -> dict[str, Any]:
    return {
        "format": CANDIDATE_FORMAT,
        "split": split,
        "locale": locale,
        "hybrid": {
            "rrf_k": cfg.hybrid.rrf_k,
            "candidate_depth": cfg.hybrid.candidate_depth,
            "output_depth": cfg.hybrid.output_depth,
            "source_weights": dict(cfg.hybrid.source_weights),
        },
        "index_fingerprints": dict(fingerprints),
        "category_products": n_categories,
        "n_queries": len(query_ids),
        "query_ids_sha256": _ids_digest(query_ids),
    }


def build_candidate_set(
    engine: Any,
    split: str,
    locale: str,
    queries: pd.DataFrame,
    *,
    categories: Mapping[str, Sequence[str]] | None = None,
) -> CandidateSet:
    """Retrieve, fuse and describe the hybrid candidates of ``queries`` (one locale)."""
    from src.retrieval.hybrid_evaluation import collect_lists

    _allowed(split)
    cfg = engine.config
    depth = cfg.hybrid.candidate_depth
    t0 = time.perf_counter()
    local = queries.assign(product_locale=locale)
    lists, _ = collect_lists(engine, locale, local, bm25_depth=depth, semantic_depth=depth)
    t1 = time.perf_counter()
    tok = cfg.retrieval.tokenization
    cols: dict[str, list[Any]] = {c: [] for c in CANDIDATE_COLUMNS}
    records = []
    for q in lists:
        source_lists = {**q.bm25, **q.semantic}
        for name, values in candidate_rows(q.qid, fuse_lists(cfg, source_lists)).items():
            cols[name].extend(values)
        structured = engine.processor.process(q.text, locale)
        records.append(query_record(q.qid, structured, source_lists, tok))
    candidates = pd.DataFrame(cols)
    index = engine.bm25.index(locale)
    products = product_records(
        index.docs, index.scorer.doc_len, candidates["product_id"], tok, categories
    )
    manifest = expected_manifest(
        engine, split, locale, queries["query_id"].tolist(), len(categories or {})
    )
    manifest.update(
        candidates=len(candidates),
        retrieval_s=round(t1 - t0, 1),
        records_s=round(time.perf_counter() - t1, 1),
    )
    return CandidateSet(split, locale, candidates, pd.DataFrame(records), products, manifest)


def load_or_build_candidates(
    engine: Any,
    split: str,
    locale: str,
    queries: pd.DataFrame,
    *,
    rebuild: bool = False,
    progress: Callable[[str], None] | None = None,
) -> CandidateSet:
    """Candidate set of ``queries``, built chunk by chunk and resumed from cached chunks."""
    cfg = engine.config
    categories = load_product_categories(cfg, locale)
    directory = candidates_dir(cfg, split, locale)
    size = cfg.ranking.candidate_chunk_queries
    parts, reused, start = [], 0, time.perf_counter()
    n_chunks = max(1, -(-len(queries) // size))
    for i in range(n_chunks):
        part = queries.iloc[i * size : (i + 1) * size]
        cdir = directory / f"chunk-{i:05d}"
        expected = expected_manifest(
            engine, split, locale, part["query_id"].tolist(), len(categories)
        )
        if not rebuild and (cdir / "manifest.json").is_file():
            cached = CandidateSet.load(cdir, split, locale)
            if all(cached.manifest.get(k) == v for k, v in expected.items()):
                parts.append(cached)
                reused += 1
                continue
        built = build_candidate_set(engine, split, locale, part, categories=categories)
        built.save(cdir)
        parts.append(built)
        if progress:
            progress(
                f"{split}/{locale}: chunk {i + 1}/{n_chunks} ({len(part)} queries, "
                f"{built.manifest['retrieval_s']} s retrieval)"
            )
    manifest = expected_manifest(
        engine, split, locale, queries["query_id"].tolist(), len(categories)
    )
    manifest.update(chunks=n_chunks, reused_chunks=reused)
    result = CandidateSet.concat(parts, manifest)
    if progress:
        progress(
            f"{split}/{locale}: {len(result.queries):,} queries, {len(result.candidates):,} "
            f"candidates ({reused}/{n_chunks} chunks reused) in {time.perf_counter() - start:.0f} s"
        )
    return result


# --------------------------------------------------------------------------- #
# Cache-only access (Phase 7 offline experiments)
# --------------------------------------------------------------------------- #
class CandidateCacheError(RuntimeError):
    """Cached candidates are missing or stale, and building them was not allowed."""


def files_fingerprint(manifest: Mapping[str, Any]) -> str:
    """Index build fingerprint from its manifest (same rule as the loaded indexes use)."""
    blob = json.dumps(manifest.get("files", {}), sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def index_fingerprints(config: AppConfig, locale: str) -> dict[str, str]:
    """Fingerprints of the published BM25 and semantic indexes of ``locale``.

    Read from the index manifests only: the indexes themselves are not loaded.
    """
    from src.retrieval.index import locale_dir
    from src.retrieval.index import read_manifest as read_bm25_manifest
    from src.retrieval.semantic_index import read_manifest as read_semantic_manifest
    from src.retrieval.semantic_index import semantic_dir

    return {
        "bm25": files_fingerprint(read_bm25_manifest(locale_dir(config, locale))),
        "semantic": files_fingerprint(read_semantic_manifest(semantic_dir(config, locale))),
    }


def load_cached_candidates(
    config: AppConfig,
    split: str,
    locale: str,
    queries: pd.DataFrame,
    *,
    progress: Callable[[str], None] | None = None,
) -> CandidateSet:
    """The cached candidate set of ``queries``; never retrieves or rebuilds anything.

    Every chunk must exist and its manifest must match exactly what
    :func:`load_or_build_candidates` would require (hybrid settings, index fingerprints,
    number of category products, query ids). Otherwise :class:`CandidateCacheError` is
    raised and the caller can decide to rebuild with the Phase 5 scripts.
    """
    _allowed(split)
    start = time.perf_counter()
    fingerprints = index_fingerprints(config, locale)
    n_categories = len(load_product_categories(config, locale))
    directory = candidates_dir(config, split, locale)
    size = config.ranking.candidate_chunk_queries
    n_chunks = max(1, -(-len(queries) // size))
    parts = []
    for i in range(n_chunks):
        part = queries.iloc[i * size : (i + 1) * size]
        cdir = directory / f"chunk-{i:05d}"
        if not (cdir / "manifest.json").is_file():
            raise CandidateCacheError(
                f"no cached candidates in {cdir}; build them with the Phase 5 scripts "
                "(scripts/train_ranker.py / scripts/evaluate_personalized_ranking.py)"
            )
        cached = CandidateSet.load(cdir, split, locale)
        expected = _expected_manifest(
            config, fingerprints, split, locale, part["query_id"].tolist(), n_categories
        )
        stale = sorted(k for k, v in expected.items() if cached.manifest.get(k) != v)
        if stale:
            raise CandidateCacheError(
                f"cached candidates in {cdir} do not match the current settings ({stale})"
            )
        parts.append(cached)
    manifest = _expected_manifest(
        config, fingerprints, split, locale, queries["query_id"].tolist(), n_categories
    )
    manifest.update(chunks=n_chunks, reused_chunks=n_chunks)
    result = CandidateSet.concat(parts, manifest)
    if progress:
        progress(
            f"{split}/{locale}: {len(result.queries):,} cached queries, "
            f"{len(result.candidates):,} candidates in {time.perf_counter() - start:.1f} s"
        )
    return result
