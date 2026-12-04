"""Locale-specific FAISS indexes of E5 product embeddings.

Layout (``models/semantic/<locale>/``, git-ignored)::

    manifest.json     model/corpus/source signature, index type, stats, build, checksums
    index.faiss       FAISS index (inner product on L2-normalised vectors)
    ids.parquet       row i = FAISS vector id i: product_id, title, brand, brand_key
    embeddings.npy    float32 (n, dim) unit vectors in the same order

``embeddings.npy`` lets another index type be built (exact vs fp16 ablation) or an
index be rebuilt without re-encoding.

**Documents** are exactly the Phase 3 BM25 documents (:func:`iter_locale_documents`:
configured fields joined with ``" | "``, placeholder brands dropped, one document per
``(product_id, locale)``, catalogue order), encoded as ``"passage: <document>"``.
No relevance labels and no query text are used.

**Building** is resumable and safe to interrupt:

1. *prepare* — documents are written to a work directory
   (``models/semantic/.work/<locale>-<key>/docs.parquet``, one row group per chunk);
   ``plan.json`` is written last, so a half-written work directory is redone;
2. *encode* — chunks are encoded by ``semantic.build_workers`` processes (worker *w*
   takes chunks ``i % workers == w``); each chunk is written to a temporary file and
   renamed, so a chunk file is either complete or absent. Re-running a build reuses
   finished chunks; the work key hashes the full build signature, so chunks from
   another model/corpus/catalogue are never mixed in;
3. *finalise* — chunks are checked (shape, finite, unit norm), concatenated, indexed,
   checksummed and published atomically (the previous index stays in place until
   the new one is complete).
"""

from __future__ import annotations

import gc
import hashlib
import json
import logging
import multiprocessing
import os
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from src.retrieval.corpus import CorpusStats, iter_locale_documents, train_referenced_keys
from src.retrieval.embedding import (
    EmbeddingError,
    TextEmbedder,
    check_normalised,
    load_embedder,
    model_signature,
)
from src.retrieval.index import _file_identity, _publish, _sha256
from src.utils.config import AppConfig
from src.utils.logger import get_logger
from src.utils.memory import peak_memory_mb

logger = get_logger(__name__)

SEMANTIC_FORMAT_VERSION = 1
MANIFEST = "manifest.json"
INDEX_FILE = "index.faiss"
IDS_FILE = "ids.parquet"
EMBEDDINGS_FILE = "embeddings.npy"
WORK_DIR = ".work"
PLAN_FILE = "plan.json"
DOCS_FILE = "docs.parquet"
REQUIRED_FILES = (INDEX_FILE, IDS_FILE, EMBEDDINGS_FILE)

IDS_SCHEMA = pa.schema(
    [
        ("product_id", pa.string()),
        ("title", pa.string()),
        ("brand", pa.string()),
        ("brand_key", pa.string()),
    ]
)
WORK_DOCS_SCHEMA = pa.schema([*IDS_SCHEMA, ("text", pa.string())])


class SemanticIndexError(RuntimeError):
    """Base class of semantic-index failures."""


class SemanticIndexNotFoundError(SemanticIndexError):
    """No index has been built for the locale."""


class SemanticIndexCorruptedError(SemanticIndexError):
    """Files are missing, truncated, inconsistent or fail their checksum."""


class SemanticIndexIncompatibleError(SemanticIndexError):
    """The index was built with another model, corpus or catalogue."""


class SemanticBuildStoppedError(SemanticIndexError):
    """The build was stopped on request; finished chunks are kept for resuming."""


# --------------------------------------------------------------------------- #
# Controlled stop
# --------------------------------------------------------------------------- #
def stop_file(config: AppConfig, locale: str) -> Path:
    """File whose presence asks a running build of ``locale`` to stop."""
    return config.semantic.index_dir / WORK_DIR / f"STOP-{locale}"


def request_stop(config: AppConfig, locale: str) -> Path:
    """Ask a running build of ``locale`` to stop after the chunks in progress.

    Workers check the request before starting each chunk, so no chunk is left
    half-encoded; the coordinator then exits without publishing and keeps the
    finished chunks. Running the same build command again resumes.
    """
    path = stop_file(config, locale)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n", encoding="utf-8")
    return path


def _stop_requested(work: Path) -> bool:
    locale = work.name.rsplit("-", 1)[0]
    return (work.parent / f"STOP-{locale}").exists()


# --------------------------------------------------------------------------- #
# Signatures and paths
# --------------------------------------------------------------------------- #
def expected_signature(config: AppConfig) -> dict[str, Any]:
    """What an index must have been built from to be compatible with ``config``."""
    corpus = config.retrieval.corpus
    signature: dict[str, Any] = {
        "format_version": SEMANTIC_FORMAT_VERSION,
        "model": model_signature(config.embedding, config.semantic),
        "corpus": {
            "fields": list(corpus.fields),
            "product_scope": corpus.product_scope,
            "document": "fields joined with ' | ', placeholder brands dropped",
        },
        "source": {"products": _file_identity(config.data.outputs.esci_products)},
    }
    if corpus.product_scope == "train_referenced":
        signature["source"]["examples"] = _file_identity(config.data.outputs.esci_examples)
    return signature


def semantic_dir(config: AppConfig, locale: str) -> Path:
    """Published index directory of ``locale``."""
    return config.semantic.index_dir / locale


def _work_key(config: AppConfig, locale: str) -> str:
    blob = json.dumps(
        {**expected_signature(config), "locale": locale, "chunk_size": config.semantic.chunk_size},
        sort_keys=True,
    )
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def work_dir(config: AppConfig, locale: str) -> Path:
    """Resumable work directory of the current build signature."""
    return config.semantic.index_dir / WORK_DIR / f"{locale}-{_work_key(config, locale)}"


def _chunk_path(work: Path, chunk: int) -> Path:
    return work / f"chunk-{chunk:05d}.npy"


# --------------------------------------------------------------------------- #
# Stage 1: prepare documents
# --------------------------------------------------------------------------- #
def _prepare(config: AppConfig, locale: str, work: Path) -> dict[str, Any]:
    plan_path = work / PLAN_FILE
    if plan_path.is_file():
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        logger.info(
            "Resuming %s build: %s documents in %d chunks (%s)",
            locale,
            f"{plan['documents']:,}",
            plan["chunks"],
            work.name,
        )
        return plan
    for stale in work.parent.glob(f"{locale}-*"):  # chunks of an older signature
        if stale != work:
            logger.info("Removing stale work directory %s", stale)
            shutil.rmtree(stale, ignore_errors=True)
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    corpus = config.retrieval.corpus
    allowed = None
    if corpus.product_scope == "train_referenced":
        allowed = train_referenced_keys(config.data.outputs.esci_examples)
    stats = CorpusStats()
    size = config.semantic.chunk_size
    start = time.perf_counter()
    chunks = 0
    with pq.ParquetWriter(work / DOCS_FILE, WORK_DOCS_SCHEMA, compression="zstd") as writer:
        for batch in iter_locale_documents(
            config.data.outputs.esci_products, locale, corpus, size, stats, allowed
        ):
            table = pa.table(
                {
                    "product_id": batch.product_ids,
                    "title": batch.titles,
                    "brand": batch.brands,
                    "brand_key": batch.brand_keys,
                    "text": batch.texts,
                },
                schema=WORK_DOCS_SCHEMA,
            )
            writer.write_table(table, row_group_size=size)
            chunks += 1
    if stats.documents == 0:
        raise SemanticIndexError(f"no documents for locale {locale!r}")
    plan = {
        "locale": locale,
        "signature": expected_signature(config),
        "chunk_size": size,
        "documents": stats.documents,
        "chunks": chunks,
        "prepare_seconds": round(time.perf_counter() - start, 1),
        "corpus_stats": {
            "rows_in_locale": stats.rows_in_locale,
            "duplicate_keys_skipped": stats.duplicate_keys_skipped,
            "out_of_scope_skipped": stats.out_of_scope_skipped,
            "placeholder_brands_skipped": stats.placeholder_brands_skipped,
            "empty_documents": stats.empty_documents,
            "field_present": stats.field_present,
        },
    }
    tmp = plan_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(plan_path)  # the plan marks the documents as complete
    logger.info("Prepared %s documents for %s in %d chunks", f"{stats.documents:,}", locale, chunks)
    return plan


# --------------------------------------------------------------------------- #
# Stage 2: encode chunks
# --------------------------------------------------------------------------- #
def _chunk_done(work: Path, chunk: int, rows: int, dim: int | None) -> bool:
    path = _chunk_path(work, chunk)
    if not path.is_file():
        return False
    try:
        arr = np.load(path, mmap_mode="r")
        ok = (
            arr.dtype == np.float32
            and arr.shape[0] == rows
            and (dim is None or arr.shape[1] == dim)
        )
        del arr
        return bool(ok)
    except (OSError, ValueError):
        return False


def _pending_chunks(work: Path, plan: dict[str, Any], dim: int | None) -> list[int]:
    meta = pq.ParquetFile(work / DOCS_FILE).metadata
    if meta.num_row_groups != plan["chunks"]:
        raise SemanticIndexCorruptedError(f"{work / DOCS_FILE} does not match {PLAN_FILE}")
    return [
        i
        for i in range(plan["chunks"])
        if not _chunk_done(work, i, meta.row_group(i).num_rows, dim)
    ]


def encode_chunks(
    embedder: TextEmbedder,
    work: Path,
    chunks: list[int],
    *,
    worker_id: int = 0,
    progress: Callable[[int, int], None] | None = None,
) -> None:
    """Encode ``chunks`` of ``work/docs.parquet`` into chunk files (atomic per chunk)."""
    docs = pq.ParquetFile(work / DOCS_FILE)
    log_path = work / f"worker-{worker_id}.jsonl"
    for done, chunk in enumerate(chunks, 1):
        if _stop_requested(work):
            logging.getLogger(__name__).info(
                "worker %d: stop requested; exiting before chunk %d (%d of %d assigned "
                "chunks not started)",
                worker_id,
                chunk,
                len(chunks) - done + 1,
                len(chunks),
            )
            return
        texts = docs.read_row_group(chunk, columns=["text"])["text"].to_pylist()
        start = time.perf_counter()
        vectors = embedder.encode_passages(texts)
        seconds = time.perf_counter() - start
        check_normalised(vectors, embedder.dimension)
        tmp = work / f"tmp-{os.getpid()}-chunk-{chunk:05d}.npy"
        np.save(tmp, vectors)
        tmp.replace(_chunk_path(work, chunk))
        record = {
            "chunk": chunk,
            "rows": len(texts),
            "seconds": round(seconds, 2),
            "worker": worker_id,
            "pid": os.getpid(),
            "peak_memory_mb": round(peak_memory_mb() or 0),
        }
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        logging.getLogger(__name__).info(
            "worker %d: chunk %d (%d docs) in %.0f s = %.1f docs/s [%d/%d]",
            worker_id,
            chunk,
            len(texts),
            seconds,
            len(texts) / max(seconds, 1e-9),
            done,
            len(chunks),
        )
        if progress is not None:
            progress(done, len(chunks))


def _worker_main(config: AppConfig, work: Path, chunks: list[int], worker_id: int) -> None:
    """Entry point of an encoding process (spawned; loads its own model)."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)-8s | %(processName)s | %(message)s"
    )
    if _stop_requested(work):  # do not load the model just to exit
        logging.getLogger(__name__).info("worker %d: stop requested before start", worker_id)
        return
    encode_chunks(load_embedder(config), work, chunks, worker_id=worker_id)


def _run_workers(config: AppConfig, work: Path, pending: list[int], workers: int) -> None:
    assignments = [pending[w::workers] for w in range(workers)]
    ctx = multiprocessing.get_context("spawn")
    procs = [
        ctx.Process(
            target=_worker_main,
            args=(config, work, chunks, w),
            name=f"encoder-{w}",
            daemon=False,
        )
        for w, chunks in enumerate(assignments)
        if chunks
    ]
    try:
        for proc in procs:
            proc.start()
        for proc in procs:
            proc.join()
    finally:
        for proc in procs:
            if proc.is_alive():
                proc.terminate()
                proc.join(10)
    failed = [p.name for p in procs if p.exitcode != 0]
    if failed:
        raise SemanticIndexError(
            f"encoding worker(s) {failed} failed; finished chunks are kept in {work} and "
            "reused when the build is re-run"
        )


# --------------------------------------------------------------------------- #
# Stage 3: finalise
# --------------------------------------------------------------------------- #
def make_faiss_index(dim: int, index_type: str) -> Any:
    """Empty inner-product FAISS index of ``index_type`` (``flat`` | ``sq_fp16``)."""
    import faiss

    if index_type == "flat":
        return faiss.IndexFlatIP(dim)
    if index_type == "sq_fp16":
        return faiss.IndexScalarQuantizer(
            dim, faiss.ScalarQuantizer.QT_fp16, faiss.METRIC_INNER_PRODUCT
        )
    raise ValueError(f"unknown semantic index type {index_type!r}")


def index_from_embeddings(embeddings: np.ndarray, index_type: str, batch: int = 50_000) -> Any:
    """Build an index of ``index_type`` from (possibly memory-mapped) unit vectors."""
    index = make_faiss_index(int(embeddings.shape[1]), index_type)
    if not index.is_trained:  # fp16 needs no statistics; train() is a no-op formality
        index.train(np.ascontiguousarray(embeddings[: min(len(embeddings), batch)]))
    for start in range(0, len(embeddings), batch):
        index.add(np.ascontiguousarray(embeddings[start : start + batch], dtype=np.float32))
    return index


def _finalise(
    config: AppConfig, locale: str, work: Path, plan: dict[str, Any], out: Path, dim: int
) -> dict[str, Any]:
    import faiss

    docs = pq.ParquetFile(work / DOCS_FILE)
    n = plan["documents"]
    embeddings = np.lib.format.open_memmap(
        out / EMBEDDINGS_FILE, mode="w+", dtype=np.float32, shape=(n, dim)
    )
    row = 0
    norm_dev = 0.0
    for chunk in range(plan["chunks"]):
        arr = np.load(_chunk_path(work, chunk))
        expected = docs.metadata.row_group(chunk).num_rows
        if arr.shape != (expected, dim):
            raise SemanticIndexCorruptedError(
                f"chunk {chunk} has shape {arr.shape}, expected {(expected, dim)}"
            )
        try:
            check_normalised(arr, dim)
        except EmbeddingError as exc:
            raise SemanticIndexCorruptedError(f"chunk {chunk}: {exc}") from exc
        norm_dev = max(norm_dev, float(np.max(np.abs(np.linalg.norm(arr, axis=1) - 1.0))))
        embeddings[row : row + expected] = arr
        row += expected
    embeddings.flush()
    if row != n:
        raise SemanticIndexCorruptedError(f"chunks hold {row} vectors, plan says {n}")

    ids = pq.read_table(work / DOCS_FILE, columns=list(IDS_SCHEMA.names))
    if pc.count_distinct(ids["product_id"]).as_py() != n:
        raise SemanticIndexCorruptedError("product ids are not unique within the locale")
    pq.write_table(ids, out / IDS_FILE, compression="zstd")
    del ids

    index_type = config.semantic.index_types[locale]
    start = time.perf_counter()
    index = index_from_embeddings(embeddings, index_type)
    index_seconds = time.perf_counter() - start
    if index.ntotal != n:
        raise SemanticIndexCorruptedError(f"FAISS index holds {index.ntotal} vectors, not {n}")
    faiss.write_index(index, str(out / INDEX_FILE))
    faiss_class = type(index).__name__
    del index, embeddings
    gc.collect()

    records = [
        json.loads(line)
        for log in sorted(work.glob("worker-*.jsonl"))
        for line in log.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    encode_seconds = sum(r["seconds"] for r in records if r["chunk"] < plan["chunks"])
    manifest = expected_signature(config)
    manifest["model"]["dimension"] = dim
    manifest["locale"] = locale
    manifest["index"] = {
        "type": index_type,
        "faiss_class": faiss_class,
        "metric": "inner_product",
        "exact": index_type == "flat",
        "faiss_version": faiss.__version__,
        "vector_id": "row number in ids.parquet / embeddings.npy (catalogue order)",
    }
    manifest["stats"] = {
        "documents": n,
        "chunks": plan["chunks"],
        "chunk_size": plan["chunk_size"],
        "max_norm_deviation": norm_dev,
        **plan["corpus_stats"],
    }
    manifest["build"] = {
        "prepare_seconds": plan["prepare_seconds"],
        "encode_seconds_summed_over_chunks": round(encode_seconds, 1),
        "encode_docs_per_second_per_worker": round(n / encode_seconds, 1)
        if encode_seconds
        else None,
        "encode_workers": config.semantic.build_workers,
        "torch_threads_per_worker": config.semantic.torch_threads,
        "encode_batch_size": config.semantic.encode_batch_size,
        "worker_peak_memory_mb": max((r.get("peak_memory_mb", 0) for r in records), default=None),
        "index_seconds": round(index_seconds, 1),
        # one entry per chunk encoding (a chunk encoded twice would appear twice)
        "chunk_log": sorted(
            ({k: r.get(k) for k in ("chunk", "rows", "seconds", "worker", "pid")} for r in records),
            key=lambda r: (r["chunk"], r["pid"]),
        ),
        "encoding_sessions": len({r["pid"] for r in records}),
        "chunks_encoded_more_than_once": sorted(
            {r["chunk"] for r in records if sum(x["chunk"] == r["chunk"] for x in records) > 1}
        ),
    }
    return manifest


# --------------------------------------------------------------------------- #
# Public build entry point
# --------------------------------------------------------------------------- #
@dataclass
class SemanticBuildReport:
    """Summary of one semantic index build."""

    locale: str
    path: Path
    documents: int
    dimension: int
    index_type: str
    seconds: float
    encode_seconds: float
    peak_memory_mb: float | None
    index_bytes: int


def build_semantic_index(
    config: AppConfig,
    locale: str,
    *,
    embedder: TextEmbedder | None = None,
    workers: int | None = None,
    fresh: bool = False,
) -> SemanticBuildReport:
    """Encode the ``locale`` catalogue and publish its FAISS index (resumable, atomic).

    Args:
        config: application configuration.
        locale: product locale to index.
        embedder: encoder to use in-process (tests); default loads the configured model.
            With ``workers > 1`` each worker process loads the configured model itself.
        workers: encoding processes (default ``semantic.build_workers``).
        fresh: discard finished chunks of an interrupted build and start over.
    """
    if locale not in config.retrieval.locales:
        raise ValueError(f"locale {locale!r} is not in retrieval.locales")
    workers = workers or config.semantic.build_workers
    if embedder is not None:
        workers = 1
    start = time.perf_counter()
    work = work_dir(config, locale)
    if stop_file(config, locale).exists():
        logger.warning("Ignoring a stop request for %s made before this build started", locale)
        stop_file(config, locale).unlink()
    if fresh and work.exists():
        shutil.rmtree(work)
    plan = _prepare(config, locale, work)

    dim = embedder.dimension if embedder is not None else None
    pending = _pending_chunks(work, plan, dim)
    reused = sorted(set(range(plan["chunks"])) - set(pending))
    logger.info(
        "%s: reusing %d finished chunk(s) %s; encoding %d chunk(s) %s",
        locale,
        len(reused),
        reused,
        len(pending),
        pending,
    )
    if pending and not _stop_requested(work):
        logger.info(
            "Encoding %d/%d chunks of %s with %d worker(s)",
            len(pending),
            plan["chunks"],
            locale,
            min(workers, len(pending)),
        )
        if workers == 1:
            encode_chunks(embedder or load_embedder(config), work, pending)
        else:
            _run_workers(config, work, pending, min(workers, len(pending)))
    if _stop_requested(work):
        stop_file(config, locale).unlink(missing_ok=True)  # the request is consumed
        left = _pending_chunks(work, plan, dim)
        raise SemanticBuildStoppedError(
            f"build of {locale} stopped on request: {plan['chunks'] - len(left)}/"
            f"{plan['chunks']} chunks finished and kept in {work}; nothing was published; "
            "run the same build command again to resume"
        )
    if dim is None:
        dim = int(np.load(_chunk_path(work, 0), mmap_mode="r").shape[1])
    remaining = _pending_chunks(work, plan, dim)
    if remaining:
        raise SemanticIndexError(f"chunks {remaining[:10]} of {locale} were not encoded")

    final = semantic_dir(config, locale)
    final.parent.mkdir(parents=True, exist_ok=True)
    tmp = final.parent / f".{locale}.building-{os.getpid()}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    try:
        manifest = _finalise(config, locale, work, plan, tmp, dim)
        manifest["build"]["seconds_this_session"] = round(time.perf_counter() - start, 1)
        manifest["build"]["finalise_process_peak_memory_mb"] = round(peak_memory_mb() or 0)
        manifest["build"]["created_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        manifest["files"] = {
            f.name: {"bytes": f.stat().st_size, "sha256": _sha256(f)}
            for f in sorted(tmp.iterdir())
            if f.is_file()
        }
        (tmp / MANIFEST).write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        _publish(tmp, final)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    shutil.rmtree(work, ignore_errors=True)
    size = sum(f.stat().st_size for f in final.iterdir())
    logger.info(
        "Semantic index %s published: %s vectors (%s, dim %d)",
        locale,
        f"{manifest['stats']['documents']:,}",
        manifest["index"]["type"],
        dim,
    )
    return SemanticBuildReport(
        locale=locale,
        path=final,
        documents=manifest["stats"]["documents"],
        dimension=dim,
        index_type=manifest["index"]["type"],
        seconds=manifest["build"]["seconds_this_session"],
        encode_seconds=manifest["build"]["encode_seconds_summed_over_chunks"],
        peak_memory_mb=manifest["build"]["finalise_process_peak_memory_mb"],
        index_bytes=size,
    )


# --------------------------------------------------------------------------- #
# Loading and validation
# --------------------------------------------------------------------------- #
def read_manifest(path: Path) -> dict[str, Any]:
    """Parse the manifest of an index directory."""
    manifest_path = path / MANIFEST
    if not path.is_dir() or not manifest_path.is_file():
        raise SemanticIndexNotFoundError(
            f"no semantic index at {path}; run scripts/build_semantic_index.py build"
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SemanticIndexCorruptedError(f"unreadable manifest {manifest_path}: {exc}") from exc
    if not isinstance(manifest, dict):
        raise SemanticIndexCorruptedError(f"manifest {manifest_path} is not a JSON object")
    return manifest


def check_compatibility(manifest: dict[str, Any], config: AppConfig) -> None:
    """Raise :class:`SemanticIndexIncompatibleError` on model/corpus/source mismatch."""
    expected = expected_signature(config)
    built_model = {k: v for k, v in manifest.get("model", {}).items() if k != "dimension"}
    checks = {
        "format_version": (manifest.get("format_version"), expected["format_version"]),
        "model": (built_model, expected["model"]),
        "corpus": (manifest.get("corpus"), expected["corpus"]),
        "source": (manifest.get("source"), expected["source"]),
    }
    for key, (found, wanted) in checks.items():
        if found != wanted:
            raise SemanticIndexIncompatibleError(
                f"semantic index {manifest.get('locale')!r} has {key}={found!r}, the current "
                f"configuration/data expects {wanted!r}; rebuild with "
                "scripts/build_semantic_index.py build --rebuild"
            )


def validate_files(path: Path, manifest: dict[str, Any], *, verify_checksums: bool) -> None:
    """Every listed file exists with its recorded size (and SHA-256 if requested)."""
    files = manifest.get("files")
    if not isinstance(files, dict):
        raise SemanticIndexCorruptedError(f"manifest of {path} lists no files")
    missing = sorted(set(REQUIRED_FILES) - set(files))
    if missing:
        raise SemanticIndexCorruptedError(f"manifest of {path} does not list {missing}")
    for name, info in files.items():
        file = path / name
        if not file.is_file():
            raise SemanticIndexCorruptedError(f"missing index file {file}")
        if file.stat().st_size != info.get("bytes"):
            raise SemanticIndexCorruptedError(
                f"{file} has {file.stat().st_size} bytes, expected {info.get('bytes')}"
            )
        if verify_checksums and _sha256(file) != info.get("sha256"):
            raise SemanticIndexCorruptedError(f"checksum mismatch for {file}")


class SemanticIndex:
    """A loaded, validated locale index: FAISS index + vector-id → product mapping."""

    def __init__(self, path: Path, manifest: dict[str, Any], index: Any, ids: pa.Table) -> None:
        self.path = path
        self.manifest = manifest
        self.locale: str = manifest["locale"]
        self.index = index
        self.ids = ids
        self.dimension = int(manifest["model"]["dimension"])
        self.index_type: str = manifest["index"]["type"]
        self._brand_codes: np.ndarray | None = None
        self._brand_lookup: dict[str, int] | None = None

    @classmethod
    def load(
        cls,
        config: AppConfig,
        locale: str,
        *,
        path: Path | None = None,
        verify_checksums: bool | None = None,
    ) -> SemanticIndex:
        """Load and validate the index of ``locale`` (no re-encoding)."""
        import faiss

        path = path or semantic_dir(config, locale)
        manifest = read_manifest(path)
        if manifest.get("locale") != locale:
            raise SemanticIndexCorruptedError(
                f"{path} holds locale {manifest.get('locale')!r}, not {locale!r}"
            )
        check_compatibility(manifest, config)
        verify = (
            config.semantic.verify_checksums_on_load
            if verify_checksums is None
            else verify_checksums
        )
        validate_files(path, manifest, verify_checksums=verify)
        try:
            index = faiss.read_index(str(path / INDEX_FILE))
            ids = pq.read_table(path / IDS_FILE)
        except (RuntimeError, OSError, pa.ArrowException) as exc:
            raise SemanticIndexCorruptedError(f"cannot load semantic index {path}: {exc}") from exc
        loaded = cls(path, manifest, index, ids)
        loaded.validate()
        return loaded

    def validate(self) -> None:
        """Cross-check FAISS, id mapping, embeddings file and manifest."""
        n = self.manifest.get("stats", {}).get("documents")
        problems = []
        if self.index.ntotal != n or self.ids.num_rows != n:
            problems.append(f"vector count (faiss {self.index.ntotal}, ids {self.ids.num_rows})")
        if self.index.d != self.dimension:
            problems.append(f"dimension {self.index.d} != {self.dimension}")
        emb = np.load(self.path / EMBEDDINGS_FILE, mmap_mode="r")
        if emb.shape != (n, self.dimension) or emb.dtype != np.float32:
            problems.append(f"embeddings shape {emb.shape} {emb.dtype}")
        del emb
        if problems:
            raise SemanticIndexCorruptedError(
                f"semantic index {self.path} is inconsistent: {'; '.join(problems)}"
            )

    def product_ids(self, vector_ids: np.ndarray | list[int]) -> list[str]:
        """Product ids of ``vector_ids`` (the stable vector-id -> product mapping)."""
        return self.ids["product_id"].take(np.asarray(vector_ids, dtype=np.int64)).to_pylist()

    def embeddings(self) -> np.ndarray:
        """Memory-mapped float32 unit vectors (row = vector id)."""
        return np.load(self.path / EMBEDDINGS_FILE, mmap_mode="r")

    @property
    def n_docs(self) -> int:
        """Number of indexed products."""
        return int(self.index.ntotal)

    @property
    def fingerprint(self) -> str:
        """Short identifier of this build (hash of its file checksums)."""
        blob = json.dumps(self.manifest.get("files", {}), sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:16]

    def brand_ids(self, brand_keys: list[str]) -> np.ndarray:
        """Vector ids of products whose normalised brand is in ``brand_keys``."""
        if self._brand_codes is None:
            encoded = pc.dictionary_encode(self.ids["brand_key"]).combine_chunks()
            codes = pc.fill_null(encoded.indices.cast("int64"), -1)
            self._brand_codes = codes.to_numpy(zero_copy_only=False)
            self._brand_lookup = {v: i for i, v in enumerate(encoded.dictionary.to_pylist())}
        assert self._brand_lookup is not None
        codes = [self._brand_lookup[k] for k in brand_keys if k in self._brand_lookup]
        return np.flatnonzero(np.isin(self._brand_codes, codes)).astype(np.int64)

    def search(
        self, queries: np.ndarray, k: int, *, allowed_ids: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Top-``k`` ``(scores, vector_ids)`` per query row, ties broken by vector id.

        FAISS does not define an order among equal scores, so a few extra neighbours
        are fetched and re-sorted by ``(-score, vector_id)`` before cutting to ``k``.
        Missing results (``k`` > candidates) are padded with id ``-1``.
        """
        return search_index(self.index, queries, k, allowed_ids=allowed_ids)


def search_index(
    index: Any, queries: np.ndarray, k: int, *, allowed_ids: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic top-``k`` inner-product search on any FAISS index (see above)."""
    import faiss

    queries = np.ascontiguousarray(queries, dtype=np.float32)
    nq = queries.shape[0]
    if k <= 0 or nq == 0 or index.ntotal == 0:
        return np.zeros((nq, 0), np.float32), np.zeros((nq, 0), np.int64)
    fetch = min(index.ntotal, k + 16)
    params = None
    if allowed_ids is not None:
        if len(allowed_ids) == 0:
            return np.zeros((nq, 0), np.float32), np.zeros((nq, 0), np.int64)
        params = faiss.SearchParameters(sel=faiss.IDSelectorBatch(allowed_ids.astype(np.int64)))
    scores, ids = index.search(queries, fetch, params=params)
    return _tie_sort(scores, ids, k)


def _tie_sort(scores: np.ndarray, ids: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Order each row by ``(-score, id)`` with missing (-1) last; keep ``k`` columns."""
    out_s = np.empty((scores.shape[0], min(k, scores.shape[1])), np.float32)
    out_i = np.empty_like(out_s, dtype=np.int64)
    for row in range(scores.shape[0]):
        valid = ids[row] >= 0
        s, i = scores[row][valid], ids[row][valid]
        order = np.lexsort((i, -s))[: out_s.shape[1]]
        out_s[row, :] = -np.inf
        out_i[row, :] = -1
        out_s[row, : len(order)] = s[order]
        out_i[row, : len(order)] = i[order]
    return out_s, out_i


def inspect_semantic_index(
    config: AppConfig, locale: str, *, verify_checksums: bool = False
) -> dict[str, Any]:
    """Manifest plus validation status, without keeping the index loaded."""
    path = semantic_dir(config, locale)
    report: dict[str, Any] = {"locale": locale, "path": str(path)}
    try:
        manifest = read_manifest(path)
        report["manifest"] = {k: v for k, v in manifest.items() if k != "files"}
        report["files"] = {k: v["bytes"] for k, v in manifest.get("files", {}).items()}
        report["index_bytes"] = sum(report["files"].values())
        check_compatibility(manifest, config)
        validate_files(path, manifest, verify_checksums=verify_checksums)
        report["status"] = "ok (checksums verified)" if verify_checksums else "ok"
    except SemanticIndexNotFoundError:
        report["status"] = "missing"
    except SemanticIndexIncompatibleError as exc:
        report["status"] = f"incompatible: {exc}"
    except SemanticIndexError as exc:
        report["status"] = f"corrupted: {exc}"
    work = work_dir(config, locale)
    if work.exists():
        plan_path = work / PLAN_FILE
        done = len(list(work.glob("chunk-*.npy")))
        total = (
            json.loads(plan_path.read_text(encoding="utf-8"))["chunks"]
            if plan_path.is_file()
            else None
        )
        report["interrupted_build"] = {"path": str(work), "chunks_done": done, "chunks": total}
    return report
