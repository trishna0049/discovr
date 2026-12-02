"""BM25 index building, persistence, validation and loading (one index per locale).

On-disk layout (``models/bm25/<locale>/``, git-ignored)::

    manifest.json        format version, tokenizer + corpus settings, source-file identity,
                         statistics, build time/memory, file sizes and SHA-256 checksums
    indptr.npy           int64  [V+1]   CSR offsets per term
    postings_doc.npy     int32  [nnz]   document ids (ascending within each term)
    postings_tf.npy      uint16 [nnz]   term frequencies
    doc_len.npy          int32  [N]     document lengths in terms
    term_hash.npy        uint64 [V]     sorted 64-bit BLAKE2b hashes of the terms
    term_id.npy          int32  [V]     term id for each sorted hash
    terms.txt                           terms in id order (inspection only; not loaded)
    docs.parquet                        doc_id order: product_id, title, brand, brand_key

Building is chunked: each batch of products is tokenised, its postings sorted and
written to a temporary file; the chunks are then scattered into memory-mapped final
arrays. Peak memory is bounded by one chunk plus the term dictionary.

Publishing is atomic: everything is written to ``.<locale>.building-<pid>/`` and only
swapped into place once complete; a failed build leaves the previous index intact.

Loading memory-maps the arrays (pages are read on demand) and validates the manifest:
format version, tokenizer/corpus settings, source-file identity, file sizes and array
shapes (optionally SHA-256 checksums). Problems raise :class:`IndexNotFoundError`,
:class:`IndexCorruptedError` or :class:`IndexIncompatibleError`.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import shutil
import time
from array import array
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from src.retrieval.bm25 import BM25Scorer
from src.retrieval.corpus import CorpusStats, iter_locale_documents, train_referenced_keys
from src.retrieval.tokenization import analyze, tokenizer_signature
from src.utils.config import AppConfig, BM25Params
from src.utils.logger import get_logger
from src.utils.memory import peak_memory_mb

logger = get_logger(__name__)

INDEX_FORMAT_VERSION = 1
MANIFEST = "manifest.json"
ARRAY_FILES = ("indptr", "postings_doc", "postings_tf", "doc_len", "term_hash", "term_id")
DOCS_FILE = "docs.parquet"
TERMS_FILE = "terms.txt"
_TF_MAX = np.iinfo(np.uint16).max


class BM25IndexError(RuntimeError):
    """Base class for index problems."""


class IndexNotFoundError(BM25IndexError):
    """No index has been built for the locale."""


class IndexCorruptedError(BM25IndexError):
    """Index files are missing, truncated or inconsistent."""


class IndexIncompatibleError(BM25IndexError):
    """The index was built with a different format, tokenizer, corpus or source file."""


def term_hash(term: str) -> int:
    """Stable 64-bit hash of a term (BLAKE2b, 8-byte digest)."""
    return int.from_bytes(hashlib.blake2b(term.encode("utf-8"), digest_size=8).digest(), "little")


def _file_identity(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {"name": path.name, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def expected_signature(config: AppConfig) -> dict[str, Any]:
    """Settings an index must have been built with to be compatible."""
    retrieval = config.retrieval
    signature: dict[str, Any] = {
        "format_version": INDEX_FORMAT_VERSION,
        "tokenizer": tokenizer_signature(retrieval.tokenization),
        "corpus": {
            "fields": list(retrieval.corpus.fields),
            "product_scope": retrieval.corpus.product_scope,
        },
        "source": {"products": _file_identity(config.data.outputs.esci_products)},
    }
    if retrieval.corpus.product_scope == "train_referenced":
        signature["source"]["examples"] = _file_identity(config.data.outputs.esci_examples)
    return signature


def locale_dir(config: AppConfig, locale: str) -> Path:
    """Directory of the index for ``locale``."""
    return config.retrieval.index.dir / locale


# --------------------------------------------------------------------------- #
# Building
# --------------------------------------------------------------------------- #
@dataclass
class BuildReport:
    """Summary of one index build."""

    locale: str
    path: Path
    documents: int
    vocabulary_size: int
    postings: int
    seconds: float
    peak_memory_mb: float | None
    index_bytes: int


def build_index(config: AppConfig, locale: str) -> BuildReport:
    """Build the BM25 index for ``locale`` from the processed catalogue (atomic)."""
    if locale not in config.retrieval.locales:
        raise ValueError(f"locale {locale!r} is not in retrieval.locales")
    retrieval = config.retrieval
    final = locale_dir(config, locale)
    final.parent.mkdir(parents=True, exist_ok=True)
    tmp = final.parent / f".{locale}.building-{os.getpid()}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    start = time.perf_counter()
    try:
        allowed = None
        if retrieval.corpus.product_scope == "train_referenced":
            allowed = train_referenced_keys(config.data.outputs.esci_examples)
        stats = CorpusStats()
        manifest = _build_into(config, locale, tmp, stats, allowed)
        manifest["build"] = {
            "seconds": round(time.perf_counter() - start, 1),
            "process_peak_memory_mb": round(peak_memory_mb() or 0),
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        (tmp / MANIFEST).write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        _publish(tmp, final)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    size = sum(f.stat().st_size for f in final.iterdir())
    logger.info(
        "BM25 index %s built: %s docs in %.1f s",
        locale,
        f"{manifest['stats']['documents']:,}",
        manifest["build"]["seconds"],
    )
    return BuildReport(
        locale=locale,
        path=final,
        documents=manifest["stats"]["documents"],
        vocabulary_size=manifest["stats"]["vocabulary_size"],
        postings=manifest["stats"]["postings"],
        seconds=manifest["build"]["seconds"],
        peak_memory_mb=manifest["build"]["process_peak_memory_mb"],
        index_bytes=size,
    )


def _build_into(
    config: AppConfig,
    locale: str,
    out: Path,
    stats: CorpusStats,
    allowed: set[tuple[str, str]] | None,
) -> dict[str, Any]:
    retrieval = config.retrieval
    tok_cfg = retrieval.tokenization
    vocab: dict[str, int] = {}
    doc_len = array("i")
    chunk_paths: list[Path] = []
    docs_schema = pa.schema(
        [
            ("product_id", pa.string()),
            ("title", pa.string()),
            ("brand", pa.string()),
            ("brand_key", pa.string()),
        ]
    )
    writer = pq.ParquetWriter(out / DOCS_FILE, docs_schema, compression="zstd")
    doc_id = 0
    try:
        for batch in iter_locale_documents(
            config.data.outputs.esci_products,
            locale,
            retrieval.corpus,
            retrieval.index.build_batch_size,
            stats,
            allowed,
        ):
            terms_col, docs_col, tf_col = array("i"), array("i"), array("I")
            for text in batch.texts:
                counts = Counter(analyze(text, tok_cfg))
                doc_len.append(sum(counts.values()))
                for term, tf in counts.items():
                    tid = vocab.get(term)
                    if tid is None:
                        tid = vocab[term] = len(vocab)
                    terms_col.append(tid)
                    docs_col.append(doc_id)
                    tf_col.append(min(tf, _TF_MAX))
                doc_id += 1
            t = np.frombuffer(terms_col, dtype=np.dtype(terms_col.typecode)).astype(
                np.int32, copy=False
            )
            order = np.argsort(t, kind="stable")  # doc order preserved within a term
            chunk = out / f"chunk-{len(chunk_paths):04d}.npz"
            np.savez(
                chunk,
                terms=t[order],
                docs=np.frombuffer(docs_col, dtype=np.dtype(docs_col.typecode)).astype(
                    np.int32, copy=False
                )[order],
                tfs=np.frombuffer(tf_col, dtype=np.dtype(tf_col.typecode))[order].astype(np.uint16),
            )
            chunk_paths.append(chunk)
            writer.write_table(
                pa.table(
                    {
                        "product_id": batch.product_ids,
                        "title": batch.titles,
                        "brand": batch.brands,
                        "brand_key": batch.brand_keys,
                    },
                    schema=docs_schema,
                )
            )
            logger.debug("indexed %s %s documents", f"{doc_id:,}", locale)
    finally:
        writer.close()
    if doc_id == 0:
        raise BM25IndexError(f"no documents for locale {locale!r}")

    n_terms = len(vocab)
    df = np.zeros(n_terms, dtype=np.int64)
    for chunk in chunk_paths:
        with np.load(chunk) as data:
            df += np.bincount(data["terms"], minlength=n_terms)
    indptr = np.zeros(n_terms + 1, dtype=np.int64)
    np.cumsum(df, out=indptr[1:])
    nnz = int(indptr[-1])
    postings_doc = np.lib.format.open_memmap(
        out / "postings_doc.npy", mode="w+", dtype=np.int32, shape=(nnz,)
    )
    postings_tf = np.lib.format.open_memmap(
        out / "postings_tf.npy", mode="w+", dtype=np.uint16, shape=(nnz,)
    )
    cursor = indptr[:-1].copy()
    for chunk in chunk_paths:
        with np.load(chunk) as data:
            terms, docs, tfs = data["terms"], data["docs"], data["tfs"]
        counts = np.bincount(terms, minlength=n_terms)
        first = np.cumsum(counts) - counts  # first position of each term inside the chunk
        positions = cursor[terms] + (np.arange(len(terms)) - first[terms])
        postings_doc[positions] = docs
        postings_tf[positions] = tfs
        cursor += counts
        chunk.unlink()
    postings_doc.flush()
    postings_tf.flush()
    del postings_doc, postings_tf

    terms_in_order = list(vocab)  # insertion order == term id
    hashes = np.fromiter((term_hash(t) for t in terms_in_order), dtype=np.uint64, count=n_terms)
    order = np.argsort(hashes, kind="stable")
    sorted_hashes = hashes[order]
    if n_terms > 1 and np.any(sorted_hashes[1:] == sorted_hashes[:-1]):
        raise BM25IndexError("64-bit term hash collision; cannot build an unambiguous lookup")
    np.save(out / "indptr.npy", indptr)
    np.save(
        out / "doc_len.npy",
        np.frombuffer(doc_len, dtype=np.dtype(doc_len.typecode)).astype(np.int32, copy=False),
    )
    np.save(out / "term_hash.npy", sorted_hashes)
    np.save(out / "term_id.npy", order.astype(np.int32))
    (out / TERMS_FILE).write_text("\n".join(terms_in_order) + "\n", encoding="utf-8")
    del vocab

    lengths = np.frombuffer(doc_len, dtype=np.dtype(doc_len.typecode)).astype(np.int32, copy=False)
    manifest = expected_signature(config)
    manifest["locale"] = locale
    manifest["stats"] = {
        "documents": doc_id,
        "vocabulary_size": n_terms,
        "postings": nnz,
        "total_terms": int(lengths.sum()),
        "avg_doc_len": round(float(lengths.mean()), 3),
        "empty_documents": stats.empty_documents,
        "rows_in_locale": stats.rows_in_locale,
        "duplicate_keys_skipped": stats.duplicate_keys_skipped,
        "out_of_scope_skipped": stats.out_of_scope_skipped,
        "placeholder_brands_skipped": stats.placeholder_brands_skipped,
        "field_present": stats.field_present,
    }
    manifest["files"] = {
        f.name: {"bytes": f.stat().st_size, "sha256": _sha256(f)}
        for f in sorted(out.iterdir())
        if f.is_file()
    }
    return manifest


def _rename(src: Path, dst: Path, attempts: int = 20, delay: float = 0.25) -> None:
    """Rename a directory, retrying briefly on Windows sharing violations.

    Freshly written files can be locked for a moment by virus scanners/indexers or by
    memory maps not yet released; the rename is retried instead of failing the build.
    """
    for attempt in range(attempts):
        try:
            src.rename(dst)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            gc.collect()
            time.sleep(delay)


def _publish(tmp: Path, final: Path) -> None:
    """Swap ``tmp`` into ``final``; the old index is removed only after the swap."""
    gc.collect()  # release memory maps of the build before renaming on Windows
    old = final.parent / f".{final.name}.old-{os.getpid()}"
    if final.exists():
        _rename(final, old)
    try:
        _rename(tmp, final)
    except OSError:
        if old.exists() and not final.exists():
            _rename(old, final)  # restore the previous index
        raise
    if old.exists():
        shutil.rmtree(old, ignore_errors=True)


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def read_manifest(path: Path) -> dict[str, Any]:
    """Parse ``manifest.json`` of an index directory."""
    manifest_path = path / MANIFEST
    if not path.is_dir() or not manifest_path.is_file():
        raise IndexNotFoundError(f"no BM25 index at {path}; run scripts/build_bm25_index.py build")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise IndexCorruptedError(f"unreadable manifest {manifest_path}: {exc}") from exc
    if not isinstance(manifest, dict):
        raise IndexCorruptedError(f"manifest {manifest_path} is not a JSON object")
    return manifest


def check_compatibility(manifest: dict[str, Any], config: AppConfig) -> None:
    """Raise :class:`IndexIncompatibleError` if the index does not match the configuration."""
    expected = expected_signature(config)
    for key in ("format_version", "tokenizer", "corpus", "source"):
        if manifest.get(key) != expected[key]:
            raise IndexIncompatibleError(
                f"index {manifest.get('locale')!r} has {key}={manifest.get(key)!r}, current "
                f"configuration/data expects {expected[key]!r}; rebuild with "
                "scripts/build_bm25_index.py build --rebuild"
            )


class BM25Index:
    """A loaded, validated locale index (arrays are memory-mapped)."""

    def __init__(self, path: Path, manifest: dict[str, Any], params: BM25Params) -> None:
        self.path = path
        self.manifest = manifest
        self.locale: str = manifest["locale"]
        arrays = {name: np.load(path / f"{name}.npy", mmap_mode="r") for name in ARRAY_FILES}
        self._term_hash = arrays["term_hash"]
        self._term_id = arrays["term_id"]
        self.scorer = BM25Scorer(
            arrays["indptr"],
            arrays["postings_doc"],
            arrays["postings_tf"],
            arrays["doc_len"],
            params,
        )
        self.docs = pq.read_table(path / DOCS_FILE)
        self._brand_codes: np.ndarray | None = None
        self._brand_lookup: dict[str, int] | None = None

    @classmethod
    def load(
        cls, config: AppConfig, locale: str, *, verify_checksums: bool | None = None
    ) -> BM25Index:
        """Load and validate the index of ``locale``."""
        path = locale_dir(config, locale)
        manifest = read_manifest(path)
        check_compatibility(manifest, config)
        verify = (
            config.retrieval.index.verify_checksums_on_load
            if verify_checksums is None
            else verify_checksums
        )
        validate_files(path, manifest, verify_checksums=verify)
        try:
            index = cls(path, manifest, config.retrieval.bm25)
        except (OSError, ValueError, pa.ArrowException) as exc:
            raise IndexCorruptedError(f"cannot load index {path}: {exc}") from exc
        validate_shapes(index)
        return index

    @property
    def fingerprint(self) -> str:
        """Short identifier of this index build (hash of its file checksums)."""
        blob = json.dumps(self.manifest.get("files", {}), sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:16]

    @property
    def n_docs(self) -> int:
        """Number of documents."""
        return self.scorer.n_docs

    def term_ids(self, terms: list[str]) -> tuple[list[int], list[str]]:
        """Map terms to ids (repeats kept); returns ``(ids, unknown_terms)``."""
        ids: list[int] = []
        unknown: list[str] = []
        for term in terms:
            h = np.uint64(term_hash(term))
            pos = int(np.searchsorted(self._term_hash, h))
            if pos < len(self._term_hash) and self._term_hash[pos] == h:
                ids.append(int(self._term_id[pos]))
            else:
                unknown.append(term)
        return ids, unknown

    def brand_mask(self, brand_keys: list[str]) -> np.ndarray:
        """Boolean mask of documents whose brand key is in ``brand_keys``."""
        if self._brand_codes is None:
            encoded = pc.dictionary_encode(self.docs["brand_key"]).combine_chunks()
            codes = pc.fill_null(encoded.indices.cast("int64"), -1)  # -1 = no brand
            self._brand_codes = codes.to_numpy(zero_copy_only=False)
            self._brand_lookup = {v: i for i, v in enumerate(encoded.dictionary.to_pylist())}
        assert self._brand_lookup is not None
        codes = [self._brand_lookup[k] for k in brand_keys if k in self._brand_lookup]
        return np.isin(self._brand_codes, codes)


def validate_files(path: Path, manifest: dict[str, Any], *, verify_checksums: bool) -> None:
    """Check that every file listed in the manifest exists with the recorded size."""
    files = manifest.get("files")
    if not isinstance(files, dict):
        raise IndexCorruptedError(f"manifest of {path} lists no files")
    required = {f"{n}.npy" for n in ARRAY_FILES} | {DOCS_FILE}
    missing = sorted(required - set(files))
    if missing:
        raise IndexCorruptedError(f"manifest of {path} does not list {missing}")
    for name, info in files.items():
        file = path / name
        if not file.is_file():
            raise IndexCorruptedError(f"missing index file {file}")
        if file.stat().st_size != info.get("bytes"):
            raise IndexCorruptedError(
                f"{file} has {file.stat().st_size} bytes, expected {info.get('bytes')}"
            )
        if verify_checksums and _sha256(file) != info.get("sha256"):
            raise IndexCorruptedError(f"checksum mismatch for {file}")


def validate_shapes(index: BM25Index) -> None:
    """Cross-check array shapes against each other and the manifest."""
    s, stats = index.scorer, index.manifest.get("stats", {})
    problems = []
    if s.n_docs != stats.get("documents") or index.docs.num_rows != s.n_docs:
        problems.append("document count")
    if (
        s.vocabulary_size != stats.get("vocabulary_size")
        or len(index._term_hash) != s.vocabulary_size
    ):
        problems.append("vocabulary size")
    if int(s.indptr[-1]) != stats.get("postings"):
        problems.append("postings count")
    if len(index._term_hash) > 1 and not bool(np.all(index._term_hash[1:] > index._term_hash[:-1])):
        problems.append("term hashes not strictly sorted")
    if problems:
        raise IndexCorruptedError(f"index {index.path} is inconsistent: {', '.join(problems)}")


def inspect_index(
    config: AppConfig, locale: str, *, verify_checksums: bool = False
) -> dict[str, Any]:
    """Manifest plus validation status, without keeping the index loaded."""
    path = locale_dir(config, locale)
    report: dict[str, Any] = {"locale": locale, "path": str(path)}
    try:
        manifest = read_manifest(path)
        report["manifest"] = {k: v for k, v in manifest.items() if k != "files"}
        report["files"] = {k: v["bytes"] for k, v in manifest.get("files", {}).items()}
        report["index_bytes"] = sum(report["files"].values())
        check_compatibility(manifest, config)
        validate_files(path, manifest, verify_checksums=verify_checksums)
        validate_shapes(BM25Index(path, manifest, config.retrieval.bm25))
        report["status"] = "ok" + (" (checksums verified)" if verify_checksums else "")
    except BM25IndexError as exc:
        report["status"] = f"{type(exc).__name__}: {exc}"
    return report
