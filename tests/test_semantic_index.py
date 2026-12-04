"""E5 encoding wrapper and FAISS semantic indexes (tiny catalogue, stand-in encoder)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from src.retrieval import semantic_index as si
from src.retrieval.embedding import (
    EmbeddingError,
    TextEmbedder,
    check_normalised,
    l2_normalise,
)
from src.retrieval.semantic_index import (
    SemanticBuildStoppedError,
    SemanticIndex,
    SemanticIndexCorruptedError,
    SemanticIndexError,
    SemanticIndexIncompatibleError,
    SemanticIndexNotFoundError,
    build_semantic_index,
    expected_signature,
    index_from_embeddings,
    inspect_semantic_index,
    request_stop,
    search_index,
    semantic_dir,
    stop_file,
    work_dir,
)
from src.utils.config import AppConfig
from tests.semantic_fixtures import (
    DIM,
    BrokenBackend,
    HashingBackend,
    fake_embedder,
    semantic_config,
)


@pytest.fixture
def cfg(config: AppConfig, tmp_path: Path) -> AppConfig:
    return semantic_config(config, tmp_path)


@pytest.fixture
def built(cfg: AppConfig) -> AppConfig:
    for locale in cfg.retrieval.locales:
        build_semantic_index(cfg, locale, embedder=fake_embedder(cfg))
    return cfg


# --------------------------------------------------------------------------- #
# Encoder wrapper
# --------------------------------------------------------------------------- #
def test_e5_prefixes_are_applied(cfg: AppConfig) -> None:
    backend = HashingBackend()
    embedder = fake_embedder(cfg, backend)
    embedder.encode_queries(["usb cable"])
    embedder.encode_passages(["USB C Cable | Anker"])
    assert backend.calls == [["query: usb cable"], ["passage: USB C Cable | Anker"]]


def test_output_is_float32_unit_norm_with_reported_dimension(cfg: AppConfig) -> None:
    embedder = fake_embedder(cfg)  # backend output is deliberately not normalised
    vectors = embedder.encode_passages(["a b c", "wireless headphones", ""])
    assert vectors.shape == (3, DIM) and vectors.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-6)
    assert embedder.signature["dimension"] == DIM
    assert embedder.signature["normalisation"] == "l2"


def test_batch_size_is_passed_and_empty_input_skips_the_model(cfg: AppConfig) -> None:
    backend = HashingBackend()
    embedder = fake_embedder(cfg, backend)
    embedder.encode_passages(["x"] * 5, batch_size=2)
    assert backend.kwargs[-1]["batch_size"] == 2
    embedder.encode_passages(["x"])
    assert backend.kwargs[-1]["batch_size"] == cfg.semantic.encode_batch_size
    calls = len(backend.calls)
    assert embedder.encode_queries([]).shape == (0, DIM)
    assert len(backend.calls) == calls


def test_bad_encoder_output_is_rejected(cfg: AppConfig) -> None:
    with pytest.raises(EmbeddingError, match="NaN"):
        TextEmbedder(BrokenBackend(), cfg.embedding, cfg.semantic).encode_queries(["x"])
    with pytest.raises(EmbeddingError, match="shape"):
        check_normalised(np.ones((2, 3), np.float32), DIM)
    with pytest.raises(EmbeddingError, match="normalised"):
        check_normalised(np.full((1, DIM), 2.0, np.float32), DIM)
    with pytest.raises(EmbeddingError, match="float32"):
        check_normalised(np.ones((1, DIM)), DIM)
    zero = l2_normalise(np.zeros((1, 4)))
    assert zero.dtype == np.float32 and not zero.any()


# --------------------------------------------------------------------------- #
# Building and persistence
# --------------------------------------------------------------------------- #
def test_locale_indexes_are_separate_with_stable_id_mapping(built: AppConfig) -> None:
    ids = {loc: SemanticIndex.load(built, loc) for loc in ("us", "es", "jp")}
    assert ids["us"].product_ids(range(7)) == ["U1", "U2", "U3", "U4", "U5", "U6", "U7"]
    assert ids["es"].product_ids([0, 1, 2]) == ["E1", "E2", "U1"]
    assert ids["jp"].product_ids([2]) == ["J3"]
    assert {loc: i.n_docs for loc, i in ids.items()} == {"us": 7, "es": 3, "jp": 3}
    assert ids["jp"].index_type == "sq_fp16" and ids["us"].index_type == "flat"
    # placeholder brand removed from the mapping (as in the BM25 documents)
    assert ids["us"].ids["brand"].to_pylist()[1] is None


def test_embeddings_match_a_fresh_encoding_in_catalogue_order(built: AppConfig) -> None:
    index = SemanticIndex.load(built, "es")
    expected = fake_embedder(built).encode_passages(
        ["Zapatillas Nike Running Hombre | Nike | Negro | Suela de goma"]
    )
    np.testing.assert_allclose(index.embeddings()[0], expected[0], atol=1e-6)


def test_manifest_records_model_corpus_and_checksums(built: AppConfig) -> None:
    manifest = si.read_manifest(semantic_dir(built, "us"))
    model = manifest["model"]
    assert model["model_name"] == built.embedding.model_name
    assert model["model_revision"] == built.semantic.model_revision
    assert model["dimension"] == DIM and model["normalisation"] == "l2"
    assert model["passage_prefix"] == "passage: " and model["query_prefix"] == "query: "
    assert manifest["corpus"]["fields"] == list(built.retrieval.corpus.fields)
    assert manifest["index"]["type"] == "flat" and manifest["index"]["exact"]
    assert manifest["stats"]["documents"] == 7 and manifest["stats"]["duplicate_keys_skipped"] == 1
    assert set(manifest["files"]) == {"index.faiss", "ids.parquet", "embeddings.npy"}
    assert all(len(f["sha256"]) == 64 for f in manifest["files"].values())
    assert "created_at" in manifest["build"]
    report = inspect_semantic_index(built, "us", verify_checksums=True)
    assert report["status"] == "ok (checksums verified)"


def test_build_leaves_no_work_or_temporary_directories(built: AppConfig) -> None:
    root = built.semantic.index_dir
    assert sorted(p.name for p in root.iterdir()) == [".work", "es", "jp", "us"]
    assert list((root / ".work").iterdir()) == []


def test_missing_index_and_wrong_locale(cfg: AppConfig, built: AppConfig) -> None:
    other = replace(cfg, semantic=replace(cfg.semantic, index_dir=cfg.semantic.index_dir / "x"))
    with pytest.raises(SemanticIndexNotFoundError):
        SemanticIndex.load(other, "us")
    assert inspect_semantic_index(other, "us")["status"] == "missing"
    with pytest.raises(SemanticIndexCorruptedError, match="locale"):
        SemanticIndex.load(built, "us", path=semantic_dir(built, "es"))


def test_incompatible_model_or_corpus_is_rejected(built: AppConfig) -> None:
    other_model = replace(built, semantic=replace(built.semantic, model_revision="0" * 40))
    with pytest.raises(SemanticIndexIncompatibleError, match="model"):
        SemanticIndex.load(other_model, "us")
    other_fields = replace(
        built,
        retrieval=replace(
            built.retrieval,
            corpus=replace(built.retrieval.corpus, fields=("product_title",)),
        ),
    )
    with pytest.raises(SemanticIndexIncompatibleError, match="corpus"):
        SemanticIndex.load(other_fields, "us")
    assert inspect_semantic_index(other_model, "us")["status"].startswith("incompatible")


def test_checksum_and_size_failures_are_detected(built: AppConfig) -> None:
    path = semantic_dir(built, "us") / "embeddings.npy"
    data = bytearray(path.read_bytes())
    data[-1] ^= 0xFF  # same size, different content
    path.write_bytes(bytes(data))
    SemanticIndex.load(built, "us", verify_checksums=False)  # size check passes
    with pytest.raises(SemanticIndexCorruptedError, match="checksum"):
        SemanticIndex.load(built, "us", verify_checksums=True)
    (semantic_dir(built, "es") / "ids.parquet").write_bytes(b"truncated")
    with pytest.raises(SemanticIndexCorruptedError, match="bytes"):
        SemanticIndex.load(built, "es")
    (semantic_dir(built, "jp") / "manifest.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(SemanticIndexCorruptedError, match="manifest"):
        SemanticIndex.load(built, "jp")


def test_inconsistent_manifest_counts_are_detected(built: AppConfig) -> None:
    path = semantic_dir(built, "us") / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["stats"]["documents"] = 8
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(SemanticIndexCorruptedError, match="vector count"):
        SemanticIndex.load(built, "us")


def test_interrupted_build_keeps_old_index_and_resumes(built: AppConfig) -> None:
    before = si.read_manifest(semantic_dir(built, "us"))["files"]
    # rebuild with a different chunking: the encoder fails on the third chunk (U7)
    cfg = replace(built, semantic=replace(built.semantic, chunk_size=2))
    failing = HashingBackend(fail_on="Wireless Mouse")
    with pytest.raises(RuntimeError, match="simulated"):
        build_semantic_index(cfg, "us", embedder=fake_embedder(cfg, failing))
    assert si.read_manifest(semantic_dir(cfg, "us"))["files"] == before  # untouched
    work = work_dir(cfg, "us")
    assert sorted(p.name for p in work.glob("chunk-*.npy")) == [
        "chunk-00000.npy",
        "chunk-00001.npy",
        "chunk-00002.npy",
    ]
    assert inspect_semantic_index(cfg, "us")["interrupted_build"]["chunks"] == 4
    # resume: only the missing chunk (U7) is encoded
    backend = HashingBackend()
    report = build_semantic_index(cfg, "us", embedder=fake_embedder(cfg, backend))
    assert backend.calls == [["passage: Wireless Mouse | Logitech | Gray"]]
    assert report.documents == 7 and not work.exists()
    assert SemanticIndex.load(cfg, "us").manifest["stats"]["chunks"] == 4


def test_corrupt_chunk_is_reencoded_and_fresh_discards_chunks(cfg: AppConfig) -> None:
    failing = HashingBackend(fail_on="Wireless Mouse")
    with pytest.raises(RuntimeError):
        build_semantic_index(cfg, "us", embedder=fake_embedder(cfg, failing))
    work = work_dir(cfg, "us")
    np.save(work / "chunk-00000.npy", np.zeros((1, DIM), np.float32))  # wrong row count
    backend = HashingBackend()
    build_semantic_index(cfg, "us", embedder=fake_embedder(cfg, backend))
    assert len(backend.calls) == 2  # chunk 0 re-encoded + the missing chunk 2
    with pytest.raises(RuntimeError):
        build_semantic_index(cfg, "es", embedder=fake_embedder(cfg, HashingBackend(fail_on="Sony")))
    backend = HashingBackend()
    build_semantic_index(cfg, "es", embedder=fake_embedder(cfg, backend), fresh=True)
    assert len(backend.calls) == 1 and len(backend.calls[0]) == 3


def test_stale_work_directories_are_removed(cfg: AppConfig) -> None:
    stale = cfg.semantic.index_dir / ".work" / "us-000000000000"
    stale.mkdir(parents=True)
    (stale / "chunk-00000.npy").write_bytes(b"old")
    build_semantic_index(cfg, "us", embedder=fake_embedder(cfg))
    assert not stale.exists()


def test_unnormalised_chunk_is_refused_at_finalisation(cfg: AppConfig) -> None:
    with pytest.raises(RuntimeError):
        build_semantic_index(
            cfg, "us", embedder=fake_embedder(cfg, HashingBackend(fail_on="Wireless Mouse"))
        )
    work = work_dir(cfg, "us")
    np.save(work / "chunk-00000.npy", np.full((3, DIM), 0.9, np.float32))
    # the shape is valid, so it is not re-encoded, but finalisation checks the norms
    with pytest.raises(SemanticIndexCorruptedError, match="chunk 0"):
        build_semantic_index(cfg, "us", embedder=fake_embedder(cfg))
    assert not semantic_dir(cfg, "us").exists()  # nothing was published


def test_failed_publish_restores_previous_index(
    built: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = si.read_manifest(semantic_dir(built, "es"))["files"]

    def boom(*args, **kwargs):
        raise SemanticIndexError("disk full")

    monkeypatch.setattr(si, "_finalise", boom)
    with pytest.raises(SemanticIndexError, match="disk full"):
        build_semantic_index(built, "es", embedder=fake_embedder(built))
    assert si.read_manifest(semantic_dir(built, "es"))["files"] == before
    assert not list(built.semantic.index_dir.glob(".es.building-*"))


def test_unknown_locale_is_refused(cfg: AppConfig) -> None:
    with pytest.raises(ValueError, match="locale"):
        build_semantic_index(cfg, "fr", embedder=fake_embedder(cfg))


def test_signature_does_not_depend_on_index_type(cfg: AppConfig) -> None:
    other = replace(
        cfg, semantic=replace(cfg.semantic, index_types=dict.fromkeys(("us", "es", "jp"), "flat"))
    )
    assert expected_signature(cfg) == expected_signature(other)


# --------------------------------------------------------------------------- #
# Search
# --------------------------------------------------------------------------- #
def test_nearest_neighbour_is_the_matching_product(built: AppConfig) -> None:
    index = SemanticIndex.load(built, "us")
    q = fake_embedder(built).encode_queries(["usb c cable fast charging"])
    scores, ids = index.search(q, 3)
    assert index.product_ids(ids[0][:1]) == ["U4"]
    assert np.all(np.diff(scores[0]) <= 0)


def test_ties_are_broken_by_vector_id_and_k_larger_than_corpus() -> None:
    vectors = l2_normalise(np.array([[1, 0], [0, 1], [1, 0], [1, 0], [0.6, 0.8]], np.float32))
    index = index_from_embeddings(vectors, "flat")
    scores, ids = search_index(index, np.array([[1, 0]], np.float32), 3)
    assert ids[0].tolist() == [0, 2, 3] and scores[0].tolist() == [1.0, 1.0, 1.0]
    _, ids = search_index(index, np.array([[1, 0]], np.float32), 10)
    assert ids.shape == (1, 5) and ids[0].tolist() == [0, 2, 3, 4, 1]
    _, empty_i = search_index(index, np.zeros((0, 2), np.float32), 3)
    assert empty_i.shape == (0, 0)
    assert search_index(index, np.array([[1, 0]], np.float32), 0)[1].shape == (1, 0)


def test_allowed_ids_restrict_the_search() -> None:
    vectors = l2_normalise(np.array([[1, 0], [0.9, 0.1], [0, 1]], np.float32))
    index = index_from_embeddings(vectors, "flat")
    _, ids = search_index(index, np.array([[1, 0]], np.float32), 3, allowed_ids=np.array([2]))
    assert ids[0].tolist() == [2, -1, -1]  # padded: fewer allowed vectors than k
    _, ids = search_index(
        index, np.array([[1, 0]], np.float32), 3, allowed_ids=np.array([], np.int64)
    )
    assert ids.shape == (1, 0)


def test_fp16_index_agrees_with_exact_on_rankings() -> None:
    rng = np.random.default_rng(0)
    vectors = l2_normalise(rng.normal(size=(500, DIM)))
    queries = l2_normalise(rng.normal(size=(20, DIM)))
    _, exact = search_index(index_from_embeddings(vectors, "flat"), queries, 10)
    _, approx = search_index(index_from_embeddings(vectors, "sq_fp16"), queries, 10)
    overlap = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(exact, approx, strict=True)])
    assert overlap >= 0.95
    with pytest.raises(ValueError, match="index type"):
        index_from_embeddings(vectors, "hnsw")


def test_brand_ids_follow_normalised_brand_keys(built: AppConfig) -> None:
    index = SemanticIndex.load(built, "us")
    assert index.brand_ids(["sony", "anker"]).tolist() == [0, 3]
    assert index.brand_ids(["unknown"]).tolist() == []


class StopAfterFirstChunk(HashingBackend):
    """Requests a controlled stop while the first chunk is being encoded."""

    def __init__(self, config: AppConfig, locale: str) -> None:
        super().__init__()
        self.config, self.locale = config, locale

    def encode(self, sentences, **kwargs):
        if not self.calls:
            request_stop(self.config, self.locale)
        return super().encode(sentences, **kwargs)


def test_controlled_stop_keeps_chunks_and_resume_reuses_them(built: AppConfig) -> None:
    before = si.read_manifest(semantic_dir(built, "us"))["files"]
    cfg = replace(built, semantic=replace(built.semantic, chunk_size=2))  # 4 chunks
    backend = StopAfterFirstChunk(cfg, "us")
    with pytest.raises(SemanticBuildStoppedError, match="1/4 chunks finished"):
        build_semantic_index(cfg, "us", embedder=fake_embedder(cfg, backend))
    assert len(backend.calls) == 1  # the chunk in progress finished; no other started
    assert not stop_file(cfg, "us").exists()  # the request was consumed
    work = work_dir(cfg, "us")
    kept = np.load(work / "chunk-00000.npy")
    assert kept.shape == (2, DIM)
    # the previously published index is untouched and still loads
    assert si.read_manifest(semantic_dir(cfg, "us"))["files"] == before
    assert SemanticIndex.load(built, "us", verify_checksums=True).n_docs == 7
    resumed = HashingBackend()
    build_semantic_index(cfg, "us", embedder=fake_embedder(cfg, resumed))
    assert len(resumed.calls) == 3  # chunks 1-3 only; chunk 0 was reused
    build = SemanticIndex.load(cfg, "us").manifest["build"]
    assert [r["chunk"] for r in build["chunk_log"]] == [0, 1, 2, 3]
    assert build["chunks_encoded_more_than_once"] == []
    np.testing.assert_array_equal(SemanticIndex.load(cfg, "us").embeddings()[:2], kept)


def test_stale_stop_request_is_ignored_by_a_new_build(cfg: AppConfig) -> None:
    request_stop(cfg, "es")
    build_semantic_index(cfg, "es", embedder=fake_embedder(cfg))
    assert not stop_file(cfg, "es").exists()
