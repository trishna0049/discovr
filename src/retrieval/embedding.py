"""Text encoders for semantic retrieval (multilingual E5 by default).

E5 models were trained with instruction prefixes: queries must be encoded as
``"query: <text>"`` and documents as ``"passage: <text>"``. The prefixes come from
``embedding.query_prefix`` / ``embedding.passage_prefix`` and are applied here only,
via :meth:`EmbeddingConfig.format_query` / :meth:`EmbeddingConfig.format_passage`.

Every embedding leaving this module is float32 and L2-normalised, so the inner
product used by the FAISS indexes equals cosine similarity. Normalisation is
*checked* (:func:`check_normalised`), not assumed.

The encoder behind :class:`TextEmbedder` is anything implementing
:class:`EncoderBackend`; tests use a deterministic in-process stand-in, so no
model download or network access is needed to test the pipeline.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

import numpy as np

from src.utils.config import AppConfig, EmbeddingConfig, SemanticConfig
from src.utils.logger import get_logger

logger = get_logger(__name__)

NORM_TOLERANCE = 1e-3


class EmbeddingError(RuntimeError):
    """The encoder produced unusable output (wrong shape, non-finite, not normalised)."""


@runtime_checkable
class EncoderBackend(Protocol):
    """Minimal interface of a sentence encoder (``sentence_transformers`` compatible)."""

    def encode(self, sentences: list[str], **kwargs: Any) -> Any:
        """Embed ``sentences``; returns an array of shape ``(len(sentences), dim)``."""

    def get_sentence_embedding_dimension(self) -> int | None:
        """Embedding dimensionality."""


def l2_normalise(vectors: np.ndarray) -> np.ndarray:
    """Return float32 row-normalised ``vectors`` (all-zero rows stay zero)."""
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 0)


def check_normalised(vectors: np.ndarray, dim: int, *, tolerance: float = NORM_TOLERANCE) -> None:
    """Raise :class:`EmbeddingError` unless ``vectors`` is finite, ``(n, dim)`` and unit-norm."""
    if vectors.ndim != 2 or vectors.shape[1] != dim:
        raise EmbeddingError(f"expected embeddings of shape (n, {dim}), got {vectors.shape}")
    if vectors.dtype != np.float32:
        raise EmbeddingError(f"expected float32 embeddings, got {vectors.dtype}")
    if vectors.size and not np.all(np.isfinite(vectors)):
        raise EmbeddingError("embeddings contain NaN or infinite values")
    if vectors.size:
        deviation = float(np.max(np.abs(np.linalg.norm(vectors, axis=1) - 1.0)))
        if deviation > tolerance:
            raise EmbeddingError(f"embeddings are not L2-normalised (max |norm-1| = {deviation})")


def model_signature(embedding: EmbeddingConfig, semantic: SemanticConfig) -> dict[str, Any]:
    """Everything that determines a product embedding; stored in index manifests."""
    return {
        "model_name": embedding.model_name,
        "model_revision": semantic.model_revision,
        "query_prefix": embedding.query_prefix,
        "passage_prefix": embedding.passage_prefix,
        "max_seq_length": semantic.max_seq_length,
        "normalisation": "l2",
        "similarity": "inner_product (cosine on unit vectors)",
        "dtype": "float32",
    }


class TextEmbedder:
    """Prefix, encode and L2-normalise queries and passages."""

    def __init__(
        self,
        backend: EncoderBackend,
        embedding: EmbeddingConfig,
        semantic: SemanticConfig,
    ) -> None:
        getter = getattr(backend, "get_embedding_dimension", None)  # sentence-transformers >= 6
        dim = getter() if callable(getter) else backend.get_sentence_embedding_dimension()
        if not dim:
            raise EmbeddingError("encoder does not report an embedding dimension")
        self.backend = backend
        self.embedding = embedding
        self.semantic = semantic
        self.dimension = int(dim)

    @property
    def signature(self) -> dict[str, Any]:
        """Model identity + settings, with the measured dimension."""
        return {**model_signature(self.embedding, self.semantic), "dimension": self.dimension}

    def encode_passages(self, texts: Sequence[str], batch_size: int | None = None) -> np.ndarray:
        """Embed product documents (``passage:`` prefix)."""
        return self._encode([self.embedding.format_passage(t) for t in texts], batch_size)

    def encode_queries(self, texts: Sequence[str], batch_size: int | None = None) -> np.ndarray:
        """Embed search queries (``query:`` prefix)."""
        return self._encode([self.embedding.format_query(t) for t in texts], batch_size)

    def _encode(self, inputs: list[str], batch_size: int | None) -> np.ndarray:
        if not inputs:
            return np.zeros((0, self.dimension), dtype=np.float32)
        raw = self.backend.encode(
            inputs,
            batch_size=batch_size or self.semantic.encode_batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        raw = np.asarray(raw)
        if raw.ndim != 2 or raw.shape[0] != len(inputs):
            raise EmbeddingError(f"encoder returned shape {raw.shape} for {len(inputs)} inputs")
        if not np.all(np.isfinite(raw)):
            raise EmbeddingError("encoder returned NaN or infinite values")
        vectors = l2_normalise(raw)  # idempotent; guarantees float32 unit rows
        check_normalised(vectors, self.dimension)
        return vectors


def set_torch_threads(threads: int) -> None:
    """Limit intra-op CPU threads (measured best: 4 per process on the dev machine)."""
    os.environ.setdefault("OMP_NUM_THREADS", str(threads))
    try:
        import torch
    except ImportError:  # pragma: no cover - torch is part of the semantic extra
        return
    torch.set_num_threads(threads)


def load_sentence_transformer(config: AppConfig) -> EncoderBackend:
    """Load the pinned ``embedding.model_name`` revision on CPU from the local cache.

    The model is looked up in ``embedding.cache_dir`` first; it is downloaded only if
    it is not cached yet.
    """
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "semantic retrieval needs the 'semantic' extra: pip install -e '.[semantic]'"
        ) from exc
    set_torch_threads(config.semantic.torch_threads)
    kwargs: dict[str, Any] = {
        "cache_folder": str(config.embedding.cache_dir),
        "revision": config.semantic.model_revision,
        "device": "cpu",
    }
    try:
        model = SentenceTransformer(config.embedding.model_name, local_files_only=True, **kwargs)
    except OSError:
        logger.info("model %s not cached; downloading", config.embedding.model_name)
        model = SentenceTransformer(config.embedding.model_name, **kwargs)
    model.max_seq_length = config.semantic.max_seq_length
    model.eval()
    return model


def load_embedder(config: AppConfig, backend: EncoderBackend | None = None) -> TextEmbedder:
    """A :class:`TextEmbedder` over ``backend`` (default: the configured E5 model)."""
    return TextEmbedder(
        backend if backend is not None else load_sentence_transformer(config),
        config.embedding,
        config.semantic,
    )
