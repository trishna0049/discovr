"""Deterministic stand-in encoder for semantic-retrieval tests (no model, no network)."""

from __future__ import annotations

import hashlib
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from src.retrieval.embedding import TextEmbedder
from src.utils.config import AppConfig
from tests.retrieval_fixtures import retrieval_config

DIM = 64
_TOKEN = re.compile(r"\w+")


class HashingBackend:
    """Bag-of-words hashing encoder: texts sharing words get similar vectors.

    Records every input so tests can check prefixes and batching. Output is *not*
    normalised unless ``normalise`` is true, to exercise the embedder's own check.
    """

    def __init__(self, dim: int = DIM, *, normalise: bool = False, fail_on: str | None = None):
        self.dim = dim
        self.normalise = normalise
        self.fail_on = fail_on
        self.calls: list[list[str]] = []
        self.kwargs: list[dict[str, Any]] = []

    def get_sentence_embedding_dimension(self) -> int:
        return self.dim

    def encode(self, sentences: list[str], **kwargs: Any) -> np.ndarray:
        self.calls.append(list(sentences))
        self.kwargs.append(kwargs)
        out = np.zeros((len(sentences), self.dim), dtype=np.float64)
        for row, text in enumerate(sentences):
            if self.fail_on and self.fail_on in text:
                raise RuntimeError(f"simulated encoder failure on {text!r}")
            body = text.split(": ", 1)[-1].casefold()  # ignore the E5 prefix for similarity
            for token in _TOKEN.findall(body):
                h = int.from_bytes(hashlib.blake2b(token.encode(), digest_size=8).digest(), "big")
                out[row, h % self.dim] += 1.0 if (h >> 32) & 1 else -1.0
            if not body.strip() or not out[row].any():
                out[row, 0] = 1.0
        if self.normalise:
            out /= np.linalg.norm(out, axis=1, keepdims=True)
        return out * 3.0 if not self.normalise else out


class BrokenBackend(HashingBackend):
    """Returns NaNs to test output validation."""

    def encode(self, sentences: list[str], **kwargs: Any) -> np.ndarray:
        return np.full((len(sentences), self.dim), np.nan)


def semantic_config(config: AppConfig, tmp_path: Path, **semantic_changes: Any) -> AppConfig:
    """Tiny-catalogue config with a temporary semantic index directory."""
    cfg = retrieval_config(config, tmp_path)
    changes: dict[str, Any] = {
        "index_dir": tmp_path / "semantic",
        "chunk_size": 3,
        "build_workers": 1,
        "index_types": {"us": "flat", "es": "flat", "jp": "sq_fp16"},
        **semantic_changes,
    }
    semantic = replace(cfg.semantic, **changes)
    return replace(cfg, semantic=semantic)


def fake_embedder(config: AppConfig, backend: HashingBackend | None = None) -> TextEmbedder:
    """A :class:`TextEmbedder` over the hashing backend."""
    return TextEmbedder(backend or HashingBackend(), config.embedding, config.semantic)
