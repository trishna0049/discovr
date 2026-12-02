"""BM25 scoring over a compressed inverted index (NumPy, memory-map friendly).

Why not ``rank_bm25.BM25Okapi`` directly: it stores one Python ``Counter`` per
document and scores every document in a Python loop for every query term. Measured
on 100k US products it needed 99 ms per 3-term query (linear in corpus size, ≈ 1.2 s
for the 1.2M-product US catalogue) and its per-document dictionaries do not fit in
memory at full scale. This module implements the same formula over postings lists:

    score(q, d) = Σ_{t ∈ q} idf(t) · tf(t,d)·(k1 + 1) / (tf(t,d) + k1·(1 - b + b·|d|/avgdl))

Repeated query terms count repeatedly (as in rank-bm25). IDF variants:

* ``lucene`` (default): ``ln(1 + (N - df + 0.5) / (df + 0.5))`` — always positive;
* ``okapi``: rank-bm25's ``ln((N - df + 0.5) / (df + 0.5))`` with negative values
  replaced by ``0.25 * mean idf`` — used to verify this implementation against
  ``rank_bm25.BM25Okapi`` in the tests.

``k1``, ``b`` and the IDF variant are applied at query time, so changing them does
not require rebuilding the index.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from src.utils.config import BM25Params

OKAPI_EPSILON = 0.25


def compute_idf(df: np.ndarray, n_docs: int, variant: str) -> np.ndarray:
    """Inverse document frequency for every term (float64)."""
    df = df.astype(np.float64)
    if variant == "lucene":
        return np.log1p((n_docs - df + 0.5) / (df + 0.5))
    if variant == "okapi":
        idf = np.log(n_docs - df + 0.5) - np.log(df + 0.5)
        mean = idf.mean() if idf.size else 0.0
        return np.where(idf < 0, OKAPI_EPSILON * mean, idf)
    raise ValueError(f"unknown IDF variant {variant!r}")


class BM25Scorer:
    """Scores queries against CSR postings: ``indptr`` (V+1), ``docs``/``tfs`` (nnz)."""

    def __init__(
        self,
        indptr: np.ndarray,
        postings_doc: np.ndarray,
        postings_tf: np.ndarray,
        doc_len: np.ndarray,
        params: BM25Params,
    ) -> None:
        if (
            len(indptr) < 1
            or indptr[-1] != len(postings_doc)
            or len(postings_doc) != len(postings_tf)
        ):
            raise ValueError("inconsistent postings arrays")
        self.indptr = indptr
        self.postings_doc = postings_doc
        self.postings_tf = postings_tf
        self.doc_len = doc_len
        self.params = params
        self.n_docs = len(doc_len)
        self.avgdl = float(doc_len.mean()) if self.n_docs else 0.0
        self.idf = compute_idf(np.diff(indptr), self.n_docs, params.idf)
        # Precompute the length normalisation per document once.
        if self.avgdl > 0:
            self._norm = params.k1 * (
                1.0 - params.b + params.b * doc_len.astype(np.float64) / self.avgdl
            )
        else:
            self._norm = np.full(self.n_docs, params.k1, dtype=np.float64)

    @property
    def vocabulary_size(self) -> int:
        """Number of distinct terms."""
        return len(self.indptr) - 1

    def score(self, term_ids: Sequence[int]) -> np.ndarray:
        """Dense BM25 scores for all documents (zeros where no query term occurs)."""
        scores = np.zeros(self.n_docs, dtype=np.float64)
        k1 = self.params.k1
        for term in term_ids:
            start, end = int(self.indptr[term]), int(self.indptr[term + 1])
            if start == end:
                continue
            docs = self.postings_doc[start:end]
            tf = self.postings_tf[start:end].astype(np.float64)
            scores[docs] += self.idf[term] * tf * (k1 + 1.0) / (tf + self._norm[docs])
        return scores


def top_k(
    scores: np.ndarray, k: int, mask: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Best ``k`` documents with a positive score, ties broken by ascending doc id.

    Returns ``(doc_ids, scores)`` sorted by score descending.
    """
    if mask is not None:
        scores = np.where(mask, scores, 0.0)
    candidates = np.flatnonzero(scores > 0)
    if candidates.size == 0 or k <= 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    values = scores[candidates]
    if candidates.size > k:
        # Keep everything tied with the k-th best score, then sort exactly.
        threshold = np.partition(values, candidates.size - k)[candidates.size - k]
        keep = values >= threshold
        candidates, values = candidates[keep], values[keep]
    order = np.lexsort((candidates, -values))[:k]
    return candidates[order], values[order]
