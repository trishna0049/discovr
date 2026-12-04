"""Candidate retrieval: BM25 (Phase 3), semantic E5 + FAISS and hybrid RRF (Phase 4).

Main entry points::

    from src.retrieval import search_hybrid, search_products, search_semantic

    bm25 = search_products("usb c cable", locale="us", top_k=10)
    dense = search_semantic("usb c cable", locale="us", top_k=10)
    hybrid = search_hybrid("usb c cable", locale="us", top_k=10)

The semantic modules import ``torch`` / ``sentence_transformers`` / ``faiss`` lazily,
so importing this package does not require the ``semantic`` extra.
"""

from src.retrieval.fusion import FusedCandidate, RankedList, reciprocal_rank_fusion
from src.retrieval.hybrid import HybridSearchEngine, get_hybrid_engine, search_hybrid
from src.retrieval.hybrid_results import (
    HybridProduct,
    HybridSearchResponse,
    SemanticProduct,
    SemanticSearchResponse,
)
from src.retrieval.results import RetrievedProduct, SearchResponse
from src.retrieval.search import BM25SearchEngine, get_search_engine, search_products
from src.retrieval.semantic import (
    SemanticSearchEngine,
    get_semantic_engine,
    load_semantic_index,
    search_semantic,
)
from src.retrieval.semantic_index import SemanticIndex, build_semantic_index

__all__ = [
    "BM25SearchEngine",
    "FusedCandidate",
    "HybridProduct",
    "HybridSearchEngine",
    "HybridSearchResponse",
    "RankedList",
    "RetrievedProduct",
    "SearchResponse",
    "SemanticIndex",
    "SemanticProduct",
    "SemanticSearchEngine",
    "SemanticSearchResponse",
    "build_semantic_index",
    "get_hybrid_engine",
    "get_search_engine",
    "get_semantic_engine",
    "load_semantic_index",
    "reciprocal_rank_fusion",
    "search_hybrid",
    "search_products",
    "search_semantic",
]
