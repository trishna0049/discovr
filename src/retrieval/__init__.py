"""Candidate retrieval. Phase 3: BM25 keyword retrieval (semantic search and fusion: Phase 4).

Main entry point::

    from src.retrieval import search_products

    response = search_products("usb c cable", locale="us", top_k=10)
"""

from src.retrieval.results import RetrievedProduct, SearchResponse
from src.retrieval.search import BM25SearchEngine, get_search_engine, search_products

__all__ = [
    "BM25SearchEngine",
    "RetrievedProduct",
    "SearchResponse",
    "get_search_engine",
    "search_products",
]
