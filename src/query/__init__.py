"""Query understanding: normalisation, typo correction, brand/category/price/attribute intent.

Main entry point for later phases::

    from src.query import process_query

    structured = process_query("Apple iPhone 16 black 256GB under ₹80,000", locale="us")
    structured.brand, structured.max_price, structured.currency, structured.filters
"""

from src.query.processor import QueryProcessor, get_query_processor, process_query
from src.query.schema import StructuredQuery

__all__ = ["QueryProcessor", "StructuredQuery", "get_query_processor", "process_query"]
