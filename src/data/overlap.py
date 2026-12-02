"""Empirical product-ID overlap between ESCI and Amazon Reviews 2023 metadata.

Both datasets use Amazon ASIN-style identifiers, but ESCI ``product_id`` is a
listing in a specific marketplace (us / es / jp) while the metadata key is a
``parent_asin`` from the US Electronics catalogue. An exact ID match is
therefore *evidence*, not proof, that two records describe the same product,
so each match carries a title-similarity score. Nothing is merged: the output
is a side table for a later, explicitly approved decision.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from src.data.text import token_jaccard

OVERLAP_SCHEMA = pa.schema(
    [
        ("product_id", pa.string()),
        ("product_locale", pa.string()),
        ("esci_title", pa.string()),
        ("metadata_title", pa.string()),
        ("title_jaccard", pa.float32()),
        ("title_consistent", pa.bool_()),
    ]
)


def find_matching_ids(esci_ids: pa.Array, metadata_ids: pa.Array) -> pa.Array:
    """Return a boolean mask: which ESCI ids appear exactly in ``metadata_ids``."""
    return pc.is_in(esci_ids, value_set=pc.unique(metadata_ids))


def build_overlap_table(
    esci_products: pd.DataFrame, metadata_titles: pd.DataFrame, threshold: float
) -> pd.DataFrame:
    """Join exact-ID matches and score title agreement.

    Args:
        esci_products: Columns ``product_id``, ``product_locale``, ``product_title``.
        metadata_titles: Columns ``parent_asin``, ``title``.
        threshold: Minimum token Jaccard for ``title_consistent``.
    """
    merged = esci_products.merge(
        metadata_titles, left_on="product_id", right_on="parent_asin", how="inner"
    )
    jaccard = [
        token_jaccard(a, b) for a, b in zip(merged["product_title"], merged["title"], strict=True)
    ]
    out = pd.DataFrame(
        {
            "product_id": merged["product_id"].astype(str),
            "product_locale": merged["product_locale"].astype(str),
            "esci_title": merged["product_title"],
            "metadata_title": merged["title"],
            "title_jaccard": pd.Series(jaccard, dtype="float32"),
        }
    )
    out["title_consistent"] = out["title_jaccard"] >= threshold
    return out.sort_values(["product_locale", "product_id"]).reset_index(drop=True)


def summarize_overlap(
    esci_ids: pd.DataFrame,
    overlap: pd.DataFrame,
    metadata_rows: int,
    examples: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Summarise overlap counts per locale (and example/query coverage if given).

    Args:
        esci_ids: Columns ``product_id``, ``product_locale`` for the whole catalogue.
        overlap: Output of :func:`build_overlap_table`.
        metadata_rows: Number of metadata items.
        examples: Optional examples with ``product_id``, ``product_locale``,
            ``query_id``, ``dataset_split``.
    """
    per_locale: dict[str, Any] = {}
    for locale, group in esci_ids.groupby("product_locale", observed=True):
        matched = overlap[overlap["product_locale"] == str(locale)]
        per_locale[str(locale)] = {
            "esci_products": len(group),
            "exact_id_matches": len(matched),
            "match_rate": round(len(matched) / len(group), 6) if len(group) else 0.0,
            "title_consistent_matches": int(matched["title_consistent"].sum()),
            "title_jaccard_median": (
                round(float(matched["title_jaccard"].median()), 4) if len(matched) else None
            ),
        }
    summary: dict[str, Any] = {
        "esci_distinct_product_ids": int(esci_ids["product_id"].nunique()),
        "metadata_items": metadata_rows,
        "matched_distinct_product_ids": int(overlap["product_id"].nunique()),
        "matched_listings": len(overlap),
        "by_locale": per_locale,
    }
    if examples is not None:
        matched_keys = set(zip(overlap["product_locale"], overlap["product_id"], strict=True))
        keys = zip(
            examples["product_locale"].astype(str), examples["product_id"].astype(str), strict=True
        )
        hit = pd.Series([k in matched_keys for k in keys], index=examples.index)
        summary["examples_with_matched_product"] = int(hit.sum())
        summary["examples_with_matched_product_rate"] = round(float(hit.mean()), 6)
        summary["queries_with_any_matched_product"] = int(
            examples.loc[hit, "query_id"].nunique()
        )
    return summary
