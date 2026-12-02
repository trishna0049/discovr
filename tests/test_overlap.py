"""Product-ID overlap logic between ESCI and Amazon metadata."""

from __future__ import annotations

import pandas as pd
import pyarrow as pa

from src.data.overlap import build_overlap_table, find_matching_ids, summarize_overlap

ESCI = pd.DataFrame(
    {
        "product_id": ["B01", "B02", "B03", "B01", "X99"],
        "product_locale": ["us", "us", "us", "es", "jp"],
        "product_title": [
            "Apple MacBook Air 13 inch",
            "Wooden Bluetooth Speaker",
            "No match here",
            "Apple MacBook Air 13 pulgadas",
            "テレビ",
        ],
    }
)
META = pd.DataFrame(
    {
        "parent_asin": ["B01", "B02", "M77"],
        "title": ["Apple MacBook Air 13 inch", "Laptop sleeve case", "Other"],
    }
)


def test_find_matching_ids_is_exact() -> None:
    mask = find_matching_ids(pa.array(ESCI["product_id"]), pa.array(META["parent_asin"]))
    assert mask.to_pylist() == [True, True, False, True, False]
    lower = find_matching_ids(pa.array(["b01"]), pa.array(["B01"]))
    assert lower.to_pylist() == [False]  # no case-insensitive or fuzzy matching


def test_no_overlap_gives_empty_table() -> None:
    meta = pd.DataFrame({"parent_asin": ["Z1"], "title": ["x"]})
    assert build_overlap_table(ESCI, meta, 0.5).empty


def test_overlap_table_scores_titles_per_listing() -> None:
    overlap = build_overlap_table(ESCI, META, threshold=0.5)
    assert len(overlap) == 3  # B01 matches in two locales, B02 once
    rows = overlap.set_index(["product_locale", "product_id"])
    assert rows.loc[("us", "B01"), "title_jaccard"] == 1.0
    assert bool(rows.loc[("us", "B01"), "title_consistent"])
    assert not bool(rows.loc[("us", "B02"), "title_consistent"])  # ID match, different title
    assert 0 < rows.loc[("es", "B01"), "title_jaccard"] < 1


def test_summarize_overlap_counts_by_locale() -> None:
    overlap = build_overlap_table(ESCI, META, threshold=0.5)
    examples = pd.DataFrame(
        {
            "query_id": [1, 1, 2, 3],
            "product_id": ["B01", "B03", "B01", "X99"],
            "product_locale": ["us", "us", "es", "jp"],
        }
    )
    summary = summarize_overlap(ESCI, overlap, metadata_rows=len(META), examples=examples)
    assert summary["matched_distinct_product_ids"] == 2
    assert summary["matched_listings"] == 3
    assert summary["by_locale"]["us"]["exact_id_matches"] == 2
    assert summary["by_locale"]["us"]["title_consistent_matches"] == 1
    assert summary["by_locale"]["jp"]["exact_id_matches"] == 0
    assert summary["examples_with_matched_product"] == 2
    assert summary["queries_with_any_matched_product"] == 2
