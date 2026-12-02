"""Amazon Reviews 2023 metadata cleaning."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.data.amazon_metadata import (
    BRAND_SOURCE_DETAILS,
    BRAND_SOURCE_STORE,
    METADATA_OUTPUT_SCHEMA,
    METADATA_RAW_SCHEMA,
    clean_metadata_frame,
    extract_details_brand,
    process_metadata,
    resolve_brand,
)

PLACEHOLDERS = frozenset({"generic", "unknown"})


def _raw(ids: list[str]) -> pd.DataFrame:
    n = len(ids)
    base = {
        "parent_asin": ids,
        "title": ["Cable &amp; Adapter", "Lens", "Case", "Mouse"][:n],
        "main_category": ["Computers", None, "Camera & Photo", "Computers"][:n],
        "categories": [["Electronics", "Cables"], [], ["Electronics", " "], None][:n],
        "store": ["Anker", "Canon", None, "Generic"][:n],
        "details": [json.dumps({"Brand": "ANKER"}), "{bad json", "{}", json.dumps({"Color": "x"})][
            :n
        ],
        "price": ["19.99", "None", "from 5.00", "0"][:n],
        "average_rating": [4.5, 0.0, 3.0, 5.0][:n],
        "rating_number": [10, 3, -1, 7][:n],
        "features": [["Fast", ""], [], None, ["<b>USB</b>"]][:n],
        "description": [["Line one", "Line two"], [], [], []][:n],
    }
    return pd.DataFrame(base)


def _write_shard(df: pd.DataFrame, path: Path) -> None:
    pq.write_table(
        pa.Table.from_pandas(df, preserve_index=False).cast(pa.schema(METADATA_RAW_SCHEMA.items())),
        path,
    )


def test_extract_details_brand() -> None:
    assert extract_details_brand(json.dumps({"Brand": " Sony "})) == ("Sony", False)
    assert extract_details_brand("{not json") == (None, True)
    assert extract_details_brand(None) == (None, False)
    assert extract_details_brand("[1, 2]") == (None, False)


def test_resolve_brand_prefers_details_then_store() -> None:
    assert resolve_brand("ANKER", "Anker Direct") == ("ANKER", BRAND_SOURCE_DETAILS)
    assert resolve_brand(None, "Canon") == ("Canon", BRAND_SOURCE_STORE)
    assert resolve_brand(None, None) == (None, None)


def test_clean_metadata_frame_fields() -> None:
    cleaned, counters = clean_metadata_frame(_raw(["A1", "A2", "A3", "A4"]), PLACEHOLDERS, 500, 3)
    rows = cleaned.set_index("parent_asin")

    a1 = rows.loc["A1"]
    assert a1["title"] == "Cable & Adapter"
    assert a1["brand"] == "ANKER" and a1["brand_source"] == BRAND_SOURCE_DETAILS
    assert a1["price"] == 19.99 and a1["price_status"] == "valid" and a1["price_raw"] == "19.99"
    assert a1["features"] == ["Fast"]
    assert a1["description"] == "Line one\nLine two"
    assert a1["category_path"] == "Electronics > Cables" and a1["category_leaf"] == "Cables"
    assert a1["searchable_text"].startswith("Cable & Adapter | ANKER | Electronics > Cables")
    assert a1["source_shard"] == 3

    a2 = rows.loc["A2"]
    assert pd.isna(a2["price"]) and a2["price_status"] == "missing"
    assert pd.isna(a2["average_rating"])  # 0.0 is outside [1, 5] -> set to null
    assert a2["brand"] == "Canon" and a2["brand_source"] == BRAND_SOURCE_STORE
    assert list(a2["categories"]) == [] and pd.isna(a2["category_path"])

    a3 = rows.loc["A3"]
    assert a3["price_status"] == "lower_bound_only" and pd.isna(a3["price"])
    assert pd.isna(a3["rating_number"])  # negative count -> null
    assert a3["categories"] == ["Electronics"]

    a4 = rows.loc["A4"]
    assert a4["price_status"] == "non_positive"
    assert a4["brand_is_placeholder"] and pd.isna(a4["brand_normalized"])
    assert a4["features"] == ["USB"]

    assert counters["details_json_errors"] == 1
    assert counters["invalid_average_rating"] == 1
    assert counters["invalid_rating_number"] == 1


def test_process_metadata_across_shards(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    shard0, shard1 = raw / "s0.parquet", raw / "s1.parquet"
    _write_shard(_raw(["A1", "A2"]), shard0)
    _write_shard(_raw(["A2", "A3"]), shard1)  # A2 repeated across shards
    out = tmp_path / "processed" / "meta.parquet"

    stats = process_metadata(
        [shard0, shard1],
        out,
        raw_dir=raw,
        placeholders=PLACEHOLDERS,
        max_chars=500,
        batch_size=1,
        row_group_size=2,
    )
    table = pq.read_table(out)
    assert table.schema.equals(METADATA_OUTPUT_SCHEMA)
    assert stats.input_rows == 4
    assert stats.dropped_duplicate_ids == 1
    assert stats.output_rows == table.num_rows == 3
    df = table.to_pandas()
    assert df["parent_asin"].tolist() == ["A1", "A2", "A3"]
    assert df["source_shard"].tolist() == [0, 0, 1]  # first occurrence kept
    assert sum(stats.price_status.values()) == 3
