"""ESCI example and product cleaning: missing values, duplicates, text and output files."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.data.esci import (
    PRODUCTS_OUTPUT_SCHEMA,
    PRODUCTS_RAW_SCHEMA,
    clean_examples,
    clean_products_frame,
    load_sources,
    process_products,
    product_keys,
)
from src.data.parquet_io import DataValidationError

GAINS = {"E": 1.0, "S": 0.1, "C": 0.01, "I": 0.0}
PLACEHOLDERS = frozenset({"generic", "unknown"})


def _examples(rows: list[tuple]) -> pd.DataFrame:
    cols = [
        "example_id",
        "query",
        "query_id",
        "product_id",
        "product_locale",
        "esci_label",
        "small_version",
        "large_version",
        "split",
    ]
    return pd.DataFrame(rows, columns=cols)


BASE = [
    (0, " Running  Shoes", 1, "B01", "us", "E", 1, 1, "train"),
    (1, " Running  Shoes", 1, "B02", "us", "I", 1, 1, "train"),
    (2, "ｆｉｔｂｉｔ", 2, "B03", "jp", "S", 0, 1, "test"),
]


# --------------------------------------------------------------------------- #
# Examples
# --------------------------------------------------------------------------- #
def test_clean_examples_types_and_derived_columns() -> None:
    df, stats = clean_examples(_examples(BASE), GAINS)
    assert stats.input_rows == stats.output_rows == 3
    assert df["query"].tolist()[0] == " Running  Shoes"  # original preserved
    assert df["query_normalized"].tolist() == ["running shoes", "running shoes", "fitbit"]
    assert df["relevance_gain"].tolist() == pytest.approx([1.0, 0.0, 0.1])
    assert df["small_version"].dtype == bool and df["large_version"].dtype == bool
    assert "official_split" in df.columns and "split" not in df.columns
    assert df["example_id"].tolist() == [0, 1, 2]


def test_rows_with_missing_keys_are_dropped_and_counted() -> None:
    rows = [
        *BASE,
        (3, "q", 3, None, "us", "E", 0, 1, "train"),
        (4, "q", 3, "B9", "us", None, 0, 1, "train"),
    ]
    df, stats = clean_examples(_examples(rows), GAINS)
    assert stats.dropped_null_keys == 2
    assert len(df) == 3


def test_exact_duplicate_rows_are_dropped_and_counted() -> None:
    df, stats = clean_examples(_examples([*BASE, BASE[0], BASE[0]]), GAINS)
    assert stats.dropped_exact_duplicates == 2
    assert len(df) == 3


def test_conflicting_duplicate_labels_raise() -> None:
    conflict = (9, " Running  Shoes", 1, "B01", "us", "S", 1, 1, "train")
    with pytest.raises(DataValidationError, match="share"):
        clean_examples(_examples([*BASE, conflict]), GAINS)


@pytest.mark.parametrize(
    "bad_row",
    [
        (5, "q", 5, "B5", "us", "X", 0, 1, "train"),  # unknown label
        (5, "q", 5, "B5", "us", "E", 0, 1, "dev"),  # unknown split
        (5, "q", 5, "B5", "us", "E", 2, 1, "train"),  # invalid flag
    ],
)
def test_unexpected_domain_values_raise(bad_row: tuple) -> None:
    with pytest.raises(DataValidationError, match="Unexpected values"):
        clean_examples(_examples([*BASE, bad_row]), GAINS)


def test_load_sources_rejects_duplicate_query_ids(tmp_path: Path) -> None:
    path = tmp_path / "sources.csv"
    path.write_text("query_id,source\n1,other\n1,negations\n", encoding="utf-8")
    with pytest.raises(DataValidationError, match="duplicate"):
        load_sources(path)


# --------------------------------------------------------------------------- #
# Products
# --------------------------------------------------------------------------- #
def _raw_products() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "product_id": ["B01", "B02", "B03", "B01", "B01"],
            "product_title": ["Shoe &amp; Sock<br>", "Watch", "<b></b>", "Zapato", "dup"],
            "product_description": ["<p>Great</p><p>shoe</p>", None, "desc", None, None],
            "product_bullet_point": ["fast\nlight", None, None, None, None],
            "product_brand": ["Nike", "Generic", None, "Nike", "Nike"],
            "product_color": ["Red", None, None, None, None],
            "product_locale": ["us", "us", "us", "es", "us"],
        }
    )


def test_clean_products_frame_text_and_brand_handling() -> None:
    cleaned, counters = clean_products_frame(_raw_products().iloc[:4], PLACEHOLDERS, 1000)
    first = cleaned.iloc[0]
    assert first["product_title"] == "Shoe & Sock"
    assert first["product_description"] == "Great\nshoe"
    assert first["product_bullet_point"] == "fast\nlight"
    assert first["brand_normalized"] == "nike"
    assert first["searchable_text"] == "Shoe & Sock | Nike | Red | fast light | Great shoe"

    generic = cleaned.iloc[1]
    assert generic["brand_is_placeholder"] and pd.isna(generic["brand_normalized"])
    assert generic["product_brand"] == "Generic"  # original kept for transparency
    assert "Generic" not in generic["searchable_text"]

    assert pd.isna(cleaned.iloc[2]["product_title"])  # markup-only title
    assert cleaned.iloc[2]["searchable_text"] == "desc"
    assert counters["brand_placeholders"] == 1
    assert counters["empty_title_after_cleaning"] == 1


def test_process_products_streams_dedupes_and_writes_valid_parquet(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    raw_path = raw_dir / "products.parquet"
    pq.write_table(
        pa.Table.from_pandas(_raw_products(), preserve_index=False).cast(
            pa.schema(PRODUCTS_RAW_SCHEMA.items())
        ),
        raw_path,
    )
    example_keys = product_keys(pa.array(["B01", "B02"]), pa.array(["us", "us"]))
    out = tmp_path / "processed" / "products.parquet"

    stats = process_products(
        raw_path,
        out,
        example_keys=example_keys,
        raw_dir=raw_dir,
        placeholders=PLACEHOLDERS,
        max_chars=1000,
        batch_size=2,
        row_group_size=3,
    )

    table = pq.read_table(out)
    assert table.schema.equals(PRODUCTS_OUTPUT_SCHEMA)
    assert stats.input_rows == 5
    assert stats.dropped_duplicate_keys == 1  # second (B01, us) row
    assert stats.output_rows == table.num_rows == 4
    df = table.to_pandas()
    assert not df.duplicated(["product_id", "product_locale"]).any()
    assert df.loc[
        (df.product_id == "B01") & (df.product_locale == "us"), "product_title"
    ].item() == ("Shoe & Sock")  # first occurrence kept
    referenced = dict(
        zip(df.product_id + "|" + df.product_locale, df.referenced_in_examples, strict=True)
    )
    assert referenced == {"B01|us": True, "B02|us": True, "B03|us": False, "B01|es": False}
    assert stats.not_referenced_in_examples == 2
    assert raw_path.stat().st_size > 0 and not any(p.suffix == ".tmp" for p in out.parent.iterdir())
