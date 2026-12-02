"""Cleaning of the Amazon ESCI Shopping Queries dataset.

Raw schemas were verified in Phase 1 (see ``reports/data/data_profile.md``).
The examples file (~2.6M rows) fits comfortably in memory; the products file
(~1.8M rows, one 2 GB row group) is always streamed in batches.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from src.data.parquet_io import (
    AtomicParquetWriter,
    DataValidationError,
    iter_batches,
    open_parquet,
    validate_schema,
)
from src.data.text import build_searchable_text, clean_text, normalize_brand, normalize_for_search
from src.utils.logger import get_logger

logger = get_logger(__name__)

EXAMPLES_RAW_SCHEMA: dict[str, pa.DataType] = {
    "example_id": pa.int64(),
    "query": pa.string(),
    "query_id": pa.int64(),
    "product_id": pa.string(),
    "product_locale": pa.string(),
    "esci_label": pa.string(),
    "small_version": pa.int64(),
    "large_version": pa.int64(),
    "split": pa.string(),
}
# ``__index_level_0__`` also exists in the raw file; Phase 1 verified it equals
# the row position (a pandas index artefact) so it is not carried forward.

PRODUCTS_RAW_SCHEMA: dict[str, pa.DataType] = {
    "product_id": pa.string(),
    "product_title": pa.string(),
    "product_description": pa.string(),
    "product_bullet_point": pa.string(),
    "product_brand": pa.string(),
    "product_color": pa.string(),
    "product_locale": pa.string(),
}

SOURCES_COLUMNS = ("query_id", "source")
OFFICIAL_SPLITS = frozenset({"train", "test"})
VERSION_VALUES = frozenset({0, 1})

PRODUCTS_OUTPUT_SCHEMA = pa.schema(
    [
        ("product_id", pa.string()),
        ("product_locale", pa.string()),
        ("product_title", pa.string()),
        ("product_description", pa.string()),
        ("product_bullet_point", pa.string()),
        ("product_brand", pa.string()),
        ("brand_normalized", pa.string()),
        ("brand_is_placeholder", pa.bool_()),
        ("product_color", pa.string()),
        ("searchable_text", pa.string()),
        ("referenced_in_examples", pa.bool_()),
    ]
)


@dataclass
class ExampleCleaningStats:
    """Row accounting for :func:`clean_examples`."""

    input_rows: int = 0
    dropped_null_keys: int = 0
    dropped_exact_duplicates: int = 0
    output_rows: int = 0
    query_rows_changed_by_clean_text: int = 0


@dataclass
class ProductCleaningStats:
    """Row accounting for :func:`process_products`."""

    input_rows: int = 0
    dropped_null_keys: int = 0
    dropped_duplicate_keys: int = 0
    output_rows: int = 0
    brand_placeholders: int = 0
    empty_title_after_cleaning: int = 0
    empty_searchable_text: int = 0
    searchable_text_truncated: int = 0
    not_referenced_in_examples: int = 0
    field_changed_by_cleaning: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        """Return the stats as a plain dictionary."""
        return asdict(self)


# --------------------------------------------------------------------------- #
# Examples
# --------------------------------------------------------------------------- #
def load_examples(path: Path) -> pd.DataFrame:
    """Load the raw examples file after validating its schema."""
    parquet_file = open_parquet(path)
    validate_schema(parquet_file.schema_arrow, EXAMPLES_RAW_SCHEMA, path.name)
    table = parquet_file.read(columns=list(EXAMPLES_RAW_SCHEMA))
    return table.to_pandas()


def load_sources(path: Path) -> pd.DataFrame:
    """Load and validate the query-source CSV (one row per ``query_id``)."""
    sources = pd.read_csv(path, dtype={"query_id": "int64", "source": "string"})
    missing = set(SOURCES_COLUMNS) - set(sources.columns)
    if missing:
        raise DataValidationError(f"{path.name}: missing columns {sorted(missing)}")
    if sources["query_id"].duplicated().any():
        raise DataValidationError(f"{path.name}: duplicate query_id values")
    return sources.loc[:, list(SOURCES_COLUMNS)].rename(columns={"source": "query_source"})


def _check_domain(series: pd.Series, allowed: frozenset[Any], name: str) -> None:
    unexpected = set(series.dropna().unique()) - set(allowed)
    if unexpected:
        raise DataValidationError(f"Unexpected values in '{name}': {sorted(map(str, unexpected))}")


def clean_examples(
    raw: pd.DataFrame, relevance_gains: dict[str, float]
) -> tuple[pd.DataFrame, ExampleCleaningStats]:
    """Validate and standardise the ESCI examples.

    * Rows missing ``query_id``, ``product_id``, ``product_locale`` or
      ``esci_label`` are dropped (counted; none exist in the current raw file).
    * Exact duplicate rows are dropped (counted; none exist currently).
    * Duplicate ``(query_id, product_id, product_locale)`` pairs with different
      labels are ambiguous ground truth and raise an error instead of being
      resolved silently.
    * ``query`` is kept verbatim; ``query_normalized`` is added for matching.
    * ``split`` is renamed ``official_split``; version flags become booleans;
      ``relevance_gain`` maps ESCI labels to graded gains from configuration.
    """
    stats = ExampleCleaningStats(input_rows=len(raw))
    df = raw.loc[:, list(EXAMPLES_RAW_SCHEMA)].copy()

    _check_domain(df["esci_label"], frozenset(relevance_gains), "esci_label")
    _check_domain(df["split"], OFFICIAL_SPLITS, "split")
    _check_domain(df["small_version"], VERSION_VALUES, "small_version")
    _check_domain(df["large_version"], VERSION_VALUES, "large_version")

    key_cols = ["query_id", "product_id", "product_locale", "esci_label"]
    null_keys = df[key_cols].isna().any(axis=1)
    stats.dropped_null_keys = int(null_keys.sum())
    df = df.loc[~null_keys]

    exact_dups = df.duplicated(keep="first")
    stats.dropped_exact_duplicates = int(exact_dups.sum())
    df = df.loc[~exact_dups]

    pair = ["query_id", "product_id", "product_locale"]
    conflicting = df.duplicated(pair, keep=False)
    if conflicting.any():
        raise DataValidationError(
            f"{int(conflicting.sum())} rows share (query_id, product_id, product_locale) "
            "after exact-duplicate removal; resolve manually before preprocessing"
        )

    query_clean = df["query"].map(clean_text)
    stats.query_rows_changed_by_clean_text = int((query_clean != df["query"]).sum())
    df["query_normalized"] = df["query"].map(normalize_for_search).astype("string")
    df["relevance_gain"] = df["esci_label"].map(relevance_gains).astype("float32")
    df["small_version"] = df["small_version"].astype(bool)
    df["large_version"] = df["large_version"].astype(bool)
    df = df.rename(columns={"split": "official_split"})
    for col in ("product_locale", "esci_label", "official_split"):
        df[col] = df[col].astype("category")

    stats.output_rows = len(df)
    return df.reset_index(drop=True), stats


# --------------------------------------------------------------------------- #
# Products
# --------------------------------------------------------------------------- #
def product_keys(product_ids: pa.Array, locales: pa.Array) -> pa.Array:
    """Build ``"<locale>|<product_id>"`` keys (the catalogue's composite key).

    Inputs may be ``string`` or ``large_string`` (pandas 3 produces the latter).
    """
    return pc.binary_join_element_wise(
        pc.cast(locales, pa.string()), pc.cast(product_ids, pa.string()), "|"
    )


def clean_products_frame(
    df: pd.DataFrame, placeholders: frozenset[str], max_chars: int
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Clean one batch of raw product rows.

    Returns the cleaned frame (without ``referenced_in_examples``) and per-batch
    counters used for reporting.
    """
    out = pd.DataFrame(
        {
            "product_id": df["product_id"].astype("string").str.strip(),
            "product_locale": df["product_locale"].astype("string").str.strip(),
        }
    )
    title = [clean_text(v) for v in df["product_title"]]
    description = [clean_text(v, keep_newlines=True) for v in df["product_description"]]
    bullets = [clean_text(v, keep_newlines=True) for v in df["product_bullet_point"]]
    color = [clean_text(v) for v in df["product_color"]]
    brands = [normalize_brand(v, placeholders) for v in df["product_brand"]]

    out["product_title"] = title
    out["product_description"] = description
    out["product_bullet_point"] = bullets
    out["product_brand"] = [b[0] for b in brands]
    out["brand_normalized"] = [b[1] for b in brands]
    out["brand_is_placeholder"] = np.fromiter((b[2] for b in brands), dtype=bool, count=len(df))
    out["product_color"] = color

    searchable: list[str | None] = []
    truncated = 0
    for t, b, c, bp, d in zip(title, brands, color, bullets, description, strict=True):
        parts = (t, None if b[2] else b[0], c, bp, d)
        full_len = sum(len(p) + 3 for p in parts if p)
        truncated += full_len - 3 > max_chars
        searchable.append(build_searchable_text(parts, max_chars))
    out["searchable_text"] = searchable

    counters = {
        "brand_placeholders": int(out["brand_is_placeholder"].sum()),
        "empty_title_after_cleaning": int(sum(t is None for t in title)),
        "empty_searchable_text": int(sum(s is None for s in searchable)),
        "searchable_text_truncated": int(truncated),
    }
    for raw_col, cleaned in (
        ("product_title", title),
        ("product_description", description),
        ("product_bullet_point", bullets),
        ("product_color", color),
    ):
        raw_vals = df[raw_col].tolist()
        counters[f"changed_{raw_col}"] = int(
            sum(r is not None and r == r and r != c for r, c in zip(raw_vals, cleaned, strict=True))
        )
    return out, counters


def process_products(
    raw_path: Path,
    output_path: Path,
    *,
    example_keys: pa.Array,
    raw_dir: Path,
    placeholders: frozenset[str],
    max_chars: int,
    batch_size: int,
    row_group_size: int,
) -> ProductCleaningStats:
    """Stream, clean and write the ESCI product catalogue.

    The composite key is ``(product_id, product_locale)``: the same ASIN can be
    listed in several marketplaces with different text. Duplicate keys (none
    in the current raw file) keep their first occurrence and are counted.

    Args:
        raw_path: Raw products Parquet file.
        output_path: Destination Parquet file.
        example_keys: ``"<locale>|<product_id>"`` keys referenced by examples.
        raw_dir: Raw-data directory (writes inside it are refused).
        placeholders: Normalised brand placeholder values.
        max_chars: Maximum length of ``searchable_text``.
        batch_size: Rows per streamed batch.
        row_group_size: Rows per output row group.
    """
    parquet_file = open_parquet(raw_path)
    validate_schema(parquet_file.schema_arrow, PRODUCTS_RAW_SCHEMA, raw_path.name)
    stats = ProductCleaningStats(input_rows=parquet_file.metadata.num_rows)

    # Pre-pass over the two key columns only (~100 MB) to find duplicate keys.
    keys_table = parquet_file.read(columns=["product_id", "product_locale"])
    null_key = pc.or_(
        pc.is_null(keys_table["product_id"]), pc.is_null(keys_table["product_locale"])
    ).to_numpy(zero_copy_only=False)
    keys = pd.Series(
        product_keys(keys_table["product_id"], keys_table["product_locale"]).to_pandas()
    )
    duplicate_key = keys.duplicated(keep="first").to_numpy() & ~null_key
    keep_mask = ~(null_key | duplicate_key)
    stats.dropped_null_keys = int(null_key.sum())
    stats.dropped_duplicate_keys = int(duplicate_key.sum())
    del keys_table, keys

    changed: dict[str, int] = {}
    offset = 0
    with AtomicParquetWriter(
        output_path, PRODUCTS_OUTPUT_SCHEMA, raw_dir=raw_dir, row_group_size=row_group_size
    ) as writer:
        for batch in iter_batches(raw_path, batch_size, columns=list(PRODUCTS_RAW_SCHEMA)):
            mask = keep_mask[offset : offset + batch.num_rows]
            offset += batch.num_rows
            batch = batch.filter(pa.array(mask))
            if batch.num_rows == 0:
                continue
            cleaned, counters = clean_products_frame(batch.to_pandas(), placeholders, max_chars)
            referenced = pc.is_in(
                product_keys(
                    pa.array(cleaned["product_id"], pa.string()),
                    pa.array(cleaned["product_locale"], pa.string()),
                ),
                value_set=example_keys,
            )
            cleaned["referenced_in_examples"] = referenced.to_numpy(zero_copy_only=False)
            stats.not_referenced_in_examples += int((~cleaned["referenced_in_examples"]).sum())
            stats.brand_placeholders += counters.pop("brand_placeholders")
            stats.empty_title_after_cleaning += counters.pop("empty_title_after_cleaning")
            stats.empty_searchable_text += counters.pop("empty_searchable_text")
            stats.searchable_text_truncated += counters.pop("searchable_text_truncated")
            for name, value in counters.items():
                changed[name] = changed.get(name, 0) + value
            writer.write(
                pa.Table.from_pandas(cleaned, schema=PRODUCTS_OUTPUT_SCHEMA, preserve_index=False)
            )
            logger.debug("Products processed: %s rows", f"{offset:,}")
    stats.output_rows = writer.rows_written
    stats.field_changed_by_cleaning = changed
    return stats
