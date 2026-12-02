"""Cleaning of the Amazon Reviews 2023 Electronics *metadata* (item catalogue).

This is product metadata only. It contains no user interactions, and review
data has not been downloaded, so nothing here is treated as clicks, purchases
or any other marketplace behaviour.

Columns used (all verified to exist): ``parent_asin``, ``title``,
``main_category``, ``categories``, ``store``, ``details``, ``price``,
``average_rating``, ``rating_number``, ``features``, ``description``.
Not carried forward: ``images`` / ``videos`` (media URLs), and ``subtitle``,
``author``, ``bought_together`` (almost entirely null — see the profile report).
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa

from src.data.parquet_io import AtomicParquetWriter, iter_batches, open_parquet, validate_schema
from src.data.prices import PriceStatus, parse_price
from src.data.text import (
    build_searchable_text,
    clean_text,
    clean_text_list,
    is_missing,
    normalize_brand,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)

METADATA_RAW_SCHEMA: dict[str, pa.DataType] = {
    "parent_asin": pa.string(),
    "title": pa.string(),
    "main_category": pa.string(),
    "categories": pa.list_(pa.string()),
    "store": pa.string(),
    "details": pa.string(),
    "price": pa.string(),
    "average_rating": pa.float64(),
    "rating_number": pa.int64(),
    "features": pa.list_(pa.string()),
    "description": pa.list_(pa.string()),
}

BRAND_SOURCE_DETAILS = "details.Brand"
BRAND_SOURCE_STORE = "store"

METADATA_OUTPUT_SCHEMA = pa.schema(
    [
        ("parent_asin", pa.string()),
        ("title", pa.string()),
        ("main_category", pa.string()),
        ("categories", pa.list_(pa.string())),
        ("category_path", pa.string()),
        ("category_leaf", pa.string()),
        ("store", pa.string()),
        ("details_brand", pa.string()),
        ("brand", pa.string()),
        ("brand_normalized", pa.string()),
        ("brand_is_placeholder", pa.bool_()),
        ("brand_source", pa.string()),
        ("price_raw", pa.string()),
        ("price", pa.float64()),
        ("price_status", pa.string()),
        ("average_rating", pa.float64()),
        ("rating_number", pa.int64()),
        ("features", pa.list_(pa.string())),
        ("description", pa.string()),
        ("details", pa.string()),
        ("searchable_text", pa.string()),
        ("source_shard", pa.int16()),
    ]
)


@dataclass
class MetadataCleaningStats:
    """Row accounting for :func:`process_metadata`."""

    input_rows: int = 0
    output_rows: int = 0
    dropped_null_ids: int = 0
    dropped_duplicate_ids: int = 0
    details_json_errors: int = 0
    invalid_average_rating_set_null: int = 0
    invalid_rating_number_set_null: int = 0
    brand_placeholders: int = 0
    empty_title_after_cleaning: int = 0
    price_status: dict[str, int] = field(default_factory=dict)
    brand_source: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        """Return the stats as a plain dictionary."""
        return asdict(self)


def extract_details_brand(details: Any) -> tuple[str | None, bool]:
    """Return ``(brand, parse_error)`` from the JSON-encoded ``details`` string."""
    if is_missing(details) or not str(details).strip():
        return None, False
    try:
        parsed = json.loads(details)
    except (json.JSONDecodeError, TypeError):
        return None, True
    if not isinstance(parsed, dict):
        return None, False
    return clean_text(parsed.get("Brand")), False


def resolve_brand(details_brand: str | None, store: str | None) -> tuple[str | None, str | None]:
    """Prefer the explicit ``details.Brand`` value, then fall back to ``store``.

    Phase 1 profiling: when both exist they agree (case-insensitively) for
    ~96% of items; ``store`` is the only source for ~447k items.
    """
    if details_brand:
        return details_brand, BRAND_SOURCE_DETAILS
    if store:
        return store, BRAND_SOURCE_STORE
    return None, None


def clean_metadata_frame(
    df: pd.DataFrame, placeholders: frozenset[str], max_chars: int, shard_index: int
) -> tuple[pd.DataFrame, Counter[str]]:
    """Clean one batch of raw metadata rows; returns the frame and counters."""
    counters: Counter[str] = Counter()
    rows: list[dict[str, Any]] = []
    for rec in df.to_dict("records"):
        title = clean_text(rec["title"])
        categories = clean_text_list(rec["categories"])
        store = clean_text(rec["store"])
        details_brand, json_error = extract_details_brand(rec["details"])
        brand_raw, brand_source = resolve_brand(details_brand, store)
        brand, brand_key, is_placeholder = normalize_brand(brand_raw, placeholders)
        price, status = parse_price(rec["price"])
        features = clean_text_list(rec["features"])
        description_parts = clean_text_list(rec["description"])
        description = "\n".join(description_parts) or None

        rating = rec["average_rating"]
        if is_missing(rating) or not 1.0 <= rating <= 5.0:
            counters["invalid_average_rating"] += not is_missing(rating)
            rating = None
        n_ratings = rec["rating_number"]
        if is_missing(n_ratings) or n_ratings < 0:
            counters["invalid_rating_number"] += not is_missing(n_ratings)
            n_ratings = None

        category_path = " > ".join(categories) or None
        counters["details_json_errors"] += json_error
        counters["brand_placeholders"] += is_placeholder
        counters["empty_title"] += title is None
        counters[f"price_status:{status.value}"] += 1
        counters[f"brand_source:{brand_source}"] += 1

        rows.append(
            {
                "parent_asin": rec["parent_asin"],
                "title": title,
                "main_category": clean_text(rec["main_category"]),
                "categories": categories,
                "category_path": category_path,
                "category_leaf": categories[-1] if categories else None,
                "store": store,
                "details_brand": details_brand,
                "brand": brand,
                "brand_normalized": brand_key,
                "brand_is_placeholder": is_placeholder,
                "brand_source": brand_source,
                "price_raw": None if is_missing(rec["price"]) else str(rec["price"]),
                "price": price,
                "price_status": status.value,
                "average_rating": rating,
                "rating_number": n_ratings,
                "features": features,
                "description": description,
                "details": None if is_missing(rec["details"]) else rec["details"],
                "searchable_text": build_searchable_text(
                    (
                        title,
                        None if is_placeholder else brand,
                        category_path,
                        "\n".join(features),
                        description,
                    ),
                    max_chars,
                ),
                "source_shard": shard_index,
            }
        )
    return pd.DataFrame(rows, columns=METADATA_OUTPUT_SCHEMA.names), counters


def process_metadata(
    shard_paths: list[Path],
    output_path: Path,
    *,
    raw_dir: Path,
    placeholders: frozenset[str],
    max_chars: int,
    batch_size: int,
    row_group_size: int,
) -> MetadataCleaningStats:
    """Stream every metadata shard, clean it, and write one Parquet file.

    ``parent_asin`` is the item key. Phase 1 verified it is unique across all
    shards; rows with a null or repeated key would be dropped and counted.
    """
    stats = MetadataCleaningStats()
    seen_ids: set[str] = set()
    counters: Counter[str] = Counter()

    with AtomicParquetWriter(
        output_path, METADATA_OUTPUT_SCHEMA, raw_dir=raw_dir, row_group_size=row_group_size
    ) as writer:
        for shard_index, shard in enumerate(shard_paths):
            validate_schema(open_parquet(shard).schema_arrow, METADATA_RAW_SCHEMA, shard.name)
            for batch in iter_batches(shard, batch_size, columns=list(METADATA_RAW_SCHEMA)):
                df = batch.to_pandas()
                stats.input_rows += len(df)
                ids = df["parent_asin"]
                null_ids = ids.isna()
                dup_ids = ids.isin(seen_ids) | ids.duplicated(keep="first")
                stats.dropped_null_ids += int(null_ids.sum())
                stats.dropped_duplicate_ids += int((dup_ids & ~null_ids).sum())
                df = df.loc[~null_ids & ~dup_ids]
                seen_ids.update(df["parent_asin"].tolist())

                cleaned, batch_counters = clean_metadata_frame(
                    df, placeholders, max_chars, shard_index
                )
                counters.update(batch_counters)
                writer.write(
                    pa.Table.from_pandas(
                        cleaned, schema=METADATA_OUTPUT_SCHEMA, preserve_index=False
                    )
                )
            logger.info("Metadata shard %d/%d processed", shard_index + 1, len(shard_paths))

    stats.output_rows = writer.rows_written
    stats.details_json_errors = counters["details_json_errors"]
    stats.invalid_average_rating_set_null = counters["invalid_average_rating"]
    stats.invalid_rating_number_set_null = counters["invalid_rating_number"]
    stats.brand_placeholders = counters["brand_placeholders"]
    stats.empty_title_after_cleaning = counters["empty_title"]
    stats.price_status = {
        s.value: counters.get(f"price_status:{s.value}", 0) for s in PriceStatus
    }
    stats.brand_source = {
        str(k.split(":", 1)[1]): v for k, v in counters.items() if k.startswith("brand_source:")
    }
    return stats
