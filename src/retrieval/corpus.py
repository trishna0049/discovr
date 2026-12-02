"""Product documents for BM25, streamed from the processed ESCI catalogue.

Inspected schema (``data/processed/esci/products.parquet``): ``product_id``,
``product_locale``, ``product_title``, ``product_description``,
``product_bullet_point``, ``product_brand``, ``brand_normalized``,
``brand_is_placeholder``, ``product_color``, ``searchable_text``,
``referenced_in_examples``. There is **no price or category column**.

Document text = the configured fields joined with ``" | "`` (default: title, brand,
colour, bullet points). Rules:

* ``product_brand`` is skipped when ``brand_is_placeholder`` is true, so "Generic",
  "Unknown", "ノーブランド品"... never become brand terms;
* missing fields are skipped; nothing is invented or imputed;
* one document per ``(product_id, product_locale)``; duplicate keys keep the first
  occurrence and are counted (Phase 1 found none);
* locales are separate — each index is built from one locale's rows only;
* document order = catalogue row order (deterministic); ``doc_id`` = position.

No relevance labels and no query text are used. Amazon Reviews metadata is not
merged (the optional, verified-US-only enrichment stays off).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from src.data.parquet_io import open_parquet
from src.utils.config import CorpusConfig

DOC_SEPARATOR = " | "
META_COLUMNS = (
    "product_id",
    "product_locale",
    "product_title",
    "product_brand",
    "brand_normalized",
    "brand_is_placeholder",
)


@dataclass
class CorpusBatch:
    """One batch of documents of a single locale."""

    product_ids: list[str]
    titles: list[str | None]
    brands: list[str | None]  # display brand, None for missing/placeholder
    brand_keys: list[str | None]  # normalised brand, None for missing/placeholder
    texts: list[str]


@dataclass
class CorpusStats:
    """Row accounting while streaming one locale."""

    rows_in_locale: int = 0
    documents: int = 0
    duplicate_keys_skipped: int = 0
    out_of_scope_skipped: int = 0
    placeholder_brands_skipped: int = 0
    empty_documents: int = 0
    field_present: dict[str, int] = field(default_factory=dict)


def document_text(row: dict[str, object], fields: tuple[str, ...]) -> str:
    """Join the configured fields of one catalogue row (placeholder brands skipped)."""
    parts: list[str] = []
    for name in fields:
        value = row.get(name)
        if name == "product_brand" and row.get("brand_is_placeholder"):
            continue
        if isinstance(value, str) and value.strip():
            parts.append(value.strip())
    return DOC_SEPARATOR.join(parts)


def iter_locale_documents(
    products_path: Path,
    locale: str,
    config: CorpusConfig,
    batch_size: int,
    stats: CorpusStats,
    allowed_keys: set[tuple[str, str]] | None = None,
) -> Iterator[CorpusBatch]:
    """Stream documents of ``locale`` in catalogue order.

    Row groups that contain no rows of the locale are skipped using a cheap
    single-column read, so building the small es/jp indexes does not decode the
    whole catalogue.
    """
    parquet_file = open_parquet(products_path)
    columns = list(dict.fromkeys([*META_COLUMNS, *config.fields]))
    seen: set[str] = set()
    pending: dict[str, list] = {k: [] for k in ("ids", "titles", "brands", "keys", "texts")}

    for group in range(parquet_file.metadata.num_row_groups):
        locales = parquet_file.read_row_group(group, columns=["product_locale"])["product_locale"]
        if not pc.any(pc.equal(locales, locale)).as_py():
            continue
        table = parquet_file.read_row_group(group, columns=columns)
        table = table.filter(pc.equal(table["product_locale"], locale))
        for row in _rows(table):
            stats.rows_in_locale += 1
            pid = row["product_id"]
            if pid in seen:
                stats.duplicate_keys_skipped += 1
                continue
            seen.add(pid)
            if allowed_keys is not None and (locale, pid) not in allowed_keys:
                stats.out_of_scope_skipped += 1
                continue
            placeholder = bool(row.get("brand_is_placeholder"))
            stats.placeholder_brands_skipped += placeholder and bool(row.get("product_brand"))
            for name in config.fields:
                value = row.get(name)
                if isinstance(value, str) and value.strip():
                    stats.field_present[name] = stats.field_present.get(name, 0) + 1
            text = document_text(row, config.fields)
            stats.empty_documents += not text
            pending["ids"].append(pid)
            pending["titles"].append(row.get("product_title"))
            pending["brands"].append(None if placeholder else row.get("product_brand"))
            pending["keys"].append(None if placeholder else row.get("brand_normalized"))
            pending["texts"].append(text)
            stats.documents += 1
            if len(pending["ids"]) >= batch_size:
                yield _take(pending)
    if pending["ids"]:
        yield _take(pending)


def _take(pending: dict[str, list]) -> CorpusBatch:
    batch = CorpusBatch(
        list(pending["ids"]),
        list(pending["titles"]),
        list(pending["brands"]),
        list(pending["keys"]),
        list(pending["texts"]),
    )
    for values in pending.values():
        values.clear()
    return batch


def _rows(table: pa.Table) -> Iterator[dict[str, object]]:
    columns = {name: table.column(name).to_pylist() for name in table.column_names}
    for i in range(table.num_rows):
        yield {name: values[i] for name, values in columns.items()}


def train_referenced_keys(examples_path: Path) -> set[tuple[str, str]]:
    """``(locale, product_id)`` of products judged for official-train queries only."""
    table = pq.read_table(
        examples_path,
        columns=["product_id", "product_locale"],
        filters=[("dataset_split", "=", "train")],
    )
    return set(
        zip(table["product_locale"].to_pylist(), table["product_id"].to_pylist(), strict=True)
    )
