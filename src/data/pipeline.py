"""Phase 1 preprocessing pipeline: ESCI, Amazon metadata, and ID-overlap analysis.

Each ``run_*`` function reads raw (or earlier processed) data, writes its
outputs atomically under ``data/processed/`` and returns a JSON-serialisable
summary. Nothing here writes inside ``data/raw/``.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from src.data.amazon_metadata import process_metadata
from src.data.esci import (
    clean_examples,
    load_examples,
    load_sources,
    process_products,
    product_keys,
)
from src.data.overlap import (
    OVERLAP_SCHEMA,
    build_overlap_table,
    find_matching_ids,
    summarize_overlap,
)
from src.data.parquet_io import write_table_atomic
from src.data.splits import (
    DATASET_SPLITS,
    LABELS,
    apply_query_splits,
    assign_query_splits,
    build_query_table,
    check_split_integrity,
)
from src.utils.config import AppConfig
from src.utils.logger import get_logger

logger = get_logger(__name__)

EXAMPLES_OUTPUT_COLUMNS = [
    "example_id",
    "query_id",
    "query",
    "query_normalized",
    "query_source",
    "product_id",
    "product_locale",
    "esci_label",
    "relevance_gain",
    "small_version",
    "large_version",
    "official_split",
    "dataset_split",
]
QUERY_SPLITS_OUTPUT_COLUMNS = [
    "query_id",
    "query",
    "query_normalized",
    "product_locale",
    "query_group",
    "query_source",
    "official_split",
    "mixed_official_split",
    "dataset_split",
    "exclusion_reason",
    "in_small_version",
    "n_examples",
    "n_small_version_examples",
    "n_official_test_examples",
    *(f"n_label_{label}" for label in LABELS),
]


def _to_arrow(df: pd.DataFrame, columns: list[str]) -> pa.Table:
    """Convert to Arrow with categoricals stored as plain strings."""
    frame = df.loc[:, columns].copy()
    for col in frame.columns:
        if isinstance(frame[col].dtype, pd.CategoricalDtype):
            frame[col] = frame[col].astype(str)
    table = pa.Table.from_pandas(frame, preserve_index=False)
    return table.cast(pa.schema([_plain_string(f) for f in table.schema]))


def _plain_string(field: pa.Field) -> pa.Field:
    """Store ``large_string`` columns as ``string`` for consistent output schemas."""
    return field.with_type(pa.string()) if pa.types.is_large_string(field.type) else field


def summarize_splits(examples: pd.DataFrame) -> dict[str, Any]:
    """Query / example counts and label mix per dataset split."""
    summary: dict[str, Any] = {}
    split = examples["dataset_split"].astype(str)
    for name in DATASET_SPLITS:
        part = examples.loc[split.eq(name)]
        labels = part["esci_label"].astype(str).value_counts()
        summary[name] = {
            "examples": len(part),
            "queries": int(part["query_id"].nunique()),
            "queries_by_locale": {
                str(k): int(v)
                for k, v in part.groupby("product_locale", observed=True)["query_id"]
                .nunique()
                .items()
            },
            "small_version_examples": int(part["small_version"].sum()),
            "small_version_queries": int(part.loc[part["small_version"], "query_id"].nunique()),
            "label_counts": {label: int(labels.get(label, 0)) for label in LABELS},
        }
    return summary


def run_esci_examples(config: AppConfig) -> dict[str, Any]:
    """Clean ESCI examples and assign leakage-safe query-level splits."""
    pre, outputs, raw_dir = config.preprocessing, config.data.outputs, config.data.raw_dir

    raw = load_examples(config.data.esci.examples)
    examples, example_stats = clean_examples(raw, pre.relevance_gains)
    del raw
    sources = load_sources(config.data.esci.sources)
    examples = examples.merge(sources, on="query_id", how="left", validate="many_to_one")
    missing_source = int(examples["query_source"].isna().sum())

    query_table = build_query_table(examples).merge(
        sources, on="query_id", how="left", validate="one_to_one"
    )
    query_splits = assign_query_splits(
        query_table, pre.validation_fraction, config.project.random_seed
    )
    examples = apply_query_splits(examples, query_splits)
    integrity = check_split_integrity(examples)
    logger.info("Split integrity checks passed: %s", integrity.as_dict())

    examples = examples.sort_values("example_id", kind="stable")
    write_table_atomic(
        _to_arrow(examples, EXAMPLES_OUTPUT_COLUMNS),
        outputs.esci_examples,
        raw_dir=raw_dir,
        row_group_size=pre.row_group_size * 5,
    )
    write_table_atomic(
        _to_arrow(query_splits, QUERY_SPLITS_OUTPUT_COLUMNS),
        outputs.esci_query_splits,
        raw_dir=raw_dir,
        row_group_size=pre.row_group_size * 5,
    )

    excluded = query_splits[query_splits["exclusion_reason"].notna()]
    excluded_detail = [
        {
            "query_id": int(r.query_id),
            "query": r.query,
            "product_locale": r.product_locale,
            "reason": r.exclusion_reason,
            "excluded_rows": int(r.n_examples - r.n_official_test_examples),
        }
        for r in excluded.sort_values("query_id").itertuples()
    ]
    shared_groups = int(query_splits["query_group"].duplicated().sum())
    return {
        "examples": {**vars(example_stats), "examples_missing_query_source": missing_source},
        "splits": {
            "rules": {
                "unit": "query group = (product_locale, query_normalized)",
                "validation_fraction_of_official_train_groups": pre.validation_fraction,
                "seed": config.project.random_seed,
                "stratified_by": ["product_locale", "in_small_version"],
            },
            "query_ids_sharing_a_group_with_another_query_id": shared_groups,
            "excluded_queries": excluded_detail,
            "integrity": integrity.as_dict(),
            "by_split": summarize_splits(examples),
        },
    }


def run_esci_products(config: AppConfig) -> dict[str, Any]:
    """Stream-clean the ESCI product catalogue (needs the cleaned examples)."""
    pre, outputs = config.preprocessing, config.data.outputs
    examples = pq.read_table(outputs.esci_examples, columns=["product_id", "product_locale"])
    example_keys = pc.unique(product_keys(examples["product_id"], examples["product_locale"]))
    del examples
    stats = process_products(
        config.data.esci.products,
        outputs.esci_products,
        example_keys=example_keys,
        raw_dir=config.data.raw_dir,
        placeholders=pre.brand_placeholders,
        max_chars=pre.searchable_text_max_chars,
        batch_size=pre.batch_size,
        row_group_size=pre.row_group_size,
    )
    return stats.as_dict()


def run_metadata(config: AppConfig) -> dict[str, Any]:
    """Clean the Amazon Reviews 2023 Electronics metadata shards."""
    pre = config.preprocessing
    stats = process_metadata(
        list(config.data.amazon_reviews.metadata_shards),
        config.data.outputs.amazon_metadata,
        raw_dir=config.data.raw_dir,
        placeholders=pre.brand_placeholders,
        max_chars=pre.searchable_text_max_chars,
        batch_size=20_000,
        row_group_size=pre.row_group_size,
    )
    return stats.as_dict()


def run_overlap(config: AppConfig) -> dict[str, Any]:
    """Measure exact product-ID overlap between cleaned ESCI and Amazon metadata."""
    outputs = config.data.outputs
    esci_ids = pq.read_table(outputs.esci_products, columns=["product_id", "product_locale"])
    meta_ids = pq.read_table(outputs.amazon_metadata, columns=["parent_asin"])["parent_asin"]
    mask = find_matching_ids(esci_ids["product_id"], meta_ids)
    matched = pc.unique(pc.filter(esci_ids["product_id"], mask)).to_pylist()
    logger.info("Exact ID matches: %s distinct ESCI product_ids", f"{len(matched):,}")

    esci_titles = pq.read_table(
        outputs.esci_products,
        columns=["product_id", "product_locale", "product_title"],
        filters=[("product_id", "in", matched)],
    ).to_pandas()
    meta_titles = pq.read_table(
        outputs.amazon_metadata,
        columns=["parent_asin", "title"],
        filters=[("parent_asin", "in", matched)],
    ).to_pandas()
    overlap = build_overlap_table(
        esci_titles, meta_titles, config.preprocessing.overlap_title_jaccard_threshold
    )
    write_table_atomic(
        pa.Table.from_pandas(overlap, schema=OVERLAP_SCHEMA, preserve_index=False),
        outputs.id_overlap,
        raw_dir=config.data.raw_dir,
        row_group_size=config.preprocessing.row_group_size,
    )
    examples = pq.read_table(
        outputs.esci_examples,
        columns=["query_id", "product_id", "product_locale", "dataset_split"],
    ).to_pandas()
    summary = summarize_overlap(esci_ids.to_pandas(), overlap, len(meta_ids), examples)
    summary["title_jaccard_threshold"] = config.preprocessing.overlap_title_jaccard_threshold
    summary["decision"] = (
        "Datasets kept separate. Exact-ID matches are recorded in the overlap table only; "
        "no metadata is attached to ESCI products."
    )
    return summary
