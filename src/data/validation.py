"""Validation of the Phase 1 processed outputs.

Reads only the columns each check needs. :func:`validate_processed_outputs`
raises :class:`OutputValidationError` listing every failed check, otherwise
returns a dictionary of the checks and their observed values.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

from src.data.amazon_metadata import METADATA_OUTPUT_SCHEMA
from src.data.esci import PRODUCTS_OUTPUT_SCHEMA, product_keys
from src.data.overlap import OVERLAP_SCHEMA
from src.data.parquet_io import DataValidationError
from src.data.pipeline import EXAMPLES_OUTPUT_COLUMNS, QUERY_SPLITS_OUTPUT_COLUMNS
from src.data.prices import PriceStatus
from src.data.splits import DATASET_SPLITS, SplitLeakageError, check_split_integrity
from src.utils.config import AppConfig

EXPECTED_COLUMNS: dict[str, list[str]] = {
    "esci_examples": EXAMPLES_OUTPUT_COLUMNS,
    "esci_query_splits": QUERY_SPLITS_OUTPUT_COLUMNS,
    "esci_products": PRODUCTS_OUTPUT_SCHEMA.names,
    "amazon_metadata": METADATA_OUTPUT_SCHEMA.names,
    "id_overlap": OVERLAP_SCHEMA.names,
}


class OutputValidationError(DataValidationError):
    """Raised when processed outputs fail validation."""


def validate_processed_outputs(config: AppConfig) -> dict[str, Any]:
    """Run every output check; raise if any fails."""
    outputs = config.data.outputs.all()
    checks: dict[str, Any] = {}
    failures: list[str] = []

    def check(name: str, ok: bool, observed: Any = None) -> None:
        checks[name] = {"passed": bool(ok), "observed": observed}
        if not ok:
            failures.append(f"{name} (observed: {observed})")

    for name, path in outputs.items():
        check(f"{name}:exists", path.is_file(), path.name)
        if not path.is_file():
            continue
        names = pq.read_schema(path).names
        missing = [c for c in EXPECTED_COLUMNS[name] if c not in names]
        check(f"{name}:schema", not missing, missing or "all expected columns present")
        check(f"{name}:non_empty", pq.ParquetFile(path).metadata.num_rows > 0)
    if failures:
        raise OutputValidationError("; ".join(failures))

    raw = config.data.esci
    raw_meta = pq.ParquetFile(raw.examples).metadata

    # --- examples & splits ----------------------------------------------------
    ex = pq.read_table(
        outputs["esci_examples"],
        columns=[
            "example_id",
            "query_id",
            "query_normalized",
            "product_id",
            "product_locale",
            "esci_label",
            "relevance_gain",
            "official_split",
            "dataset_split",
        ],
    ).to_pandas()
    check(
        "examples:row_count_vs_raw",
        len(ex) <= raw_meta.num_rows,
        {"processed": len(ex), "raw": raw_meta.num_rows},
    )
    check("examples:unique_example_id", not ex["example_id"].duplicated().any())
    check(
        "examples:dataset_split_values",
        set(ex["dataset_split"].unique()) <= set(DATASET_SPLITS),
        sorted(ex["dataset_split"].unique()),
    )
    gains = config.preprocessing.relevance_gains
    expected_gain = ex["esci_label"].map(gains).to_numpy(dtype="float32")
    check(
        "examples:relevance_gain_matches_label",
        bool(np.allclose(ex["relevance_gain"].to_numpy(), expected_gain)),
    )
    raw_test = int(
        pc.sum(pc.equal(pq.read_table(raw.examples, columns=["split"])["split"], "test")).as_py()
    )
    check(
        "examples:official_test_preserved",
        int((ex["dataset_split"] == "test").sum()) == raw_test,
        {
            "processed_test_rows": int((ex["dataset_split"] == "test").sum()),
            "raw_test_rows": raw_test,
        },
    )
    try:
        integrity = check_split_integrity(ex)
        check("examples:split_integrity", True, integrity.as_dict())
    except SplitLeakageError as exc:
        check("examples:split_integrity", False, str(exc))

    qs = pq.read_table(
        outputs["esci_query_splits"], columns=["query_id", "dataset_split"]
    ).to_pandas()
    check("query_splits:unique_query_id", not qs["query_id"].duplicated().any())
    check("query_splits:same_queries_as_examples", set(qs["query_id"]) == set(ex["query_id"]))
    used = ex[ex["dataset_split"] != "excluded"].drop_duplicates("query_id")
    merged = used.merge(qs, on="query_id", suffixes=("_ex", "_qs"))
    check(
        "query_splits:consistent_with_examples",
        bool((merged["dataset_split_ex"] == merged["dataset_split_qs"]).all()),
    )

    # --- products ---------------------------------------------------------------
    prod = pq.read_table(outputs["esci_products"], columns=["product_id", "product_locale"])
    keys = product_keys(prod["product_id"], prod["product_locale"])
    check(
        "products:no_null_keys",
        prod["product_id"].null_count == 0 and prod["product_locale"].null_count == 0,
    )
    check("products:unique_product_locale", len(pc.unique(keys)) == prod.num_rows)
    ex_keys = pc.unique(
        product_keys(
            pc.cast(ex["product_id"].to_numpy(), "string"),
            pc.cast(ex["product_locale"].astype(str).to_numpy(), "string"),
        )
    )
    missing_keys = int(
        pc.sum(pc.invert(pc.is_in(ex_keys, value_set=keys.combine_chunks()))).as_py()
    )
    check("products:every_example_product_present", missing_keys == 0, missing_keys)
    del ex

    # --- metadata ---------------------------------------------------------------
    meta = pq.read_table(
        outputs["amazon_metadata"],
        columns=["parent_asin", "price", "price_status", "average_rating"],
    ).to_pandas()
    check("metadata:unique_parent_asin", not meta["parent_asin"].duplicated().any())
    valid = meta["price_status"] == PriceStatus.VALID.value
    check("metadata:price_present_iff_valid", bool((meta["price"].notna() == valid).all()))
    check("metadata:prices_positive", bool((meta.loc[valid, "price"] > 0).all()))
    ratings = meta["average_rating"].dropna()
    check("metadata:ratings_in_1_5", bool(ratings.between(1, 5).all()))

    # --- overlap ----------------------------------------------------------------
    ov = pq.read_table(outputs["id_overlap"]).to_pandas()
    check("overlap:ids_in_metadata", bool(ov["product_id"].isin(meta["parent_asin"]).all()))
    ov_keys = product_keys(
        pc.cast(ov["product_id"].to_numpy(), "string"),
        pc.cast(ov["product_locale"].to_numpy(), "string"),
    )
    check(
        "overlap:keys_in_esci_products",
        bool(pc.all(pc.is_in(ov_keys, value_set=keys.combine_chunks())).as_py()),
    )
    check("overlap:jaccard_in_0_1", bool(ov["title_jaccard"].between(0, 1).all()))

    if failures:
        raise OutputValidationError("; ".join(failures))
    return checks
