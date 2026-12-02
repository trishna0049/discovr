"""Validity of the real Phase 1 outputs under data/processed/.

These tests read processed files (column subsets only) and are marked ``data``.
They are skipped when the outputs have not been generated yet; run
``python scripts/preprocess_data.py`` first.
"""

from __future__ import annotations

import pyarrow.parquet as pq
import pytest

from src.data.splits import EXCLUDED, TEST, check_split_integrity
from src.data.validation import EXPECTED_COLUMNS, validate_processed_outputs
from src.utils.config import AppConfig

pytestmark = pytest.mark.data


@pytest.fixture
def outputs_ready(config: AppConfig) -> AppConfig:
    missing = [p.name for p in config.data.outputs.all().values() if not p.is_file()]
    if missing:
        pytest.skip(f"processed outputs not generated yet: {missing}")
    return config


def test_outputs_are_readable_parquet_with_expected_columns(outputs_ready: AppConfig) -> None:
    for name, path in outputs_ready.data.outputs.all().items():
        parquet_file = pq.ParquetFile(path)
        assert parquet_file.metadata.num_rows > 0, name
        assert set(EXPECTED_COLUMNS[name]) <= set(parquet_file.schema_arrow.names), name


def test_outputs_live_outside_raw_directory(outputs_ready: AppConfig) -> None:
    raw = outputs_ready.data.raw_dir
    for path in outputs_ready.data.outputs.all().values():
        assert not path.resolve().is_relative_to(raw.resolve())


def test_full_output_validation_passes(outputs_ready: AppConfig) -> None:
    checks = validate_processed_outputs(outputs_ready)
    assert all(c["passed"] for c in checks.values())


def test_no_query_leakage_in_processed_examples(outputs_ready: AppConfig) -> None:
    ex = pq.read_table(
        outputs_ready.data.outputs.esci_examples,
        columns=[
            "query_id",
            "query_normalized",
            "product_locale",
            "official_split",
            "dataset_split",
        ],
    ).to_pandas()
    report = check_split_integrity(ex)
    assert all(v == 0 for v in report.as_dict().values())
    assert set(ex["dataset_split"].unique()) <= {"train", "validation", "test", EXCLUDED}


def test_official_test_row_count_unchanged(outputs_ready: AppConfig) -> None:
    raw = pq.read_table(outputs_ready.data.esci.examples, columns=["split"]).to_pandas()
    ex = pq.read_table(outputs_ready.data.outputs.esci_examples, columns=["dataset_split"])
    processed_test = sum(1 for v in ex["dataset_split"].to_pylist() if v == TEST)
    assert processed_test == int((raw["split"] == TEST).sum())
