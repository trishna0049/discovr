"""Raw dataset availability — filename and size checks only.

No dataset file is opened or read. Run without these checks (e.g. in CI, where
the datasets are not present) with:  pytest -m "not data"
"""

from __future__ import annotations

import pytest

from src.data.inventory import (
    AMAZON_REVIEWS_METADATA,
    ESCI,
    expected_dataset_files,
    inspect_dataset_files,
)
from src.utils.config import AppConfig

pytestmark = pytest.mark.data

ESCI_FILES = {
    "shopping_queries_dataset_examples.parquet",
    "shopping_queries_dataset_products.parquet",
    "shopping_queries_dataset_sources.csv",
}
# Conservative lower bounds that catch truncated/failed downloads without
# pinning exact byte counts.
MIN_SIZE_BYTES = {
    "shopping_queries_dataset_examples.parquet": 10 * 1024**2,
    "shopping_queries_dataset_products.parquet": 500 * 1024**2,
    "shopping_queries_dataset_sources.csv": 100 * 1024,
}
MIN_SHARD_SIZE_BYTES = 50 * 1024**2


def test_expected_inventory_is_complete(config: AppConfig) -> None:
    expected = expected_dataset_files(config)
    assert {p.name for d, p in expected if d == ESCI} == ESCI_FILES
    assert sum(1 for d, _ in expected if d == AMAZON_REVIEWS_METADATA) == 10


@pytest.mark.parametrize("filename", sorted(ESCI_FILES))
def test_esci_file_present_with_plausible_size(config: AppConfig, filename: str) -> None:
    path = config.data.esci.dir / filename
    assert path.is_file(), f"Missing ESCI file: {path}"
    assert path.stat().st_size >= MIN_SIZE_BYTES[filename], f"{filename} looks truncated"


def test_all_metadata_shards_present_with_plausible_size(config: AppConfig) -> None:
    statuses = [s for s in inspect_dataset_files(config) if s.dataset == AMAZON_REVIEWS_METADATA]
    missing = [s.path.name for s in statuses if not s.exists]
    assert not missing, f"Missing metadata shards: {missing}"
    small = [s.path.name for s in statuses if (s.size_bytes or 0) < MIN_SHARD_SIZE_BYTES]
    assert not small, f"Suspiciously small metadata shards: {small}"


def test_reviews_directory_exists(config: AppConfig) -> None:
    # Review files are added in a later phase; only the directory is expected now.
    assert config.data.amazon_reviews.reviews_dir.is_dir()
