"""Lightweight inventory of the raw dataset files.

Only filesystem metadata (``Path.stat``) is used — files are never opened or
loaded, so this is safe to run against multi-gigabyte Parquet files.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.utils.config import AppConfig

ESCI = "amazon_esci"
AMAZON_REVIEWS_METADATA = "amazon_reviews_metadata"


@dataclass(frozen=True)
class DatasetFileStatus:
    """Existence and size of one expected dataset file."""

    dataset: str
    path: Path
    exists: bool
    size_bytes: int | None

    @property
    def size_human(self) -> str:
        """Human-readable size, or ``"missing"`` if the file does not exist."""
        return format_bytes(self.size_bytes) if self.size_bytes is not None else "missing"


def format_bytes(num_bytes: int) -> str:
    """Format a byte count using binary units (e.g. ``1.03 GiB``)."""
    size = float(num_bytes)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if size < 1024 or unit == "GiB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.2f} {unit}"
        size /= 1024
    raise AssertionError("unreachable")  # pragma: no cover


def expected_dataset_files(config: AppConfig) -> list[tuple[str, Path]]:
    """List every raw file the project expects, tagged with its dataset name."""
    esci = config.data.esci
    files: list[tuple[str, Path]] = [
        (ESCI, esci.examples),
        (ESCI, esci.products),
        (ESCI, esci.sources),
    ]
    files.extend(
        (AMAZON_REVIEWS_METADATA, shard) for shard in config.data.amazon_reviews.metadata_shards
    )
    return files


def inspect_dataset_files(config: AppConfig) -> list[DatasetFileStatus]:
    """Check existence and size of each expected dataset file without reading it."""
    statuses: list[DatasetFileStatus] = []
    for dataset, path in expected_dataset_files(config):
        try:
            size: int | None = path.stat().st_size if path.is_file() else None
        except OSError:
            size = None
        statuses.append(
            DatasetFileStatus(dataset=dataset, path=path, exists=size is not None, size_bytes=size)
        )
    return statuses
