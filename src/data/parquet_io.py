"""Memory-conscious Parquet I/O with raw-data write protection.

* :func:`iter_batches` streams a file batch by batch (``pre_buffer`` disabled so
  a single huge row group is not buffered in full).
* :class:`AtomicParquetWriter` writes to a temporary file and moves it into
  place only on success, so a crash never leaves a half-written output.
* Every writer refuses to write anywhere inside the raw-data directory.
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Sequence
from pathlib import Path
from types import TracebackType

import pyarrow as pa
import pyarrow.parquet as pq

from src.utils.logger import get_logger

logger = get_logger(__name__)

_READ_BUFFER_BYTES = 8 * 2**20


class RawDataWriteError(PermissionError):
    """Raised when code attempts to write inside the raw-data directory."""


class DataValidationError(ValueError):
    """Raised when data does not meet a documented expectation."""


def ensure_not_raw(path: Path, raw_dir: Path) -> None:
    """Raise :class:`RawDataWriteError` if ``path`` lies inside ``raw_dir``."""
    if path.resolve().is_relative_to(raw_dir.resolve()):
        raise RawDataWriteError(f"Refusing to write inside the raw-data directory: {path}")


def open_parquet(path: Path) -> pq.ParquetFile:
    """Open a Parquet file for streaming reads."""
    return pq.ParquetFile(path, pre_buffer=False, buffer_size=_READ_BUFFER_BYTES)


def iter_batches(
    path: Path, batch_size: int, columns: Sequence[str] | None = None
) -> Iterator[pa.RecordBatch]:
    """Yield record batches from ``path`` without loading the whole file."""
    parquet_file = open_parquet(path)
    yield from parquet_file.iter_batches(
        batch_size=batch_size, columns=list(columns) if columns else None
    )


def validate_schema(schema: pa.Schema, expected: dict[str, pa.DataType], source: str) -> None:
    """Check that ``schema`` has every expected column with the expected type.

    Raises:
        DataValidationError: Listing every missing column and type mismatch.
    """
    problems: list[str] = []
    for name, dtype in expected.items():
        idx = schema.get_field_index(name)
        if idx < 0:
            problems.append(f"missing column '{name}'")
        elif not schema.field(idx).type.equals(dtype):
            problems.append(f"column '{name}' is {schema.field(idx).type}, expected {dtype}")
    if problems:
        raise DataValidationError(f"{source}: " + "; ".join(problems))


class AtomicParquetWriter:
    """Stream tables into one Parquet file, committed atomically on success.

    Incoming tables are buffered until ``row_group_size`` rows are available so
    the output has evenly sized row groups regardless of input batch sizes.
    """

    def __init__(
        self, path: Path, schema: pa.Schema, *, raw_dir: Path, row_group_size: int
    ) -> None:
        ensure_not_raw(path, raw_dir)
        self.path = path
        self.schema = schema
        self.row_group_size = row_group_size
        self.rows_written = 0
        self._tmp_path = path.with_name(path.name + ".tmp")
        self._writer: pq.ParquetWriter | None = None
        self._pending: list[pa.Table] = []
        self._pending_rows = 0

    def __enter__(self) -> AtomicParquetWriter:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._writer = pq.ParquetWriter(self._tmp_path, self.schema, compression="zstd")
        return self

    def write(self, table: pa.Table) -> None:
        """Buffer ``table`` (cast to the writer schema) and flush full row groups."""
        if table.num_rows == 0:
            return
        self._pending.append(table.select(self.schema.names).cast(self.schema))
        self._pending_rows += table.num_rows
        if self._pending_rows >= self.row_group_size:
            self._flush(final=False)

    def _flush(self, *, final: bool) -> None:
        """Write complete row groups; on ``final`` also write the remainder."""
        if not self._pending or self._writer is None:
            return
        combined = pa.concat_tables(self._pending)
        n_write = combined.num_rows
        if not final:
            n_write -= n_write % self.row_group_size
        if n_write:
            self._writer.write_table(combined.slice(0, n_write), row_group_size=self.row_group_size)
            self.rows_written += n_write
        remainder = combined.slice(n_write)
        self._pending = [remainder] if remainder.num_rows else []
        self._pending_rows = remainder.num_rows

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        try:
            if exc_type is None:
                self._flush(final=True)
        finally:
            if self._writer is not None:
                self._writer.close()
        if exc_type is None:
            os.replace(self._tmp_path, self.path)
            logger.info("Wrote %s rows to %s", f"{self.rows_written:,}", self.path)
        else:
            self._tmp_path.unlink(missing_ok=True)
            logger.error("Aborted writing %s; temporary file removed", self.path)


def write_table_atomic(table: pa.Table, path: Path, *, raw_dir: Path, row_group_size: int) -> int:
    """Write an in-memory table atomically; returns the number of rows written."""
    with AtomicParquetWriter(
        path, table.schema, raw_dir=raw_dir, row_group_size=row_group_size
    ) as writer:
        writer.write(table)
    return writer.rows_written
