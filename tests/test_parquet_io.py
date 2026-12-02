"""Parquet writing: atomicity, row groups, schema checks and raw-data protection."""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.data.parquet_io import (
    AtomicParquetWriter,
    DataValidationError,
    RawDataWriteError,
    ensure_not_raw,
    iter_batches,
    validate_schema,
    write_table_atomic,
)

SCHEMA = pa.schema([("id", pa.int64()), ("name", pa.string())])


def _table(n: int, start: int = 0) -> pa.Table:
    return pa.table({"id": range(start, start + n), "name": [f"n{i}" for i in range(n)]})


def test_writer_buffers_into_requested_row_groups(tmp_path: Path) -> None:
    out = tmp_path / "out" / "data.parquet"
    with AtomicParquetWriter(out, SCHEMA, raw_dir=tmp_path / "raw", row_group_size=10) as w:
        for i in range(5):
            w.write(_table(7, start=i * 7))
    meta = pq.ParquetFile(out).metadata
    assert meta.num_rows == 35 and w.rows_written == 35
    assert [meta.row_group(i).num_rows for i in range(meta.num_row_groups)] == [10, 10, 10, 5]
    assert pq.read_table(out)["id"].to_pylist() == list(range(35))


def test_failed_write_leaves_no_output(tmp_path: Path) -> None:
    out = tmp_path / "data.parquet"
    with (
        pytest.raises(RuntimeError),
        AtomicParquetWriter(out, SCHEMA, raw_dir=tmp_path / "raw", row_group_size=10) as w,
    ):
        w.write(_table(3))
        raise RuntimeError("boom")
    assert not out.exists()
    assert not (tmp_path / "data.parquet.tmp").exists()


def test_failed_write_keeps_previous_output(tmp_path: Path) -> None:
    out = tmp_path / "data.parquet"
    write_table_atomic(_table(4), out, raw_dir=tmp_path / "raw", row_group_size=10)
    with (
        pytest.raises(RuntimeError),
        AtomicParquetWriter(out, SCHEMA, raw_dir=tmp_path / "raw", row_group_size=10),
    ):
        raise RuntimeError("boom")
    assert pq.read_table(out).num_rows == 4


def test_writes_inside_raw_directory_are_refused(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    with pytest.raises(RawDataWriteError):
        ensure_not_raw(raw / "esci" / "x.parquet", raw)
    with pytest.raises(RawDataWriteError):
        write_table_atomic(_table(1), raw / "x.parquet", raw_dir=raw, row_group_size=10)
    assert not (raw / "x.parquet").exists()
    ensure_not_raw(tmp_path / "processed" / "x.parquet", raw)  # no error


def test_iter_batches_streams_selected_columns(tmp_path: Path) -> None:
    path = tmp_path / "data.parquet"
    pq.write_table(_table(25), path)
    batches = list(iter_batches(path, batch_size=10, columns=["id"]))
    assert [b.num_rows for b in batches] == [10, 10, 5]
    assert batches[0].schema.names == ["id"]


def test_validate_schema_reports_missing_and_mistyped_columns() -> None:
    schema = pa.schema([("id", pa.string())])
    with pytest.raises(DataValidationError) as info:
        validate_schema(schema, {"id": pa.int64(), "name": pa.string()}, "file.parquet")
    message = str(info.value)
    assert "missing column 'name'" in message and "column 'id' is string" in message
    validate_schema(SCHEMA, {"id": pa.int64()}, "ok")  # subset of columns is fine
