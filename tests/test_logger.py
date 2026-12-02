"""Logging must initialise, write timestamped records, and be idempotent."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest

from src.utils.config import AppConfig, LoggingConfig
from src.utils.logger import get_logger, setup_logging

TIMESTAMP = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}[+-]\d{4} \| INFO")


def _flush() -> None:
    for handler in logging.getLogger().handlers:
        handler.flush()


@pytest.fixture
def log_config(config: AppConfig, tmp_path: Path) -> Iterator[LoggingConfig]:
    """Logging config that writes to a temporary file instead of logs/."""
    yield replace(config.logging, log_file=tmp_path / "test.log", console=False)
    # Detach file handlers so the temporary file can be removed on Windows.
    root = logging.getLogger()
    for handler in [h for h in root.handlers if getattr(h, "_discovr_handler", False)]:
        root.removeHandler(handler)
        handler.close()


def test_text_logging_writes_timestamped_line(log_config: LoggingConfig) -> None:
    setup_logging(log_config)
    get_logger("tests.logger").info("hello from tests")
    _flush()
    lines = log_config.log_file.read_text(encoding="utf-8").splitlines()
    assert any(TIMESTAMP.match(line) and "hello from tests" in line for line in lines)


def test_json_logging_emits_structured_records(log_config: LoggingConfig) -> None:
    setup_logging(replace(log_config, format="json"))
    get_logger("tests.logger").info("structured", extra={"query_id": 17})
    _flush()
    record = json.loads(log_config.log_file.read_text(encoding="utf-8").splitlines()[-1])
    assert record["message"] == "structured"
    assert record["level"] == "INFO"
    assert record["logger"] == "tests.logger"
    assert record["query_id"] == 17
    assert "timestamp" in record


def test_setup_logging_is_idempotent(log_config: LoggingConfig) -> None:
    setup_logging(log_config)
    setup_logging(log_config)
    ours = [h for h in logging.getLogger().handlers if getattr(h, "_discovr_handler", False)]
    assert len(ours) == 1  # console disabled -> only the file handler


def test_log_level_is_applied(log_config: LoggingConfig) -> None:
    root = setup_logging(replace(log_config, level="WARNING"))
    assert root.level == logging.WARNING
