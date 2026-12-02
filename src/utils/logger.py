"""Structured, timestamped logging for DISCovr.

Call :func:`setup_logging` once at an application entry point (script, API
startup, dashboard), then obtain loggers anywhere with :func:`get_logger`.

Two output formats are supported:

* ``text`` — ``2026-12-02T11:30:00+0000 | INFO     | src.data:42 | message``
* ``json`` — one JSON object per line, suitable for log aggregation tools.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from typing import Any

from src.utils.config import LoggingConfig, get_config

TEXT_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s:%(lineno)d | %(message)s"
DATE_FORMAT = "%Y-%m-%dT%H:%M:%S%z"

# Attribute used to tag handlers installed by this module, so that repeated
# setup calls replace them instead of stacking duplicates.
_HANDLER_TAG = "_discovr_handler"

# Standard LogRecord attributes; anything else passed via ``extra=`` is emitted
# as a structured field by :class:`JsonFormatter`.
_RESERVED_RECORD_ATTRS = frozenset(
    vars(logging.LogRecord("", 0, "", 0, "", None, None)).keys() | {"message", "asctime"}
)


class JsonFormatter(logging.Formatter):
    """Format log records as single-line JSON objects with UTC timestamps."""

    def format(self, record: logging.LogRecord) -> str:
        """Serialise ``record`` to JSON, including any ``extra=`` fields."""
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "module": record.module,
            "line": record.lineno,
            "message": record.getMessage(),
        }
        for key, value in vars(record).items():
            if key not in _RESERVED_RECORD_ATTRS and not key.startswith("_"):
                payload[key] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str, ensure_ascii=False)


def _build_formatter(log_format: str) -> logging.Formatter:
    """Return the formatter for ``log_format`` (``"text"`` or ``"json"``)."""
    if log_format == "json":
        return JsonFormatter()
    return logging.Formatter(fmt=TEXT_FORMAT, datefmt=DATE_FORMAT)


def setup_logging(config: LoggingConfig | None = None) -> logging.Logger:
    """Configure the root logger with console and rotating-file handlers.

    The function is idempotent: handlers it installed previously are removed
    before new ones are attached, so it is safe to call more than once.

    Args:
        config: Logging settings; defaults to ``get_config().logging``.

    Returns:
        The configured root logger.
    """
    cfg = config or get_config().logging
    root = logging.getLogger()
    root.setLevel(cfg.level)

    for handler in [h for h in root.handlers if getattr(h, _HANDLER_TAG, False)]:
        root.removeHandler(handler)
        handler.close()

    formatter = _build_formatter(cfg.format)
    handlers: list[logging.Handler] = []

    if cfg.console:
        handlers.append(logging.StreamHandler(stream=sys.stderr))

    file_error: OSError | None = None
    try:
        cfg.log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(
            RotatingFileHandler(
                cfg.log_file,
                maxBytes=cfg.max_bytes,
                backupCount=cfg.backup_count,
                encoding="utf-8",
            )
        )
    except OSError as exc:  # e.g. read-only filesystem inside a container
        file_error = exc

    for handler in handlers:
        handler.setFormatter(formatter)
        setattr(handler, _HANDLER_TAG, True)
        root.addHandler(handler)

    if file_error is not None:
        root.warning("File logging disabled; could not open %s: %s", cfg.log_file, file_error)
    return root


def get_logger(name: str) -> logging.Logger:
    """Return a module-level logger; pass ``__name__`` by convention."""
    return logging.getLogger(name)
