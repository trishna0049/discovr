"""Shared pytest fixtures."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from src.utils.config import ENV_OVERRIDES, AppConfig, get_config, load_config


@pytest.fixture(autouse=True)
def _isolate_environment(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Strip DISCovr env overrides so tests see the YAML defaults, and reset caches.

    A developer's local ``.env`` is also ignored so results do not depend on it.
    """
    monkeypatch.setattr("src.utils.config.load_dotenv", lambda *args, **kwargs: False)
    for name in (
        *ENV_OVERRIDES,
        "DISCOVR_CONFIG_PATH",
        "DISCOVR_PROJECT_ROOT",
        "MLFLOW_TRACKING_URI",
    ):
        monkeypatch.delenv(name, raising=False)
    get_config.cache_clear()
    yield
    get_config.cache_clear()


@pytest.fixture
def config() -> AppConfig:
    """A freshly loaded configuration from ``configs/config.yaml``."""
    return load_config()


@pytest.fixture
def project_root(config: AppConfig) -> Path:
    """Absolute path to the project root."""
    return config.paths.project_root
