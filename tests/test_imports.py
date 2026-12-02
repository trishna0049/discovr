"""Every package and infrastructure module must import cleanly."""

from __future__ import annotations

import importlib

import pytest

from src.utils.config import AppConfig

MODULES = [
    "src",
    "src.data",
    "src.data.inventory",
    "src.query",
    "src.retrieval",
    "src.personalization",
    "src.ranking",
    "src.evaluation",
    "src.experiments",
    "src.api",
    "src.utils",
    "src.utils.config",
    "src.utils.logger",
    "src.utils.seed",
]


@pytest.mark.parametrize("module_name", MODULES)
def test_module_imports(module_name: str) -> None:
    assert importlib.import_module(module_name) is not None


def test_package_version_matches_config(config: AppConfig) -> None:
    import src

    assert src.__version__ == config.project.version
