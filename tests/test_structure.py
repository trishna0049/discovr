"""The repository layout required by later phases must exist."""

from __future__ import annotations

from pathlib import Path

import pytest

REQUIRED_DIRECTORIES = [
    "configs",
    "dashboard",
    "data",
    "data/processed",
    "data/synthetic",
    "logs",
    "models",
    "notebooks",
    "reports",
    "scripts",
    "src",
    "tests",
]

PACKAGES = [
    "src",
    "src/data",
    "src/query",
    "src/retrieval",
    "src/personalization",
    "src/ranking",
    "src/evaluation",
    "src/experiments",
    "src/api",
    "src/utils",
    "tests",
]

REQUIRED_FILES = [
    ".gitignore",
    ".env.example",
    "requirements.txt",
    "pyproject.toml",
    "README.md",
    "LICENSE",
    "configs/config.yaml",
    "src/utils/config.py",
    "src/utils/logger.py",
    "src/utils/seed.py",
]


@pytest.mark.parametrize("relpath", REQUIRED_DIRECTORIES)
def test_required_directory_exists(project_root: Path, relpath: str) -> None:
    assert (project_root / relpath).is_dir(), relpath


@pytest.mark.parametrize("relpath", PACKAGES)
def test_package_has_init(project_root: Path, relpath: str) -> None:
    assert (project_root / relpath / "__init__.py").is_file(), relpath


@pytest.mark.parametrize("relpath", REQUIRED_FILES)
def test_required_file_exists(project_root: Path, relpath: str) -> None:
    assert (project_root / relpath).is_file(), relpath


def test_gitignore_protects_data_and_artifacts(project_root: Path) -> None:
    rules = (project_root / ".gitignore").read_text(encoding="utf-8").splitlines()
    for pattern in ("data/raw/", "mlruns/", ".venv/", ".env", "__pycache__/", ".pytest_cache/"):
        assert pattern in rules, pattern
    for pattern in ("data/processed/*", "data/synthetic/*", "models/*", "logs/*"):
        assert pattern in rules, pattern
