"""Random seed configuration must make runs reproducible."""

from __future__ import annotations

import os
import random

import pytest

from src.utils.config import AppConfig
from src.utils.seed import set_seed


def test_python_random_is_reproducible(config: AppConfig) -> None:
    set_seed(config.project.random_seed)
    first = [random.random() for _ in range(5)]
    set_seed(config.project.random_seed)
    second = [random.random() for _ in range(5)]
    assert first == second


def test_different_seeds_give_different_sequences() -> None:
    set_seed(1)
    first = random.random()
    set_seed(2)
    assert random.random() != first


def test_set_seed_reports_libraries_and_exports_hashseed() -> None:
    seeded = set_seed(42)
    assert "random" in seeded
    assert os.environ["PYTHONHASHSEED"] == "42"


def test_numpy_is_reproducible_when_installed() -> None:
    np = pytest.importorskip("numpy", reason="NumPy is installed from Phase 1 onwards")
    set_seed(42)
    first = np.random.rand(3)
    set_seed(42)
    assert (np.random.rand(3) == first).all()


@pytest.mark.parametrize("bad_seed", [-1, 2**32, 1.5, "42", True])
def test_invalid_seed_raises(bad_seed: object) -> None:
    with pytest.raises(ValueError):
        set_seed(bad_seed)  # type: ignore[arg-type]
