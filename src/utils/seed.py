"""Reproducibility helpers.

:func:`set_seed` seeds Python's ``random`` module and, when they are installed,
NumPy and PyTorch. Optional libraries are imported lazily so this module works
before the full ML stack is installed.
"""

from __future__ import annotations

import importlib.util
import os
import random

from src.utils.logger import get_logger

logger = get_logger(__name__)

_MAX_SEED = 2**32  # NumPy's legacy seeding API requires seeds in [0, 2**32).


def set_seed(seed: int, *, deterministic_torch: bool = False) -> list[str]:
    """Seed every available random number generator.

    Args:
        seed: Non-negative integer below ``2**32``.
        deterministic_torch: If ``True`` and PyTorch is installed, also enable
            deterministic algorithms (slower, but bit-for-bit reproducible).

    Returns:
        Names of the libraries that were seeded.

    Raises:
        ValueError: If ``seed`` is not an integer in ``[0, 2**32)``.

    Note:
        ``PYTHONHASHSEED`` is exported for child processes only; hash
        randomisation of the *current* interpreter is fixed at start-up.
    """
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < _MAX_SEED:
        raise ValueError(f"seed must be an integer in [0, 2**32), got {seed!r}")

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    seeded = ["random"]

    if importlib.util.find_spec("numpy") is not None:
        import numpy as np

        np.random.seed(seed)
        seeded.append("numpy")

    if importlib.util.find_spec("torch") is not None:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic_torch:
            torch.use_deterministic_algorithms(True)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        seeded.append("torch")

    logger.info("Random seed set to %d for: %s", seed, ", ".join(seeded))
    return seeded
