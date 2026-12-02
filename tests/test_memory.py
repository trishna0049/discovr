"""Peak-memory measurement utility."""

from __future__ import annotations

from src.utils.memory import peak_memory_mb


def test_peak_memory_is_positive_and_monotonic() -> None:
    first = peak_memory_mb()
    assert first is not None and first > 0
    _ = bytearray(32 * 2**20)  # allocate 32 MiB
    second = peak_memory_mb()
    assert second is not None and second >= first
