"""Profile the raw ESCI and Amazon Reviews 2023 metadata files (read-only).

Usage (project root, virtual environment active)::

    python scripts/profile_raw_data.py

Outputs (under ``reports/data/``): ``raw_profile.json`` and ``data_profile.md``.
Raw files are only read; large files are streamed in batches.
"""

from __future__ import annotations

import sys
import time

from src.data.profiling import (
    profile_amazon_metadata,
    profile_esci_examples,
    profile_esci_products,
)
from src.data.reporting import render_profile_markdown, utc_timestamp, write_json, write_text
from src.utils.config import get_config
from src.utils.logger import get_logger, setup_logging
from src.utils.memory import peak_memory_mb


def main() -> int:
    """Run all raw-data profiles and write the reports."""
    config = get_config()
    setup_logging(config.logging)
    log = get_logger("profile_raw_data")
    pre = config.preprocessing
    start = time.perf_counter()
    timings: dict[str, float] = {}

    def timed(name: str, func, *args):
        t0 = time.perf_counter()
        log.info("Profiling %s ...", name)
        result = func(*args)
        timings[name] = round(time.perf_counter() - t0, 1)
        log.info(
            "Profiled %s in %.1f s (peak memory so far %.0f MiB)",
            name,
            timings[name],
            peak_memory_mb() or -1,
        )
        return result

    profile = {
        "esci_examples": timed(
            "esci_examples",
            profile_esci_examples,
            config.data.esci.examples,
            config.data.esci.sources,
        ),
        "esci_products": timed(
            "esci_products",
            profile_esci_products,
            config.data.esci.products,
            config.data.esci.examples,
            pre.batch_size,
            pre.brand_placeholders,
        ),
        "amazon_metadata": timed(
            "amazon_metadata",
            profile_amazon_metadata,
            list(config.data.amazon_reviews.metadata_shards),
            20_000,
            pre.brand_placeholders,
        ),
    }
    reviews_dir = config.data.amazon_reviews.reviews_dir
    profile["amazon_reviews_files"] = {
        "directory": reviews_dir.relative_to(config.paths.project_root).as_posix(),
        "files_present": (
            sorted(p.name for p in reviews_dir.glob("*")) if reviews_dir.is_dir() else []
        ),
    }
    peak = peak_memory_mb()
    profile["run"] = {
        "generated_at": utc_timestamp(),
        "runtime_seconds": round(time.perf_counter() - start, 1),
        "step_seconds": timings,
        "peak_memory_mb": round(peak, 0) if peak else None,
    }

    out_dir = config.data.reports_dir
    write_json(profile, out_dir / "raw_profile.json")
    write_text(render_profile_markdown(profile), out_dir / "data_profile.md")
    log.info(
        "Reports written to %s (total %.1f s, peak %.0f MiB)",
        out_dir,
        profile["run"]["runtime_seconds"],
        peak or -1,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
