"""Run the Phase 1 preprocessing pipeline.

Usage (project root, virtual environment active)::

    python scripts/preprocess_data.py                    # all steps
    python scripts/preprocess_data.py --steps metadata   # one or more steps

Steps: ``esci_examples`` -> ``esci_products`` -> ``metadata`` -> ``overlap`` ->
``validate`` (later steps read the outputs of earlier ones). Raw data is only read. A summary with
row accounting, runtimes and peak memory is written to
``reports/data/preprocessing_summary.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable
from typing import Any

from src.data.inventory import format_bytes
from src.data.pipeline import run_esci_examples, run_esci_products, run_metadata, run_overlap
from src.data.reporting import utc_timestamp, write_json
from src.data.validation import validate_processed_outputs
from src.utils.config import AppConfig, get_config
from src.utils.logger import get_logger, setup_logging
from src.utils.memory import peak_memory_mb
from src.utils.seed import set_seed

STEPS: dict[str, Callable[[AppConfig], dict[str, Any]]] = {
    "esci_examples": run_esci_examples,
    "esci_products": run_esci_products,
    "metadata": run_metadata,
    "overlap": run_overlap,
    "validate": validate_processed_outputs,
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--steps",
        nargs="+",
        choices=list(STEPS),
        default=list(STEPS),
        help="steps to run, in pipeline order (default: all)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the selected steps and update the preprocessing summary."""
    args = parse_args(argv)
    config = get_config()
    setup_logging(config.logging)
    log = get_logger("preprocess_data")
    set_seed(config.project.random_seed)

    summary_path = config.data.reports_dir / "preprocessing_summary.json"
    summary: dict[str, Any] = (
        json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    )
    summary.setdefault("steps", {})
    start = time.perf_counter()

    for name in [s for s in STEPS if s in args.steps]:
        log.info("Running step '%s' ...", name)
        t0 = time.perf_counter()
        result = STEPS[name](config)
        elapsed = round(time.perf_counter() - t0, 1)
        peak = peak_memory_mb()
        summary["steps"][name] = {
            "completed_at": utc_timestamp(),
            "runtime_seconds": elapsed,
            "process_peak_memory_mb_after_step": round(peak) if peak else None,
            "result": result,
        }
        log.info("Step '%s' finished in %.1f s (process peak %.0f MiB)", name, elapsed, peak or -1)

    root = config.paths.project_root
    summary["outputs"] = {
        name: {
            "path": path.relative_to(root).as_posix(),
            "size_bytes": path.stat().st_size if path.is_file() else None,
            "size": format_bytes(path.stat().st_size) if path.is_file() else "missing",
        }
        for name, path in config.data.outputs.all().items()
    }
    summary["last_run"] = {
        "steps": args.steps,
        "runtime_seconds": round(time.perf_counter() - start, 1),
        "peak_memory_mb": round(peak_memory_mb() or 0),
    }
    write_json(summary, summary_path)
    log.info("Summary written to %s", summary_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
