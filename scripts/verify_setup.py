"""Verify the DISCovr Phase 0 environment.

Loads the configuration, initialises logging and seeding, creates any missing
writable directories, and reports the raw dataset inventory using file
metadata only (no dataset is opened).

Usage (from the project root, with the virtual environment active)::

    python scripts/verify_setup.py

Exit code is 0 when every expected dataset file is present, 1 otherwise.
"""

from __future__ import annotations

import platform
import sys

from src import __version__
from src.data.inventory import format_bytes, inspect_dataset_files
from src.utils.config import ConfigError, get_config
from src.utils.logger import get_logger, setup_logging
from src.utils.seed import set_seed


def main() -> int:
    """Run the environment checks and return a process exit code."""
    try:
        config = get_config()
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    setup_logging(config.logging)
    log = get_logger("verify_setup")

    log.info("%s v%s (package %s)", config.project.name, config.project.version, __version__)
    log.info("Python %s on %s", platform.python_version(), platform.platform())
    log.info("Project root: %s", config.paths.project_root)
    log.info("Config file:  %s", config.config_path)
    log.info("MLflow URI:   %s", config.mlflow.tracking_uri)
    log.info("Embedding:    %s", config.embedding.model_name)

    set_seed(config.project.random_seed)

    for created in config.ensure_writable_directories():
        log.info("Created directory: %s", created)

    statuses = inspect_dataset_files(config)
    missing = [s for s in statuses if not s.exists]
    total = sum(s.size_bytes or 0 for s in statuses)
    for status in statuses:
        rel = status.path.relative_to(config.paths.project_root)
        log.info("[%-24s] %-10s %s", status.dataset, status.size_human, rel.as_posix())

    reviews_dir = config.data.amazon_reviews.reviews_dir
    review_files = sorted(p.name for p in reviews_dir.glob("*")) if reviews_dir.is_dir() else []
    log.info("Review files present: %d (optional until a later phase)", len(review_files))

    log.info(
        "Datasets: %d/%d expected files present, %s total",
        len(statuses) - len(missing),
        len(statuses),
        format_bytes(total),
    )
    if missing:
        for status in missing:
            log.error("Missing dataset file: %s", status.path)
        return 1
    log.info("Phase 0 environment verification passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
