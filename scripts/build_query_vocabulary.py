"""Build (or rebuild) the cached query-understanding vocabulary.

Usage (project root, virtual environment active)::

    python scripts/build_query_vocabulary.py            # build only if missing/stale
    python scripts/build_query_vocabulary.py --rebuild  # always rebuild

Reads the processed Phase 1 outputs (never data/raw) and official-train queries
only; writes ``models/query/query_vocabulary.json.gz`` (git-ignored).
"""

from __future__ import annotations

import argparse
import sys
import time

from src.utils.config import get_config
from src.utils.logger import get_logger, setup_logging
from src.utils.memory import peak_memory_mb


def main(argv: list[str] | None = None) -> int:
    """Build the vocabulary and log a short summary."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rebuild", action="store_true", help="ignore any cached vocabulary")
    args = parser.parse_args(argv)

    config = get_config()
    setup_logging(config.logging)
    log = get_logger("build_query_vocabulary")
    from src.query.vocabulary import load_or_build_vocabulary

    start = time.perf_counter()
    vocab = load_or_build_vocabulary(config, rebuild=args.rebuild)
    for locale, stats in vocab.stats.get("brands", {}).items():
        log.info("brands[%s]: %s", locale, stats)
    log.info(
        "Vocabulary %s ready in %.1f s (peak memory %.0f MiB): %s",
        vocab.fingerprint,
        time.perf_counter() - start,
        peak_memory_mb() or -1,
        config.query.vocabulary_cache,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
