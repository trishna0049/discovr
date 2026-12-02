"""Build, inspect and load the BM25 locale indexes.

Usage (project root, virtual environment active)::

    python scripts/build_bm25_index.py build                    # all locales (skip valid ones)
    python scripts/build_bm25_index.py build --locale es        # one locale
    python scripts/build_bm25_index.py build --rebuild          # force a rebuild
    python scripts/build_bm25_index.py inspect [--locale us] [--verify]   # metadata + checks
    python scripts/build_bm25_index.py load --locale us [--query "usb c cable"]

Indexes are written to ``models/bm25/<locale>/`` (git-ignored) from the processed
catalogue only; no relevance labels or queries are read (except product ids of
official-train judgements when ``retrieval.corpus.product_scope: train_referenced``).
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from src.retrieval.index import BM25Index, BM25IndexError, build_index, inspect_index
from src.utils.config import get_config
from src.utils.logger import get_logger, setup_logging


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build", help="build missing/incompatible indexes")
    build.add_argument("--locale", action="append", help="locale(s) to build (default: all)")
    build.add_argument("--rebuild", action="store_true", help="rebuild even if already valid")
    inspect = sub.add_parser("inspect", help="print index metadata and validation status")
    inspect.add_argument("--locale", action="append")
    inspect.add_argument("--verify", action="store_true", help="also verify SHA-256 checksums")
    load = sub.add_parser("load", help="load an index and run a test query")
    load.add_argument("--locale", required=True)
    load.add_argument("--query", default=None)
    args = parser.parse_args(argv)

    config = get_config()
    setup_logging(config.logging)
    log = get_logger("build_bm25_index")
    requested = args.locale if isinstance(args.locale, list) else None
    locales = requested or list(config.retrieval.locales)

    if args.command == "build":
        for locale in locales:
            status = inspect_index(config, locale)["status"]
            if status.startswith("ok") and not args.rebuild:
                log.info("Index %s is valid; skipping (use --rebuild to force)", locale)
                continue
            log.info("Building %s index (previous status: %s)", locale, status)
            report = build_index(config, locale)
            log.info(
                "%s: %s documents, %s terms, %s postings, %.1f s, peak %s MiB, %.1f MB on disk",
                locale,
                f"{report.documents:,}",
                f"{report.vocabulary_size:,}",
                f"{report.postings:,}",
                report.seconds,
                report.peak_memory_mb,
                report.index_bytes / 1e6,
            )
        return 0

    if args.command == "inspect":
        reports = [inspect_index(config, loc, verify_checksums=args.verify) for loc in locales]
        print(json.dumps(reports, indent=2, ensure_ascii=False, default=str))
        return 0 if all(r["status"].startswith("ok") for r in reports) else 1

    # load
    try:
        start = time.perf_counter()
        index = BM25Index.load(config, args.locale)
        log.info(
            "Loaded %s index (%s docs) in %.2f s",
            args.locale,
            f"{index.n_docs:,}",
            time.perf_counter() - start,
        )
    except BM25IndexError as exc:
        log.error("%s", exc)
        return 1
    if args.query:
        from src.retrieval.search import BM25SearchEngine

        response = BM25SearchEngine(config).search(args.query, args.locale, top_k=5)
        for hit in response.results:
            print(f"{hit.rank:>2}  {hit.score:.3f}  {hit.product_id}  {hit.title}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
