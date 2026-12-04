"""Build, inspect and load the semantic (E5 + FAISS) locale indexes.

Usage (project root, virtual environment with the ``semantic`` extra)::

    python scripts/build_semantic_index.py build                   # all locales (skip valid)
    python scripts/build_semantic_index.py build --locale es       # one locale
    python scripts/build_semantic_index.py build --rebuild         # force a rebuild
    python scripts/build_semantic_index.py build --fresh           # discard resumable chunks
    python scripts/build_semantic_index.py stop --locale jp        # controlled stop of a build
    python scripts/build_semantic_index.py inspect [--locale us] [--verify]
    python scripts/build_semantic_index.py load --locale es [--query "zapatillas nike"]

Indexes are written to ``models/semantic/<locale>/`` (git-ignored) from the processed
catalogue only — no relevance labels or queries. ``stop`` asks a running build to
finish the chunks in progress and exit without publishing; running the same build
command again resumes from the finished chunks.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from src.retrieval.semantic_index import (
    SemanticBuildStoppedError,
    SemanticIndex,
    SemanticIndexError,
    build_semantic_index,
    inspect_semantic_index,
    request_stop,
)
from src.utils.config import get_config
from src.utils.logger import get_logger, setup_logging


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build", help="build missing/incompatible indexes")
    build.add_argument("--locale", action="append", help="locale(s) to build (default: all)")
    build.add_argument("--rebuild", action="store_true", help="rebuild even if already valid")
    build.add_argument("--fresh", action="store_true", help="ignore chunks of interrupted builds")
    build.add_argument("--workers", type=int, default=None, help="encoding processes")
    inspect = sub.add_parser("inspect", help="print index metadata and validation status")
    inspect.add_argument("--locale", action="append")
    inspect.add_argument("--verify", action="store_true", help="also verify SHA-256 checksums")
    stop = sub.add_parser("stop", help="ask a running build to stop after its current chunks")
    stop.add_argument("--locale", action="append", required=True)
    load = sub.add_parser("load", help="load an index and optionally run a query")
    load.add_argument("--locale", required=True)
    load.add_argument("--query", default=None)
    load.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args(argv)

    config = get_config()
    setup_logging(config.logging)
    log = get_logger("build_semantic_index")
    locales = args.locale if isinstance(args.locale, list) else list(config.retrieval.locales)

    if args.command == "build":
        for locale in locales:
            status = inspect_semantic_index(config, locale)["status"]
            if status.startswith("ok") and not args.rebuild:
                log.info("Semantic index %s is valid; skipping (use --rebuild)", locale)
                continue
            log.info("Building semantic index %s (previous status: %s)", locale, status)
            try:
                report = build_semantic_index(
                    config, locale, workers=args.workers, fresh=args.fresh
                )
            except SemanticBuildStoppedError as exc:
                log.warning("%s", exc)
                return 3
            log.info(
                "%s: %s vectors, dim %d, %s, %.1f s this session (encoding %.1f s summed over "
                "chunks), %.1f MB on disk",
                locale,
                f"{report.documents:,}",
                report.dimension,
                report.index_type,
                report.seconds,
                report.encode_seconds,
                report.index_bytes / 1e6,
            )
        return 0

    if args.command == "stop":
        for locale in locales:
            log.info("Stop requested for %s build: %s", locale, request_stop(config, locale))
        return 0

    if args.command == "inspect":
        reports = [
            inspect_semantic_index(config, loc, verify_checksums=args.verify) for loc in locales
        ]
        print(json.dumps(reports, indent=2, ensure_ascii=False, default=str))
        return 0 if all(r["status"].startswith("ok") for r in reports) else 1

    # load
    try:
        start = time.perf_counter()
        index = SemanticIndex.load(config, args.locale)
        log.info(
            "Loaded semantic index %s (%s vectors, %s) in %.2f s",
            args.locale,
            f"{index.n_docs:,}",
            index.index_type,
            time.perf_counter() - start,
        )
    except SemanticIndexError as exc:
        log.error("%s", exc)
        return 1
    if args.query:
        from src.retrieval.semantic import SemanticSearchEngine

        engine = SemanticSearchEngine(config, preloaded={args.locale: index})
        result = engine.search_text(args.query, args.locale, top_k=args.top_k)
        print(json.dumps(result.model_dump(mode="json"), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
