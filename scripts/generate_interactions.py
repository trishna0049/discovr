"""Generate the SIMULATED users and interactions for Phase 5 personalisation.

Usage (project root; BM25 and semantic indexes built)::

    python scripts/generate_interactions.py                    # all locales
    python scripts/generate_interactions.py --candidates-only  # only cache training pools
    python scripts/generate_interactions.py --rebuild-candidates

Steps: sample the configured number of *training* queries per locale (fixed seed,
stratified by query length), retrieve their Phase 4 hybrid top-100 candidates (cached in
resumable chunks under ``models/ranking/candidates``),
take the branded products of those candidates as the interaction pool, and simulate
users and interactions (see :mod:`src.personalization.simulation`). Outputs go to
``data/synthetic/interactions/`` (git-ignored) with a manifest of every assumption.
No validation or test data and no relevance labels are read here.
"""

from __future__ import annotations

import argparse
import gc
import sys
import time

from src.data.reporting import write_json
from src.personalization.simulation import (
    ProductPool,
    generate_interactions,
    save_simulation,
)
from src.ranking.candidates import (
    load_or_build_candidates,
    metadata_categories_enabled,
    split_queries,
)
from src.retrieval.hybrid import HybridSearchEngine
from src.utils.config import get_config
from src.utils.logger import get_logger, setup_logging
from src.utils.seed import set_seed


def main(argv: list[str] | None = None) -> int:
    """Cache training candidate pools and write the simulated interactions."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--candidates-only", action="store_true")
    parser.add_argument("--rebuild-candidates", action="store_true")
    args = parser.parse_args(argv)
    config = get_config()
    setup_logging(config.logging)
    log = get_logger("generate_interactions")
    seed = config.project.random_seed
    set_seed(seed)
    start = time.perf_counter()
    engine = HybridSearchEngine(config)
    pools = {}
    for locale in config.retrieval.locales:
        n = config.ranking.train_queries_per_locale[locale]
        queries = split_queries(config, "train", locale, limit=n, seed=seed)
        cset = load_or_build_candidates(
            engine, "train", locale, queries, rebuild=args.rebuild_candidates, progress=log.info
        )
        pools[locale] = ProductPool.from_products(locale, cset.products)
        log.info(
            "%s pool: %s branded products, %s brands",
            locale,
            f"{len(pools[locale].product_ids):,}",
            f"{len(pools[locale].brands):,}",
        )
        engine.bm25._indexes.clear()
        engine.semantic._indexes.clear()
        gc.collect()
    if args.candidates_only:
        return 0
    data = generate_interactions(config.personalization, pools, seed)
    # interaction categories come from the product pool (decision A3 setting)
    data.manifest["metadata_categories"] = metadata_categories_enabled(config)
    manifest = save_simulation(data, config.personalization.interactions_dir)
    write_json(manifest, config.paths.reports_dir / "ranking" / "synthetic_interactions.json")
    summary = manifest["summary"]
    log.info(
        "SIMULATED %s users / %s interactions written to %s in %.0f s",
        f"{summary['users']:,}",
        f"{summary['interactions']:,}",
        config.personalization.interactions_dir,
        time.perf_counter() - start,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
