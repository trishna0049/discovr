"""Train the Phase 5 XGBRanker models on the ESCI *training* split.

Usage (project root; run scripts/generate_interactions.py first)::

    python scripts/train_ranker.py

Two models re-rank the Phase 4 hybrid candidates of the sampled training queries:

* ``base`` — base features (real data only), target = ESCI gains;
* ``personalized`` — base + simulated-interaction features, target = the SIMULATED
  preference target (ESCI gain x multiplier for the session user's latent brands).

Early stopping uses a held-out share of training queries. Validation and test labels
are never read. Models (with parameters, training summary, feature importance and the
metadata-category setting of Phase 1 decision A3) are saved to
``models/ranking/{base,personalized}/`` (git-ignored).
"""

from __future__ import annotations

import argparse
import gc
import sys
import time

import numpy as np
import pandas as pd

from src.data.reporting import utc_timestamp
from src.personalization.profiles import InteractionProfiles
from src.personalization.simulation import (
    SYNTHETIC_NOTICE,
    history_segment,
    latent_brand_map,
    load_interactions,
    load_latent_preferences,
    read_manifest,
)
from src.ranking.candidates import (
    load_labels,
    load_or_build_candidates,
    metadata_categories_enabled,
    split_queries,
)
from src.ranking.datasets import esci_gains, sessions_for, simulated_gains
from src.ranking.features import FEATURE_VERSION, RankingFeatureBuilder
from src.ranking.model import METADATA_CATEGORIES_KEY, train_ranker
from src.retrieval.hybrid import HybridSearchEngine
from src.utils.config import USER_SEGMENTS, get_config
from src.utils.logger import get_logger, setup_logging
from src.utils.seed import set_seed

SPLIT = "train"


def main(argv: list[str] | None = None) -> int:
    """Train and save the base and personalised rankers."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args(argv)
    config = get_config()
    setup_logging(config.logging)
    log = get_logger("train_ranker")
    seed = config.project.random_seed
    set_seed(seed)
    start = time.perf_counter()
    pdir = config.personalization.interactions_dir
    _, interactions = load_interactions(pdir)
    latent = load_latent_preferences(pdir)
    latent_brands = latent_brand_map(latent)
    profiles = InteractionProfiles(interactions)
    engine = HybridSearchEngine(config)
    gains = config.preprocessing.relevance_gains
    parts: dict[str, list] = {"base": [], "pers": [], "y_esci": [], "y_sim": [], "qid": []}
    data_info: dict[str, dict] = {}
    for locale in config.retrieval.locales:
        n = config.ranking.train_queries_per_locale[locale]
        queries = split_queries(config, SPLIT, locale, limit=n, seed=seed)
        cset = load_or_build_candidates(engine, SPLIT, locale, queries, progress=log.info)
        labels = load_labels(config, SPLIT, locale, cset.queries["query_id"])
        sessions = sessions_for(config, cset, latent)
        base_x = RankingFeatureBuilder("base").build(
            locale, cset.candidates, cset.queries, cset.products, sessions
        )
        pers_x = RankingFeatureBuilder("personalized", profiles).build(
            locale, cset.candidates, cset.queries, cset.products, sessions
        )
        y = esci_gains(cset, labels, gains)
        y_sim = simulated_gains(
            cset, y, sessions, latent_brands, config.personalization.preference_gain_multiplier
        )
        parts["base"].append(base_x)
        parts["pers"].append(pers_x)
        parts["y_esci"].append(y)
        parts["y_sim"].append(y_sim)
        parts["qid"].append(cset.candidates["query_id"].to_numpy())
        segs = [
            history_segment(profiles.n_interactions(u), config.personalization)
            for u in sessions.values()
        ]
        data_info[locale] = {
            "queries": len(cset.queries),
            "queries_with_labels": int(
                sum(1 for q in cset.queries["query_id"] if labels.get(int(q)))
            ),
            "candidate_rows": len(cset.candidates),
            "rows_with_positive_esci_gain": int((y > 0).sum()),
            "rows_with_preference_boost": int((y_sim > y).sum()),
            "sessions_by_segment": {s: segs.count(s) for s in USER_SEGMENTS},
            "judged_candidates_share": round(
                float(
                    np.mean(
                        [
                            p in labels.get(int(q), {})
                            for q, p in zip(
                                cset.candidates["query_id"],
                                cset.candidates["product_id"],
                                strict=True,
                            )
                        ]
                    )
                ),
                4,
            ),
        }
        log.info("%s: %s", locale, data_info[locale])
        engine.bm25._indexes.clear()
        engine.semantic._indexes.clear()
        gc.collect()

    qids = np.concatenate(parts["qid"])
    if len(np.unique(qids)) != sum(len(np.unique(p)) for p in parts["qid"]):
        raise RuntimeError("query ids overlap between locales; groups would merge")
    base_x = pd.concat(parts["base"], ignore_index=True)
    pers_x = pd.concat(parts["pers"], ignore_index=True)
    y_esci = np.concatenate(parts["y_esci"])
    y_sim = np.concatenate(parts["y_sim"])
    common = {
        "trained_at": utc_timestamp(),
        "split": SPLIT,
        "feature_version": FEATURE_VERSION,
        "relevance_gains": gains,
        "training_data": data_info,
        "train_queries_per_locale": config.ranking.train_queries_per_locale,
        "sample_seed": seed,
        "hybrid": vars(config.hybrid),
        # Phase 1 decision A3: were Amazon-metadata category features available?
        METADATA_CATEGORIES_KEY: metadata_categories_enabled(config),
    }
    models = {}
    for name, x, y, target in (
        ("base", base_x, y_esci, "esci_gain"),
        ("personalized", pers_x, y_sim, "simulated_preference_gain"),
    ):
        log.info("Training %s ranker on %s rows (%s features)...", name, f"{len(x):,}", x.shape[1])
        model = train_ranker(
            x,
            y,
            qids,
            feature_set=name,
            params=config.ranking.xgboost,
            seed=seed,
            early_stopping_fraction=config.ranking.early_stopping_fraction,
        )
        model.metadata.update(common, target=target)
        if name == "personalized":
            model.metadata["synthetic_notice"] = SYNTHETIC_NOTICE
            model.metadata["interactions_manifest"] = {
                k: v
                for k, v in read_manifest(pdir).items()
                if k in ("generator_version", "seed", "summary")
            }
        out = model.save(config.ranking.dir / name)
        log.info("%s ranker saved to %s: %s", name, out, model.metadata["training"])
        models[name] = model

    log.info("Done in %.0f s", time.perf_counter() - start)
    return 0


if __name__ == "__main__":
    sys.exit(main())
