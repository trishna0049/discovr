"""Evaluation of the query-understanding engine.

Three kinds of evidence are kept strictly apart:

1. **Controlled cases** (:mod:`src.query.evaluation_cases`): hand-labelled
   inputs with expected outputs -> exact-match accuracy is defensible.
2. **Silver-standard agreement** on *validation* queries (never test):
   * brands — agreement with the brands of the query's Exact-labelled products;
   * categories (US) — agreement with the Amazon-metadata categories of Exact
     products that have a title-consistent metadata match.
   These measure agreement with weak labels, not precision against human
   judgement, and are reported as such.
3. **Coverage** (share of queries with an extraction) plus samples for manual
   review, for everything without ground truth.

A controlled perturbation experiment measures typo correction: real, correctly
spelled validation-query words receive one random edit (seeded) and the
corrector is asked to restore them.
"""

from __future__ import annotations

import random
import time
from collections import Counter, defaultdict
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.query.evaluation_cases import (
    ATTRIBUTE_CASES,
    BRAND_CASES,
    CATEGORY_CASES,
    NORMALISATION_CASES,
    PRICE_CASES,
    TYPO_CASES,
)
from src.query.normalize import normalise_query
from src.query.processor import QueryProcessor
from src.query.schema import StructuredQuery
from src.query.tokenize import token_texts
from src.query.vocabulary import brand_aliases
from src.utils.config import AppConfig

ATTRIBUTE_NAMES = (
    "colour",
    "ram",
    "storage",
    "capacity",
    "size",
    "battery_capacity",
    "model_identifier",
)


def _rate(part: int, whole: int) -> float | None:
    return round(part / whole, 4) if whole else None


# --------------------------------------------------------------------------- #
# 1. Controlled cases
# --------------------------------------------------------------------------- #
def evaluate_controlled(processor: QueryProcessor) -> dict[str, Any]:
    """Run every controlled case and report exact-match results."""
    out: dict[str, Any] = {}

    rows = []
    for case in NORMALISATION_CASES:
        observed = normalise_query(case.query)
        rows.append(
            {
                "query": case.query,
                "expected": case.expected,
                "observed": observed,
                "passed": observed == case.expected,
            }
        )
    out["normalisation"] = rows

    rows = []
    for case in PRICE_CASES:
        r = processor.process(case.query, case.locale)
        observed = (
            None
            if r.price_operator is None
            else (r.min_price, r.max_price, r.currency, r.price_operator)
        )
        expected = None
        if case.expected is not None:
            lo, hi, cur, op = case.expected
            expected = (
                None if lo is None else float(lo),
                None if hi is None else float(hi),
                cur,
                op,
            )
        rows.append(
            {
                "query": case.query,
                "locale": case.locale,
                "expected": expected,
                "observed": observed,
                "passed": observed == expected,
                "note": case.note,
            }
        )
    out["price"] = rows

    rows = []
    for case in ATTRIBUTE_CASES:
        r = processor.process(case.query, case.locale)
        observed = frozenset((a.name, a.value) for a in r.attributes)
        rows.append(
            {
                "query": case.query,
                "locale": case.locale,
                "expected": sorted(case.expected),
                "observed": sorted(observed),
                "passed": observed == case.expected,
                "known_limitation": case.known_limitation,
            }
        )
    out["attributes"] = rows

    rows = []
    for case in TYPO_CASES:
        r = processor.process(case.query, case.locale)
        observed = {c.original: c.corrected for c in r.corrected_terms}
        rows.append(
            {
                "query": case.query,
                "locale": case.locale,
                "expected": case.expected,
                "observed": observed,
                "passed": observed == case.expected,
                "note": case.note,
            }
        )
    out["typo"] = rows

    rows = []
    for case in BRAND_CASES:
        r = processor.process(case.query, case.locale)
        primary = next((b for b in r.brands if b.role == "product"), None)
        compat = {b for b in r.brands if b.role == "compatibility"}
        primary_ok = (
            primary is None
            if case.primary is None
            else primary is not None and case.primary in brand_aliases(primary.brand_key)
        )
        compat_ok = all(
            any(c in brand_aliases(b.brand_key) for b in compat) for c in case.compatibility
        ) and (bool(compat) == bool(case.compatibility))
        rows.append(
            {
                "query": case.query,
                "locale": case.locale,
                "expected": case.primary,
                "expected_compatibility": sorted(case.compatibility),
                "observed": primary.brand if primary else None,
                "observed_compatibility": sorted(b.brand for b in compat),
                "passed": primary_ok and compat_ok,
            }
        )
    out["brand"] = rows

    rows = []
    for case in CATEGORY_CASES:
        r = processor.process(case.query, case.locale)
        rows.append(
            {
                "query": case.query,
                "locale": case.locale,
                "expected": case.expected,
                "observed": r.category,
                "passed": r.category == case.expected,
            }
        )
    out["category"] = rows

    out["summary"] = {
        name: {
            "cases": len(cases),
            "passed": sum(c["passed"] for c in cases),
            "accuracy": _rate(sum(c["passed"] for c in cases), len(cases)),
        }
        for name, cases in out.items()
    }
    return out


# --------------------------------------------------------------------------- #
# 2/3. Validation-split evaluation
# --------------------------------------------------------------------------- #
def load_validation_queries(config: AppConfig) -> pd.DataFrame:
    """One row per *validation* query (never test) with locale and small-version flag."""
    ex = pq.read_table(
        config.data.outputs.esci_examples,
        columns=["query_id", "query", "query_normalized", "product_locale", "small_version"],
        filters=[("dataset_split", "=", "validation")],
    ).to_pandas()
    grouped = ex.groupby("query_id", sort=True).agg(
        query=("query", "first"),
        query_normalized=("query_normalized", "first"),
        locale=("product_locale", "first"),
        small=("small_version", "max"),
    )
    return grouped.reset_index()


def process_all(
    processor: QueryProcessor, queries: pd.DataFrame
) -> tuple[list[StructuredQuery], float]:
    """Process every query; returns results and elapsed seconds."""
    start = time.perf_counter()
    results = [
        processor.process(q, loc)
        for q, loc in zip(queries["query"], queries["locale"], strict=True)
    ]
    return results, time.perf_counter() - start


def coverage(results: list[StructuredQuery], queries: pd.DataFrame) -> dict[str, Any]:
    """Extraction coverage per locale for the full validation set and the small subset."""

    def summarise(mask: np.ndarray) -> dict[str, Any]:
        idx = np.flatnonzero(mask)
        n = len(idx)
        counts: Counter[str] = Counter()
        steps: Counter[str] = Counter()
        for i in idx:
            r = results[i]
            counts["matches_phase1_query_normalized"] += (
                r.normalised_query == queries["query_normalized"].iat[i]
            )
            counts["language_confident"] += r.processing_metadata.language_confident
            counts["typo_corrected"] += bool(r.corrected_terms)
            counts["brand_product"] += r.brand is not None
            counts["brand_compatibility"] += any(b.role == "compatibility" for b in r.brands)
            counts["category"] += r.category is not None
            counts["price"] += r.price_operator is not None
            counts["retrieval_differs_from_normalised"] += r.retrieval_query != r.normalised_query
            counts["corrected_query_variant"] += r.corrected_query_variant is not None
            names = {a.name for a in r.attributes}
            for name in ATTRIBUTE_NAMES:
                counts[f"attribute:{name}"] += name in names
            counts["any_attribute"] += bool(names)
            steps.update(r.processing_metadata.normalisation_steps)
        return {
            "queries": n,
            "rates": {k: _rate(counts[k], n) for k in sorted(counts)},
            "counts": dict(sorted(counts.items())),
            "normalisation_steps": {k: _rate(v, n) for k, v in sorted(steps.items())},
        }

    out: dict[str, Any] = {}
    for subset, base in (
        ("full", np.ones(len(queries), bool)),
        ("small", queries["small"].to_numpy(bool)),
    ):
        out[subset] = {
            loc: summarise(base & (queries["locale"] == loc).to_numpy())
            for loc in sorted(queries["locale"].unique())
        }
        out[subset]["all"] = summarise(base)
    return out


def _exact_products(config: AppConfig, query_ids: list[int]) -> pd.DataFrame:
    ex = pq.read_table(
        config.data.outputs.esci_examples,
        columns=["query_id", "product_id", "product_locale", "esci_label"],
        filters=[("dataset_split", "=", "validation"), ("esci_label", "=", "E")],
    ).to_pandas()
    return ex[ex["query_id"].isin(query_ids)]


def brand_silver(
    config: AppConfig, results: list[StructuredQuery], queries: pd.DataFrame
) -> dict[str, Any]:
    """Agreement of extracted brands with the brands of Exact-labelled products."""
    exact = _exact_products(config, queries["query_id"].tolist())
    brands = pq.read_table(
        config.data.outputs.esci_products,
        columns=["product_id", "product_locale", "brand_normalized"],
    ).to_pandas()
    exact = exact.merge(brands, on=["product_id", "product_locale"], how="left")
    keys = (
        exact.dropna(subset=["brand_normalized"]).groupby("query_id")["brand_normalized"].agg(set)
    )

    def summarise(mask: np.ndarray) -> dict[str, Any]:
        c: Counter[str] = Counter()
        for i in np.flatnonzero(mask):
            r, qid = results[i], int(queries["query_id"].iat[i])
            exact_keys = keys.get(qid, set())
            exact_aliases = {a for k in exact_keys for a in brand_aliases(k)}
            primary = next((b for b in r.brands if b.role == "product"), None)
            if exact_keys:
                c["queries_with_exact_brand"] += 1
                if primary is not None:
                    c["extracted"] += 1
                    c["agree"] += bool(set(brand_aliases(primary.brand_key)) & exact_aliases)
            # Recall proxy: a single Exact brand whose name is written in the query.
            if len(exact_keys) == 1:
                (key,) = exact_keys
                tokens = token_texts(r.normalised_query)
                written = any(_contains(tokens, token_texts(a)) for a in brand_aliases(key))
                if written:
                    c["explicit_single_brand_queries"] += 1
                    c["explicit_found"] += any(
                        set(brand_aliases(b.brand_key)) & set(brand_aliases(key)) for b in r.brands
                    )
        return {
            "queries_with_exact_brand": c["queries_with_exact_brand"],
            "primary_brand_extracted": c["extracted"],
            "silver_agreement": _rate(c["agree"], c["extracted"]),
            "explicit_single_brand_queries": c["explicit_single_brand_queries"],
            "explicit_brand_recall": _rate(c["explicit_found"], c["explicit_single_brand_queries"]),
        }

    out: dict[str, Any] = {}
    for subset, base in (
        ("full", np.ones(len(queries), bool)),
        ("small", queries["small"].to_numpy(bool)),
    ):
        out[subset] = {
            loc: summarise(base & (queries["locale"] == loc).to_numpy())
            for loc in sorted(queries["locale"].unique())
        }
    return out


def _contains(tokens: tuple[str, ...], phrase: tuple[str, ...]) -> bool:
    n = len(phrase)
    return n > 0 and any(tokens[i : i + n] == phrase for i in range(len(tokens) - n + 1))


def _fold(word: str) -> str:
    """Crude English plural folding for head-word comparison."""
    for suffix, repl in (("ies", "y"), ("es", ""), ("s", "")):
        if word.endswith(suffix) and len(word) > len(suffix) + 2:
            return word[: -len(suffix)] + repl
    return word


def category_silver(
    config: AppConfig, results: list[StructuredQuery], queries: pd.DataFrame
) -> dict[str, Any]:
    """Agreement with metadata categories of title-consistent Exact products (US only).

    A validation query is *evaluable* if at least one of its Exact products has a
    title-consistent Amazon-metadata match with a non-empty category path.

    * strict agreement: the extracted category node name occurs in that path;
    * lenient agreement: the head word of the matched phrase (plural-folded) occurs
      in a node name of that path (``camera`` vs ``Surveillance Cameras``).
    """
    overlap = pq.read_table(
        config.data.outputs.id_overlap,
        columns=["product_id", "product_locale", "title_consistent"],
        filters=[("product_locale", "=", "us"), ("title_consistent", "=", True)],
    ).to_pandas()
    us_mask = (queries["locale"] == "us").to_numpy()
    exact = _exact_products(config, queries.loc[us_mask, "query_id"].tolist())
    exact = exact[
        (exact["product_locale"] == "us") & exact["product_id"].isin(overlap["product_id"])
    ]
    ids = sorted(set(exact["product_id"]))
    meta = (
        pq.read_table(
            config.data.outputs.amazon_metadata,
            columns=["parent_asin", "categories"],
            filters=[("parent_asin", "in", ids)],
        ).to_pandas()
        if ids
        else pd.DataFrame(columns=["parent_asin", "categories"])
    )
    nodes: dict[str, set[str]] = {}
    for row in meta.itertuples():
        cats = [c for c in (row.categories if row.categories is not None else []) if c]
        if cats:
            nodes[row.parent_asin] = {c.casefold() for c in cats}
    per_query: dict[int, set[str]] = defaultdict(set)
    for qid, pid in zip(exact["query_id"], exact["product_id"], strict=True):
        if pid in nodes:
            per_query[int(qid)] |= nodes[pid]

    c: Counter[str] = Counter()
    for i in np.flatnonzero(us_mask):
        qid = int(queries["query_id"].iat[i])
        if qid not in per_query:
            continue
        c["evaluable"] += 1
        r = results[i]
        if r.category is None or r.category_phrase is None:
            continue
        c["extracted"] += 1
        path_nodes = per_query[qid]
        c["strict"] += r.category.casefold() in path_nodes
        head = _fold(r.category_phrase.split()[-1])
        node_words = {_fold(w) for n in path_nodes for w in token_texts(n)}
        c["lenient"] += head in node_words
    return {
        "us_validation_queries": int(us_mask.sum()),
        "evaluable_queries": c["evaluable"],
        "category_extracted": c["extracted"],
        "coverage_on_evaluable": _rate(c["extracted"], c["evaluable"]),
        "strict_agreement": _rate(c["strict"], c["extracted"]),
        "lenient_agreement": _rate(c["lenient"], c["extracted"]),
    }


def typo_perturbation(
    processor: QueryProcessor, queries: pd.DataFrame, seed: int, n: int = 1000
) -> dict[str, Any]:
    """Inject one edit into frequent, correctly spelled words and try to restore them."""
    corrector = processor.typo_corrector("us")
    if corrector is None:
        return {"skipped": "no us typo vocabulary"}
    rng = random.Random(seed)
    order = list(range(len(queries)))
    rng.shuffle(order)
    letters = "abcdefghijklmnopqrstuvwxyz"
    outcomes: dict[str, Counter[str]] = defaultdict(Counter)
    samples: list[dict[str, str]] = []
    used = 0
    for i in order:
        if used >= n or queries["locale"].iat[i] != "us":
            continue
        words = [
            t
            for t in token_texts(queries["query_normalized"].iat[i])
            if t.isascii()
            and t.isalpha()
            and len(t) >= 6
            and corrector.counts.get(t, 0) >= 100
            and t not in corrector.protected
        ]
        if not words:
            continue
        word = words[0]
        kind = rng.choice(["delete", "insert", "substitute", "transpose"])
        pos = rng.randrange(len(word) - 1)
        if kind == "delete":
            typo = word[:pos] + word[pos + 1 :]
        elif kind == "insert":
            typo = word[:pos] + rng.choice(letters) + word[pos:]
        elif kind == "substitute":
            typo = word[:pos] + rng.choice(letters.replace(word[pos], "")) + word[pos + 1 :]
        else:
            if word[pos] == word[pos + 1]:
                continue
            typo = word[:pos] + word[pos + 1] + word[pos] + word[pos + 2 :]
        if (
            typo == word
            or corrector.counts.get(typo, 0) >= processor.config.typo.known_word_min_count
        ):
            continue  # the edit produced another real word: not a typo test
        used += 1
        correction = corrector.correct(typo)
        if correction is None:
            outcome = "not_corrected"
        elif correction.corrected == word:
            outcome = "restored"
        else:
            outcome = "wrong_correction"
        outcomes[kind][outcome] += 1
        outcomes["all"][outcome] += 1
        if outcome == "wrong_correction" and len(samples) < 25:
            samples.append({"original": word, "typo": typo, "corrected_to": correction.corrected})
    return {
        "seed": seed,
        "words_tested": used,
        "by_edit_type": {
            k: {
                **dict(v),
                "restored_rate": _rate(v["restored"], sum(v.values())),
                "wrong_rate": _rate(v["wrong_correction"], sum(v.values())),
            }
            for k, v in sorted(outcomes.items())
        },
        "wrong_correction_samples": samples,
    }


def review_samples(
    results: list[StructuredQuery], queries: pd.DataFrame, seed: int
) -> dict[str, Any]:
    """Lists for manual review: every price intent, and real-query corrections."""
    price = [
        {
            "query": r.original_query,
            "locale": r.locale,
            "min": r.min_price,
            "max": r.max_price,
            "currency": r.currency,
            "operator": r.price_operator,
            "raw": r.raw_price_expression,
        }
        for r in results
        if r.price_operator is not None
    ]
    rejected = [
        {
            "query": r.original_query,
            "locale": r.locale,
            "notes": [w for w in r.processing_metadata.warnings if w.startswith("price:rejected")],
        }
        for r in results
        if any(w.startswith("price:rejected") for w in r.processing_metadata.warnings)
    ]
    corrections = Counter((c.original, c.corrected) for r in results for c in r.corrected_terms)
    decisions = Counter(p.decision for r in results for p in r.processing_metadata.typo_proposals)
    abstained = [
        {
            "query": r.original_query,
            "original": p.original,
            "candidate": p.candidate,
            "runner_up": p.runner_up,
            "confidence": p.confidence,
            "decision": p.decision,
        }
        for r in results
        for p in r.processing_metadata.typo_proposals
        if p.decision != "applied"
    ]
    rng = random.Random(seed)
    corrected_queries = [r for r in results if r.corrected_terms]
    sample = rng.sample(corrected_queries, min(40, len(corrected_queries)))
    return {
        "price_intents": price,
        "price_rejections": rejected,
        "correction_pairs_total": sum(corrections.values()),
        "typo_proposal_decisions": dict(sorted(decisions.items())),
        "abstained_proposals_sample": sorted(
            random.Random(seed).sample(abstained, min(30, len(abstained))),
            key=lambda x: x["query"],
        ),
        "most_common_corrections": [
            {"original": o, "corrected": c, "count": n} for (o, c), n in corrections.most_common(40)
        ],
        "corrected_query_sample": [
            {
                "query": r.original_query,
                "corrections": [
                    f"{c.original}->{c.corrected} ({c.similarity})" for c in r.corrected_terms
                ],
            }
            for r in sorted(sample, key=lambda r: r.original_query)
        ],
    }


def example_outputs(
    results: list[StructuredQuery], queries: pd.DataFrame, seed: int, per_locale: int = 6
) -> list[dict[str, Any]]:
    """Deterministic sample of structured outputs per locale (mostly with extractions)."""
    rng = random.Random(seed)
    out = []
    for loc in sorted(queries["locale"].unique()):
        idx = [i for i in range(len(results)) if queries["locale"].iat[i] == loc]
        rich = [
            i
            for i in idx
            if results[i].brands
            or results[i].attributes
            or results[i].category
            or results[i].price_operator
        ]
        pick = rng.sample(rich, min(per_locale - 2, len(rich))) + rng.sample(idx, 2)
        for i in sorted(set(pick)):
            r = results[i]
            out.append(
                {
                    "locale": loc,
                    "original_query": r.original_query,
                    "normalised_query": r.normalised_query,
                    "retrieval_query": r.retrieval_query,
                    "corrected_query_variant": r.corrected_query_variant,
                    "language": r.language,
                    "corrected_terms": [f"{c.original}->{c.corrected}" for c in r.corrected_terms],
                    "brand": r.brand,
                    "brands": [f"{b.brand} ({b.role})" for b in r.brands],
                    "category": r.category,
                    "price": None
                    if r.price_operator is None
                    else f"{r.price_operator} min={r.min_price} max={r.max_price} {r.currency}",
                    "attributes": [f"{a.name}={a.value}" for a in r.attributes],
                    "skipped": r.processing_metadata.skipped,
                }
            )
    return out
