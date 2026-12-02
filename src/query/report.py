"""Markdown rendering of the query-understanding evaluation (``reports/query/``)."""

from __future__ import annotations

from typing import Any

from src.data.reporting import md_table
from src.utils.config import AppConfig

LOCALES = ("us", "es", "jp")


def _pct(value: float | None) -> str:
    return "\u2013" if value is None else f"{100 * value:.1f}%"


def _fmt(value: Any) -> str:
    if value is None:
        return "\u2013"
    if isinstance(value, dict):
        return ", ".join(f"{k}→{v}" for k, v in value.items()) or "(no change)"
    if isinstance(value, list | tuple):
        return "; ".join(_fmt(v) for v in value) or "(none)"
    return str(value)


def _typo_summary(typo: dict[str, Any]) -> str:
    stats = typo["by_edit_type"]["all"]
    restored, wrong = stats["restored_rate"], stats["wrong_rate"]
    return f"{_pct(restored)} / {_pct(wrong)} / {_pct(1 - restored - wrong)}"


def _controlled_table(rows: list[dict[str, Any]], with_locale: bool = True) -> str:
    headers = ["#", *(["locale"] if with_locale else []), "query", "expected", "observed", "result"]
    body = []
    for i, r in enumerate(rows, 1):
        mark = (
            "pass" if r["passed"] else ("known limitation" if r.get("known_limitation") else "FAIL")
        )
        body.append(
            (
                i,
                *([r["locale"]] if with_locale else []),
                f"`{r['query']}`",
                _fmt(r["expected"]),
                _fmt(r["observed"]),
                mark,
            )
        )
    return md_table(headers, body)


def render_report(evaluation: dict[str, Any], config: AppConfig) -> str:
    """Render the evaluation dictionary as Markdown."""
    ctl = evaluation["controlled"]
    cov = evaluation["coverage"]
    brand = evaluation["brand_silver"]
    cat = evaluation["category_silver"]
    typo = evaluation["typo_perturbation"]
    review = evaluation["review"]
    vq = evaluation["validation_queries"]
    rt = evaluation["runtime"]
    vstats = evaluation["vocabulary"]["stats"]
    q = config.query

    lines: list[str] = [
        "# DISCovr — Phase 2 query understanding: evaluation report",
        "",
        f"Generated {evaluation['generated_at']} by `scripts/evaluate_query_understanding.py` "
        f"(vocabulary `{evaluation['vocabulary']['fingerprint']}`). All numbers below are "
        "produced by that script; the subjective typo review is in "
        "[`manual_review.md`](manual_review.md) and the Phase 2 review corrections in "
        "[`phase2_review_corrections.md`](phase2_review_corrections.md).",
        "",
        "> **Development-set results.** Every validation-split number in this report is a "
        "*development-set* result: rules were adjusted after inspecting validation output, so "
        "these numbers are optimistic and must not be read as held-out performance. Silver "
        "agreement is **not precision**. The official test split is not read by Phase 2.",
        "",
        "## 1. Methodology",
        "",
        "* **Data.** Vocabularies come from the processed product catalogue (brands, title "
        "words), the Amazon Electronics metadata (category tree) and **official-train queries "
        f"only** (`query.vocabulary_query_splits = {list(q.vocabulary_query_splits)}`). "
        f"Evaluation uses the **validation split** ({vq['total']:,} queries: "
        + ", ".join(f"{k} {v:,}" for k, v in vq["by_locale"].items())
        + f"; small-version subset {vq['small_version_subset']:,}). "
        "**The official test split is never read.**",
        "* **Development caveat.** Validation output was inspected while building Phase 2 "
        "(typo guards, category rules and colour handling were refined after reviewing it). "
        "The validation split is therefore a *development set*; held-out evaluation is "
        "deferred to a later phase.",
        "* **Controlled cases** (`src/query/evaluation_cases.py`): hand-labelled with the "
        "*intended* interpretation (not the current output). Known weaknesses are kept and "
        "reported as failures. Exact-match accuracy is reported only for these.",
        "* **Silver-standard agreement** (no human labels exist for query intent): brands are "
        "compared with the brands of the query's Exact-labelled products; categories (US) with "
        "the Amazon-metadata categories of Exact products that have a title-consistent "
        "metadata match. This is agreement with weak labels, **not precision**.",
        "* **Typo correction** is measured with a seeded perturbation experiment (one random "
        "edit injected into frequent, correctly spelled words of validation queries) and a "
        "**subjective review** of a sample of real corrections. That review was performed by "
        "the AI assistant that built Phase 2 (not by a human annotator) and should be "
        "spot-checked by a person.",
        "* **Coverage** (share of queries with an extraction) is reported everywhere else.",
        "",
        "## 2. Summary (controlled cases: hand-labelled; all other rows: development set)",
        "",
        md_table(
            ["component", "evidence", "result"],
            [
                *(
                    (name, f"controlled cases ({s['passed']}/{s['cases']})", _pct(s["accuracy"]))
                    for name, s in ctl["summary"].items()
                ),
                *(
                    (
                        f"brand ({loc})",
                        "silver agreement / explicit-brand recall",
                        f"{_pct(brand['full'][loc]['silver_agreement'])} / "
                        f"{_pct(brand['full'][loc]['explicit_brand_recall'])}",
                    )
                    for loc in LOCALES
                    if loc in brand["full"]
                ),
                (
                    "category (us)",
                    "silver agreement strict / lenient",
                    f"{_pct(cat['strict_agreement'])} / {_pct(cat['lenient_agreement'])} "
                    f"(n={cat['category_extracted']})",
                ),
                ("typo (us)", "perturbation: restored / wrong / unchanged", _typo_summary(typo)),
            ],
        ),
        "",
        "## 3. Vocabularies",
        "",
        md_table(
            [
                "locale",
                "catalogue brands",
                "with ≥ min products",
                "accepted surfaces",
                "rejected: common word",
                "rejected: low query support",
                "training queries",
            ],
            [
                (
                    loc,
                    s["catalogue_brands"],
                    s["brands_with_min_products"],
                    s["accepted_surfaces"],
                    s["rejected_common_word"],
                    s["rejected_low_query_support"],
                    s["training_queries_used"],
                )
                for loc, s in sorted(vstats.get("brands", {}).items())
            ],
        ),
        "",
    ]
    for loc, s in vstats.get("categories", {}).items():
        lines += [
            f"Category vocabulary ({loc}): {s['phrases']:,} phrases from {s['category_nodes']:,} "
            f"metadata category nodes; {s['excluded_nodes_skipped']} promotional/internal nodes "
            f"excluded; {len(s['synonyms_applied'])} synonyms applied, "
            f"{len(s['synonyms_skipped_missing_target'])} skipped (target missing). "
            "es/jp have **no category vocabulary** (the metadata is US/English only), so they "
            "never receive a category.",
            "",
        ]

    lines += ["## 4. Controlled test cases", ""]
    titles = {
        "normalisation": "Normalisation",
        "price": "Price intent",
        "attributes": "Attributes",
        "typo": "Typo correction",
        "brand": "Brands (real vocabulary)",
        "category": "Categories (real vocabulary)",
    }
    for key, title in titles.items():
        s = ctl["summary"][key]
        lines += [
            f"### {title} — {s['passed']}/{s['cases']} ({_pct(s['accuracy'])})",
            "",
            _controlled_table(ctl[key], with_locale=key != "normalisation"),
            "",
        ]

    lines += [
        "## 5. Coverage on validation queries (development set)",
        "",
        "Share of queries with each extraction. *full* = all validation queries; *small* = "
        "validation queries with at least one small-version row (reported separately).",
        "",
    ]
    keys = [
        ("matches_phase1_query_normalized", "normalised = Phase 1 `query_normalized`"),
        ("language_confident", "language confident"),
        ("typo_corrected", "≥1 typo correction"),
        ("brand_product", "product brand"),
        ("brand_compatibility", "compatibility brand"),
        ("category", "category"),
        ("price", "price intent"),
        ("any_attribute", "any attribute"),
        ("attribute:colour", "colour"),
        ("attribute:model_identifier", "model identifier"),
        ("attribute:storage", "storage"),
        ("attribute:ram", "RAM"),
        ("attribute:capacity", "capacity (RAM/storage ambiguous)"),
        ("attribute:size", "size (inch)"),
        ("attribute:battery_capacity", "battery capacity"),
        ("retrieval_differs_from_normalised", "retrieval query ≠ normalised (price removed)"),
        ("corrected_query_variant", "corrected query variant created"),
    ]
    for subset in ("full", "small"):
        cols = [c for c in (*LOCALES, "all") if c in cov[subset]]
        lines += [
            f"**{subset}** ("
            + ", ".join(f"{c} n={cov[subset][c]['queries']:,}" for c in cols)
            + ")",
            "",
            md_table(
                ["metric", *cols],
                [
                    (label, *(_pct(cov[subset][c]["rates"].get(k)) for c in cols))
                    for k, label in keys
                ],
            ),
            "",
        ]
    steps = sorted(
        {s for c in LOCALES for s in cov["full"].get(c, {}).get("normalisation_steps", {})}
    )
    lines += [
        "Normalisation steps applied (full validation set):",
        "",
        md_table(
            ["step", *LOCALES],
            [
                (s, *(_pct(cov["full"][c]["normalisation_steps"].get(s, 0.0)) for c in LOCALES))
                for s in steps
            ],
        ),
        "",
        "## 6. Brand extraction — silver agreement (development set; not precision)",
        "",
        "* *silver agreement*: among queries with an extracted product brand and at least one "
        "Exact product with a known brand, the share where the extracted brand is the brand of "
        'an Exact product. Disagreement is not always an error (e.g. "apple watch band": the '
        "Exact products are third-party bands).",
        "* *explicit-brand recall*: among queries whose Exact products all share one brand that is "
        "written in the query, the share where that brand is extracted (any role).",
        "",
    ]
    for subset in ("full", "small"):
        lines += [
            f"**{subset}**",
            "",
            md_table(
                [
                    "locale",
                    "queries w/ Exact brand",
                    "brand extracted",
                    "silver agreement",
                    "explicit-brand queries",
                    "explicit-brand recall",
                ],
                [
                    (
                        loc,
                        v["queries_with_exact_brand"],
                        v["primary_brand_extracted"],
                        _pct(v["silver_agreement"]),
                        v["explicit_single_brand_queries"],
                        _pct(v["explicit_brand_recall"]),
                    )
                    for loc, v in brand[subset].items()
                ],
            ),
            "",
        ]
    lines += [
        "## 7. Category extraction — silver agreement (US; development set; not precision)",
        "",
        f"Evaluable validation queries (an Exact product has a title-consistent metadata match "
        f"with a non-empty category path): **{cat['evaluable_queries']:,}** of "
        f"{cat['us_validation_queries']:,} US queries. Category extracted for "
        f"{cat['category_extracted']:,} ({_pct(cat['coverage_on_evaluable'])}).",
        "",
        md_table(
            ["agreement", "definition", "value"],
            [
                (
                    "strict",
                    "extracted node name occurs in the product's category path",
                    _pct(cat["strict_agreement"]),
                ),
                (
                    "lenient",
                    "head word of the matched phrase occurs in a node name of the path",
                    _pct(cat["lenient_agreement"]),
                ),
            ],
        ),
        "",
        "The evaluable subset is biased towards electronics (only products with metadata "
        "matches qualify), so these numbers do not describe non-electronics queries, where "
        "the correct behaviour is usually *no category*.",
        "",
        "## 8. Typo correction (development set)",
        "",
        f"Perturbation experiment (seed {typo['seed']}, {typo['words_tested']:,} words; each a "
        "frequent, correctly spelled word from a US validation query with one injected edit):",
        "",
        md_table(
            [
                "edit type",
                "restored",
                "wrong correction",
                "not corrected",
                "restored rate",
                "wrong rate",
            ],
            [
                (
                    k,
                    v.get("restored", 0),
                    v.get("wrong_correction", 0),
                    v.get("not_corrected", 0),
                    _pct(v["restored_rate"]),
                    _pct(v["wrong_rate"]),
                )
                for k, v in typo["by_edit_type"].items()
            ],
        ),
        "",
        "Wrong corrections in the experiment (sample):",
        "",
        md_table(
            ["original", "typo", "corrected to"],
            [
                (s["original"], s["typo"], s["corrected_to"])
                for s in typo["wrong_correction_samples"]
            ],
        ),
        "",
        f"On real US validation queries {_pct(cov['full']['us']['rates']['typo_corrected'])} of "
        f"queries received an applied correction ({review['correction_pairs_total']} "
        "corrections). Every proposal is kept in `processing_metadata.typo_proposals`. "
        "**Corrections never change the primary `retrieval_query`**: `applied` ones only "
        "build the optional additional `corrected_query_variant` (all applied corrections, "
        "left to right — one variant per query). Proposal decisions:",
        "",
        md_table(
            ["decision", "proposals"],
            list(review.get("typo_proposal_decisions", {}).items()),
        ),
        "",
        "Sample of abstained proposals (these appear in neither query):",
        "",
        md_table(
            ["query", "token", "candidate", "runner-up", "confidence", "decision"],
            [
                (
                    f"`{a['query']}`",
                    a["original"],
                    a["candidate"],
                    _fmt(a["runner_up"]),
                    a["confidence"],
                    a["decision"],
                )
                for a in review.get("abstained_proposals_sample", [])
            ],
        ),
        "",
        "A subjectively reviewed random sample of applied corrections is in "
        "[`manual_review.md`](manual_review.md) (AI-assistant review, not a human annotation).",
        "",
        "## 9. Price intent on real queries",
        "",
        f"Price expressions are rare in ESCI. All {len(review['price_intents'])} detected "
        "validation-query price intents:",
        "",
        md_table(
            ["locale", "query", "operator", "min", "max", "currency", "expression"],
            [
                (
                    p["locale"],
                    f"`{p['query']}`",
                    p["operator"],
                    _fmt(p["min"]),
                    _fmt(p["max"]),
                    _fmt(p["currency"]),
                    f"`{p['raw']}`",
                )
                for p in review["price_intents"]
            ],
        ),
        "",
        "Expressions rejected by a guard:",
        "",
        md_table(
            ["locale", "query", "reason"],
            [
                (p["locale"], f"`{p['query']}`", "; ".join(p["notes"]))
                for p in review["price_rejections"]
            ],
        ),
        "",
        "## 10. Example structured outputs (validation queries)",
        "",
        md_table(
            [
                "locale",
                "original",
                "retrieval query (primary)",
                "corrected variant",
                "brand(s)",
                "category",
                "price",
                "attributes",
                "corrections",
            ],
            [
                (
                    e["locale"],
                    f"`{e['original_query']}`",
                    f"`{e['retrieval_query']}`",
                    _fmt(e.get("corrected_query_variant")),
                    _fmt(e["brands"]),
                    _fmt(e["category"]),
                    _fmt(e["price"]),
                    _fmt(e["attributes"]),
                    _fmt(e["corrected_terms"]),
                )
                for e in evaluation["examples"]
            ],
        ),
        "",
        "## 11. Runtime",
        "",
        md_table(
            ["measure", "value"],
            [
                ("vocabulary load (cached)", f"{rt['vocabulary_load_or_build_seconds']} s"),
                (
                    "validation queries processed",
                    f"{vq['total']:,} in {rt['validation_processing_seconds']} s",
                ),
                ("mean time per query", f"{rt['mean_ms_per_query']} ms"),
                (
                    "process peak memory",
                    f"{rt['peak_memory_mb']} MiB (includes evaluation data loading)",
                ),
            ],
        ),
        "",
        "## 12. Known limitations",
        "",
        "* **Colour words inside names** are suppressed only for configured fixed expressions "
        "(`black panther`, `white noise`, `blue yeti`, ...) and inside matched brand names; "
        "unlisted names containing colour words still yield a colour.",
        "* **Category phrases are not query-validated**; a single-word category used as a "
        "modifier (`memory foam pillow`) is now down-weighted, but a single word in head "
        "position is still trusted (`nintendo switch` → *Switches*, strict xfail). Category is "
        "a soft ranking hint (`hints`), never a filter.",
        "* **Categories exist only for US/English Electronics**: es/jp queries and "
        "non-electronics US queries get no category by design.",
        "* **Typo correction** is enabled for US/English only. It cannot fix misspellings that "
        "are themselves frequent in product titles (`wireles`, `jewlery` are protected as "
        "known words), sometimes corrects into a frequent misspelling (`vaccumm`→`vaccum`), "
        "into a different real word (`havic`→`mavic`), or over-corrects a rare correct brand "
        "spelling (`thorlo`→`thorlos`); the confidence margin and misspelled-target checks "
        "now abstain on ambiguous cases (`adress`, `gater`, `vaccumm`, `havic`), but "
        "single-candidate errors on rare proper names remain (`saltana`→`santana`, "
        "`chuckie`→`chuckit`, `loxon`→`loxton`). There is no general dictionary; the "
        "vocabulary is the catalogue.",
        "* **Japanese has no word segmentation**: brands and colours match only whole kana/kanji "
        "runs (`ソニー` matches, `ソニーテレビ` does not). A dictionary-based prefix split was "
        "measured on training queries and rejected as unreliable (see "
        "[`phase2_review_corrections.md`](phase2_review_corrections.md)). Latin-script tokens "
        "inside Japanese text are handled.",
        "* **Brand surfaces inside longer names**: `blue yeti microphone` yields the brand "
        "YETI (the cooler brand); the colour is correctly suppressed.",
        '* **Brand roles**: "samsung galaxy s21 case" yields Samsung as the *product* brand; '
        "only explicit cues (`for`, `compatible with`, `para`, `用`) mark compatibility.",
        "* **RAM vs storage** without a cue is decided by a value threshold (≥ 64 GB → storage); "
        "smaller values stay `capacity` (ambiguous) instead of guessing.",
        "* **Price**: bare numbers are accepted only with an operator and pass unit/age guards; "
        "currency is never inferred from the locale; `$` is mapped to USD.",
        "* **Silver labels** are weak: Exact products reflect what annotators accepted, not the "
        "user's stated intent.",
        "",
    ]
    return "\n".join(lines)
