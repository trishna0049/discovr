"""Serialise profiling / preprocessing results to JSON and Markdown."""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from src.data.inventory import format_bytes


def to_jsonable(value: Any) -> Any:
    """Recursively convert numpy / pathlib values into JSON-serialisable types."""
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple | set | frozenset):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return None if np.isnan(value) else float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return to_jsonable(value.tolist())
    if isinstance(value, Path):
        return value.as_posix()
    return value


def write_json(data: dict[str, Any], path: Path) -> None:
    """Write ``data`` as pretty-printed UTF-8 JSON (atomically)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(to_jsonable(data), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    tmp.replace(path)


def write_text(text: str, path: Path) -> None:
    """Write UTF-8 text atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def utc_timestamp() -> str:
    """Current UTC time in ISO-8601 format (seconds precision)."""
    return datetime.now(tz=UTC).isoformat(timespec="seconds")


# --------------------------------------------------------------------------- #
# Markdown helpers
# --------------------------------------------------------------------------- #
def _fmt(value: Any) -> str:
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        return f"{value:,.4f}".rstrip("0").rstrip(".")
    return str(value).replace("|", "\\|").replace("\n", " ")


def md_table(headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    """Render a GitHub-flavoured Markdown table."""
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(_fmt(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def _schema_table(profile: dict[str, Any]) -> str:
    missing = profile.get("missing", {})
    rows = []
    for col in profile["schema"]:
        m = missing.get(col["name"], {})
        rows.append(
            (
                col["name"],
                col["type"],
                m.get("nulls", "-"),
                m.get("nulls_pct", "-"),
                m.get("empty_strings", m.get("empty_lists", "-")),
                m.get("missing_total_pct", "-"),
            )
        )
    return md_table(
        ["column", "type", "nulls", "nulls %", "empty str/list", "missing total %"], rows
    )


def _top_table(entries: list[dict[str, Any]], label: str = "value") -> str:
    return md_table(
        [label, "count", "% of rows"], [(e["value"], e["count"], e["pct"]) for e in entries]
    )


def _dist_row(name: str, d: dict[str, Any]) -> tuple[Any, ...]:
    keys = ("count", "mean", "p1", "p5", "p50", "p95", "p99", "p100")
    return (name, *(d.get(k, "-") for k in keys))


def render_profile_markdown(profile: dict[str, Any]) -> str:
    """Render the raw-data profile as a human-readable Markdown report."""
    ex, pr, md = profile["esci_examples"], profile["esci_products"], profile["amazon_metadata"]
    run = profile["run"]
    out: list[str] = [
        "# DISCovr — Raw data profile (Phase 1)",
        "",
        f"Generated {run['generated_at']} by `scripts/profile_raw_data.py` "
        f"(runtime {run['runtime_seconds']} s, peak memory {run['peak_memory_mb']} MiB). "
        "All figures are computed from the raw files; nothing is assumed.",
        "",
        "## 1. Amazon ESCI — examples",
        "",
        f"`{ex['file']['file']}` — {format_bytes(ex['file']['size_bytes'])}, "
        f"{ex['file']['rows']:,} rows \u00d7 {ex['file']['columns']} columns, "
        f"{ex['file']['row_groups']} row group(s).",
        "",
        _schema_table(ex),
        "",
        f"- `__index_level_0__` equals the row position: "
        f"**{ex['index_column_equals_row_position']}** (pandas index artefact; dropped).",
        "",
        "**Uniqueness and duplicates**",
        "",
        md_table(["metric", "value"], [*ex["unique"].items(), *ex["duplicates"].items()]),
        "",
        "**Value counts**",
        "",
        md_table(
            ["column", "value", "rows"],
            [(c, k, v) for c, vc in ex["value_counts"].items() for k, v in vc.items()],
        ),
        "",
        "**Relevance-label distribution (rows)**",
        "",
        md_table(
            ["subset", "E", "S", "C", "I"],
            [
                (
                    "overall",
                    *(
                        f"{v['count']:,} ({v['pct']}%)"
                        for v in ex["label_distribution"]["overall"].values()
                    ),
                ),
                *(
                    (f"split={k}", *(f"{v['count']:,} ({v['pct']}%)" for v in d.values()))
                    for k, d in ex["label_distribution"]["by_split"].items()
                ),
                *(
                    (f"locale={k}", *(f"{v['count']:,} ({v['pct']}%)" for v in d.values()))
                    for k, d in ex["label_distribution"]["by_locale"].items()
                ),
                (
                    "small_version=1",
                    *(
                        f"{v['count']:,} ({v['pct']}%)"
                        for v in ex["label_distribution"]["small_version_rows"].values()
                    ),
                ),
            ],
        ),
        "",
        "**Queries by locale and official split**",
        "",
        md_table(["locale/split", "queries"], ex["queries_by_locale_and_split"].items()),
        "",
        "**Examples per query**",
        "",
        md_table(
            ["metric", "count", "mean", "p1", "p5", "p50", "p95", "p99", "max"],
            [_dist_row("examples/query", ex["examples_per_query"])],
        ),
        "",
        "**Anomalies**",
        "",
        md_table(["check", "result"], ex["anomalies"].items()),
        "",
        f"Small version: {ex['small_version']['rows']:,} rows; "
        f"{ex['small_version']['queries_with_any_small_rows']:,} queries have at least one "
        f"small-version row. Filter rule: {ex['small_version']['filter_rule']}.",
        "",
        "### Query sources CSV",
        "",
        f"`{ex['sources']['file']}` — {format_bytes(ex['sources']['size_bytes'])}, "
        f"{ex['sources']['rows']:,} rows; columns "
        + ", ".join(f"`{c['name']}` ({c['type']})" for c in ex["sources"]["columns"])
        + ".",
        "",
        md_table(
            ["metric", "value"],
            [
                *((f"source={k}", v) for k, v in ex["sources"]["value_counts"].items()),
                *((f"missing {k}", v) for k, v in ex["sources"]["missing"].items()),
                ("duplicate query_id", ex["sources"]["duplicate_query_id"]),
                (
                    "example query_ids missing from sources",
                    ex["sources"]["example_query_ids_missing_from_sources"],
                ),
                (
                    "source query_ids missing from examples",
                    ex["sources"]["source_query_ids_missing_from_examples"],
                ),
            ],
        ),
        "",
        "## 2. Amazon ESCI — products",
        "",
        f"`{pr['file']['file']}` — {format_bytes(pr['file']['size_bytes'])}, "
        f"{pr['file']['rows']:,} rows \u00d7 {pr['file']['columns']} columns, "
        f"{pr['file']['row_groups']} row group(s) (streamed in batches).",
        "",
        _schema_table(pr),
        "",
        md_table(
            ["metric", "value"],
            [
                *((f"locale={k}", v) for k, v in pr["locale_counts"].items()),
                *pr["unique"].items(),
                *pr["duplicates"].items(),
                *pr["coverage"].items(),
            ],
        ),
        "",
        "**Text length (characters)**",
        "",
        md_table(
            ["column", "non-null", "mean", "p1", "p5", "p50", "p95", "p99", "max"],
            [_dist_row(k, v) for k, v in pr["text_length_chars"].items()],
        ),
        "",
        "**Markup and encoding issues (rows affected)**",
        "",
        md_table(
            ["column", "HTML tags", "HTML entities", "U+FFFD replacement char"],
            [
                (
                    c,
                    v.get("html_tag_rows", 0),
                    v.get("html_entity_rows", 0),
                    v.get("replacement_char_rows", 0),
                )
                for c, v in pr["markup_and_encoding"].items()
            ],
        ),
        "",
        f"**Brand** — {pr['brand']['distinct_brands_excluding_placeholders']:,} distinct values "
        "(excluding placeholders); "
        f"{pr['brand']['placeholder_rows']:,} rows hold a placeholder brand.",
        "",
        md_table(
            ["locale", "missing brand", "missing %"],
            [(k, v["count"], v["pct"]) for k, v in pr["brand"]["missing_by_locale"].items()],
        ),
        "",
        "Placeholder values found:",
        "",
        _top_table(pr["brand"]["placeholder_values"]),
        "",
        "Top brands (all locales, placeholders excluded):",
        "",
        _top_table(pr["brand"]["top_overall"], "brand"),
        "",
        f"- Category: {pr['category']}.",
        f"- Price: {pr['price']}.",
        "",
        "## 3. Amazon Reviews 2023 — Electronics metadata",
        "",
        f"{len(md['shards'])} shards, {format_bytes(md['size_bytes'])}, {md['rows']:,} rows \u00d7 "
        f"{len(md['schema'])} top-level columns ({md['shards'][0]['columns']} physical Parquet "
        "leaf columns, because `images` and `videos` are structs). "
        "Schemas identical across shards: "
        f"**{md['schemas_identical_across_shards']}**.",
        "",
        md_table(
            ["shard", "size", "rows", "row groups"],
            [
                (s["file"], format_bytes(s["size_bytes"]), s["rows"], s["row_groups"])
                for s in md["shards"]
            ],
        ),
        "",
        _schema_table(md),
        "",
        md_table(
            ["metric", "value"],
            [
                ("distinct parent_asin", md["unique"]["parent_asin"]),
                *md["duplicates"].items(),
                *(
                    (f"parent_asin length={k}", v)
                    for k, v in md["id_format"]["length_counts"].items()
                ),
                ("parent_asin starting with B0", md["id_format"]["starts_with_B0"]),
                ("rows with no large images", md["images_large_empty_rows"]),
            ],
        ),
        "",
        "**Price** (raw column is a string)",
        "",
        md_table(
            ["status", "rows", "%"],
            [(k, v["count"], v["pct"]) for k, v in md["price"]["status_counts"].items()],
        ),
        "",
        md_table(
            ["metric", "count", "mean", "p1", "p5", "p50", "p95", "p99", "max"],
            [_dist_row("valid price (USD)", md["price"]["valid_price_distribution"])],
        ),
        "",
        f"Valid prices > 1,000: {md['price']['valid_price_over_1000']:,}; "
        f"> 10,000: {md['price']['valid_price_over_10000']:,}. "
        f"Ten highest: {', '.join(_fmt(p) for p in md['price']['valid_price_top10'])}.",
        "",
        "Non-numeric raw price values (most common):",
        "",
        _top_table(md["price"]["non_numeric_raw_examples"], "raw price"),
        "",
        "**Ratings**",
        "",
        md_table(
            ["metric", "count", "mean", "p1", "p5", "p50", "p95", "p99", "max"],
            [
                _dist_row("average_rating", md["rating"]["average_rating"]),
                _dist_row("rating_number", md["rating"]["rating_number"]),
            ],
        ),
        "",
        f"average_rating outside [1, 5]: {md['rating']['average_rating_out_of_range_1_5']:,}; "
        f"rating_number = 0: {md['rating']['rating_number_zero']:,}; "
        f"negative: {md['rating']['rating_number_negative']:,}.",
        "",
        f"**Brand** — rule: {md['brand']['resolution_rule']}.",
        "",
        md_table(
            ["metric", "value"],
            [
                *((f"source={k}", v) for k, v in md["brand"]["source_counts"].items()),
                *(
                    (f"details.Brand vs store: {k}", v)
                    for k, v in md["brand"]["details_brand_vs_store_when_both_present"].items()
                ),
                ("details JSON parse errors", md["brand"]["details_json_parse_errors"]),
                ("placeholder rows", md["brand"]["placeholder_rows"]),
                ("distinct brands", md["brand"]["distinct_brands"]),
            ],
        ),
        "",
        _top_table(md["brand"]["top"], "brand"),
        "",
        f"**Category** — {md['category']['main_category_distinct']:,} distinct `main_category` "
        f"values; {md['category']['categories_leaf_distinct']:,} distinct leaf categories.",
        "",
        _top_table(md["category"]["main_category_top"], "main_category"),
        "",
        md_table(["categories depth", "rows"], md["category"]["categories_depth_counts"].items()),
        "",
        "Top second-level categories:",
        "",
        _top_table(md["category"]["categories_level2_top"], "category level 2"),
        "",
    ]
    return "\n".join(out)
