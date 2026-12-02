"""Memory-conscious profiling of the raw datasets.

* ESCI examples (~2.6M rows) are profiled in memory.
* ESCI products and the Amazon metadata shards are streamed batch by batch.

Every statistic is computed from the data; nothing is assumed from
documentation. Results are plain dictionaries, serialised to JSON and rendered
to Markdown by :mod:`src.data.reporting`.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from src.data.amazon_metadata import extract_details_brand, resolve_brand
from src.data.esci import product_keys
from src.data.parquet_io import iter_batches, open_parquet
from src.data.prices import PriceStatus, parse_price
from src.data.text import clean_text, normalize_brand
from src.utils.logger import get_logger

logger = get_logger(__name__)

TOP_N = 25
_HTML_TAG = r"<\s*[a-zA-Z/!][^<>]*>"
_HTML_ENTITY = r"&(?:[a-zA-Z]+|#\d+|#x[0-9a-fA-F]+);"
_PERCENTILES = (0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0)


# --------------------------------------------------------------------------- #
# Generic helpers
# --------------------------------------------------------------------------- #
def pct(part: float, whole: float) -> float:
    """Percentage rounded to 4 decimals (0 when ``whole`` is 0)."""
    return round(100.0 * part / whole, 4) if whole else 0.0


def distribution(values: np.ndarray) -> dict[str, float | int | None]:
    """Count, mean and selected percentiles of a numeric array."""
    values = values[~np.isnan(values)] if values.dtype.kind == "f" else values
    if values.size == 0:
        return {"count": 0}
    qs = np.quantile(values, _PERCENTILES)
    out: dict[str, float | int | None] = {"count": int(values.size), "mean": float(values.mean())}
    out.update({f"p{round(q * 100):g}": float(v) for q, v in zip(_PERCENTILES, qs, strict=True)})
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}


def top_counts(counter: Counter[Any], total: int, n: int = TOP_N) -> list[dict[str, Any]]:
    """Most common values with counts and percentages of ``total``."""
    return [
        {"value": str(value), "count": int(count), "pct": pct(count, total)}
        for value, count in counter.most_common(n)
    ]


def file_info(path: Path) -> dict[str, Any]:
    """File size and Parquet layout (from the footer only)."""
    meta = pq.ParquetFile(path).metadata
    return {
        "file": path.name,
        "size_bytes": path.stat().st_size,
        "rows": meta.num_rows,
        "columns": meta.num_columns,
        "row_groups": meta.num_row_groups,
        "created_by": meta.created_by,
    }


def schema_info(schema: pa.Schema) -> list[dict[str, str]]:
    """Column names and Arrow types."""
    return [{"name": f.name, "type": str(f.type)} for f in schema]


class MissingTracker:
    """Accumulate null / empty-string / empty-list counts per column across batches."""

    def __init__(self) -> None:
        self.rows = 0
        self.nulls: Counter[str] = Counter()
        self.empty_strings: Counter[str] = Counter()
        self.empty_lists: Counter[str] = Counter()

    def update(self, batch: pa.RecordBatch | pa.Table) -> None:
        """Add one batch's counts."""
        self.rows += batch.num_rows
        for name in batch.schema.names:
            col = batch.column(name)
            self.nulls[name] += col.null_count
            if pa.types.is_string(col.type) or pa.types.is_large_string(col.type):
                empty = pc.sum(pc.equal(pc.utf8_trim_whitespace(col), "")).as_py()
                self.empty_strings[name] += int(empty or 0)
            elif pa.types.is_list(col.type):
                empty = pc.sum(pc.equal(pc.list_value_length(col), 0)).as_py()
                self.empty_lists[name] += int(empty or 0)

    def report(self) -> dict[str, dict[str, Any]]:
        """Per-column missing-value statistics."""
        out: dict[str, dict[str, Any]] = {}
        for name in self.nulls:
            entry: dict[str, Any] = {
                "nulls": self.nulls[name],
                "nulls_pct": pct(self.nulls[name], self.rows),
            }
            if name in self.empty_strings:
                entry["empty_strings"] = self.empty_strings[name]
            if name in self.empty_lists:
                entry["empty_lists"] = self.empty_lists[name]
            missing = self.nulls[name] + self.empty_strings[name] + self.empty_lists[name]
            entry["missing_total_pct"] = pct(missing, self.rows)
            out[name] = entry
        return out


def _count_matches(col: pa.Array | pa.ChunkedArray, pattern: str, regex: bool = True) -> int:
    fn = pc.match_substring_regex if regex else pc.match_substring
    return int(pc.sum(fn(col, pattern)).as_py() or 0)


# --------------------------------------------------------------------------- #
# ESCI examples
# --------------------------------------------------------------------------- #
def profile_esci_examples(path: Path, sources_path: Path) -> dict[str, Any]:
    """Profile the ESCI examples file and the query-source CSV."""
    table = pq.read_table(path)
    profile: dict[str, Any] = {"file": file_info(path), "schema": schema_info(table.schema)}
    tracker = MissingTracker()
    tracker.update(table)
    profile["missing"] = tracker.report()

    idx = table["__index_level_0__"]
    profile["index_column_equals_row_position"] = bool(
        pc.all(pc.equal(idx, pa.array(np.arange(table.num_rows)))).as_py()
    )
    df = table.drop_columns(["__index_level_0__"]).to_pandas()
    del table
    n = len(df)

    profile["duplicates"] = {
        "exact_duplicate_rows_excluding_index_column": int(df.duplicated().sum()),
        "duplicate_example_id": int(df["example_id"].duplicated().sum()),
        "duplicate_query_product_pairs": int(
            df.duplicated(["query_id", "product_id", "product_locale"]).sum()
        ),
    }
    profile["unique"] = {
        "query_ids": int(df["query_id"].nunique()),
        "query_strings": int(df["query"].nunique()),
        "product_ids": int(df["product_id"].nunique()),
        "product_locale_pairs": int(len(df.drop_duplicates(["product_id", "product_locale"]))),
    }
    profile["value_counts"] = {
        col: {str(k): int(v) for k, v in df[col].value_counts().sort_index().items()}
        for col in ("product_locale", "esci_label", "split", "small_version", "large_version")
    }

    def label_dist(frame: pd.DataFrame) -> dict[str, Any]:
        counts = frame["esci_label"].value_counts()
        return {
            label: {"count": int(counts.get(label, 0)), "pct": pct(counts.get(label, 0), len(frame))}
            for label in ("E", "S", "C", "I")
        }

    profile["label_distribution"] = {
        "overall": label_dist(df),
        "by_split": {s: label_dist(g) for s, g in df.groupby("split")},
        "by_locale": {loc: label_dist(g) for loc, g in df.groupby("product_locale")},
        "small_version_rows": label_dist(df[df["small_version"] == 1]),
    }

    per_query = df.groupby("query_id").agg(
        n=("example_id", "size"),
        n_split=("split", "nunique"),
        n_small=("small_version", "nunique"),
        locale=("product_locale", "first"),
        split=("split", "first"),
        small=("small_version", "max"),
    )
    profile["examples_per_query"] = distribution(per_query["n"].to_numpy())
    profile["queries_by_locale_and_split"] = {
        f"{loc}/{split}": int(c)
        for (loc, split), c in per_query.groupby(["locale", "split"]).size().items()
    }
    profile["anomalies"] = {
        "query_ids_in_both_official_splits": per_query.index[per_query["n_split"] > 1].tolist(),
        "query_ids_with_mixed_small_version": per_query.index[per_query["n_small"] > 1].tolist(),
        "queries_with_untrimmed_or_repeated_whitespace": int(
            df.drop_duplicates("query_id")["query"].str.contains(r"^\s|\s$|\s{2,}").sum()
        ),
        "queries_with_replacement_char": int(
            df.drop_duplicates("query_id")["query"].str.contains("\ufffd", regex=False).sum()
        ),
    }
    profile["small_version"] = {
        "rows": int((df["small_version"] == 1).sum()),
        "queries_with_any_small_rows": int((per_query["small"] == 1).sum()),
        "filter_rule": "rows where small_version == 1 (row-level flag)",
    }

    sources = pd.read_csv(sources_path)
    profile["sources"] = {
        "file": sources_path.name,
        "size_bytes": sources_path.stat().st_size,
        "rows": len(sources),
        "columns": [{"name": c, "type": str(t)} for c, t in sources.dtypes.items()],
        "missing": {c: int(v) for c, v in sources.isna().sum().items()},
        "duplicate_query_id": int(sources["query_id"].duplicated().sum()),
        "value_counts": {str(k): int(v) for k, v in sources["source"].value_counts().items()},
        "example_query_ids_missing_from_sources": int(
            (~per_query.index.isin(sources["query_id"])).sum()
        ),
        "source_query_ids_missing_from_examples": int(
            (~sources["query_id"].isin(per_query.index)).sum()
        ),
    }
    profile["rows"] = n
    return profile


# --------------------------------------------------------------------------- #
# ESCI products (streamed)
# --------------------------------------------------------------------------- #
def profile_esci_products(
    path: Path, examples_path: Path, batch_size: int, placeholders: frozenset[str]
) -> dict[str, Any]:
    """Stream-profile the ESCI product catalogue."""
    pf = open_parquet(path)
    profile: dict[str, Any] = {"file": file_info(path), "schema": schema_info(pf.schema_arrow)}
    text_cols = ["product_title", "product_description", "product_bullet_point"]
    tracker = MissingTracker()
    lengths: dict[str, list[np.ndarray]] = {c: [] for c in text_cols}
    markup: dict[str, Counter[str]] = {c: Counter() for c in [*text_cols, "product_brand"]}
    locales: Counter[str] = Counter()
    brands: dict[str, Counter[str]] = {}
    brand_missing: Counter[str] = Counter()
    placeholder_values: Counter[str] = Counter()
    row_hashes: list[np.ndarray] = []
    title_hashes: list[np.ndarray] = []

    for batch in iter_batches(path, batch_size):
        tracker.update(batch)
        df = batch.to_pandas()
        row_hashes.append(pd.util.hash_pandas_object(df, index=False).to_numpy())
        lower_titles = pc.utf8_lower(batch.column("product_title"))
        title_keys = pc.binary_join_element_wise(batch.column("product_locale"), lower_titles, "|")
        title_hashes.append(pd.util.hash_array(title_keys.to_numpy(zero_copy_only=False)))
        locales.update(df["product_locale"].tolist())
        for col in text_cols:
            lengths[col].append(
                pc.utf8_length(batch.column(col)).to_numpy(zero_copy_only=False).astype(float)
            )
        for col in markup:
            arr = batch.column(col)
            markup[col]["html_tag_rows"] += _count_matches(arr, _HTML_TAG)
            markup[col]["html_entity_rows"] += _count_matches(arr, _HTML_ENTITY)
            markup[col]["replacement_char_rows"] += _count_matches(arr, "\ufffd", regex=False)
        for locale, brand in zip(df["product_locale"], df["product_brand"], strict=True):
            display, _, is_placeholder = normalize_brand(brand, placeholders)
            if display is None:
                brand_missing[locale] += 1
                continue
            if is_placeholder:
                placeholder_values[display] += 1
            else:
                brands.setdefault(locale, Counter())[display] += 1

    n = tracker.rows
    profile["missing"] = tracker.report()
    profile["rows"] = n
    profile["locale_counts"] = dict(sorted(locales.items()))

    keys_table = pf.read(columns=["product_id", "product_locale"])
    key_array = product_keys(keys_table["product_id"], keys_table["product_locale"])
    keys = key_array.to_pandas()
    ids = keys_table["product_id"].to_pandas()
    all_rows = np.concatenate(row_hashes)
    all_titles = np.concatenate(title_hashes)
    profile["duplicates"] = {
        "exact_duplicate_rows": int(pd.Series(all_rows).duplicated().sum()),
        "duplicate_product_locale_keys": int(keys.duplicated().sum()),
        "product_ids_listed_in_multiple_locales": int(
            (ids.value_counts() > 1).sum()
        ),
        "rows_sharing_identical_title_within_locale": int(
            pd.Series(all_titles).duplicated(keep=False).sum()
        ),
    }
    profile["unique"] = {
        "product_ids": int(ids.nunique()),
        "product_locale_pairs": int(keys.nunique()),
    }

    examples = pq.read_table(examples_path, columns=["product_id", "product_locale"])
    example_keys = pc.unique(product_keys(examples["product_id"], examples["product_locale"]))
    in_examples = pc.is_in(key_array, value_set=example_keys)
    profile["coverage"] = {
        "products_not_referenced_by_examples": int(pc.sum(pc.invert(in_examples)).as_py()),
        "example_keys_missing_from_products": int(
            pc.sum(pc.invert(pc.is_in(example_keys, value_set=key_array.combine_chunks()))).as_py()
        ),
    }

    total_brands: Counter[str] = Counter()
    for counter in brands.values():
        total_brands.update(counter)
    profile["brand"] = {
        "distinct_brands_excluding_placeholders": len(total_brands),
        "missing_by_locale": {
            loc: {"count": brand_missing[loc], "pct": pct(brand_missing[loc], locales[loc])}
            for loc in sorted(locales)
        },
        "placeholder_rows": int(sum(placeholder_values.values())),
        "placeholder_values": top_counts(placeholder_values, n, 40),
        "top_overall": top_counts(total_brands, n),
        "top_by_locale": {
            loc: top_counts(brands.get(loc, Counter()), locales[loc], 10) for loc in sorted(locales)
        },
    }
    profile["text_length_chars"] = {
        col: distribution(np.concatenate(lengths[col])) for col in text_cols
    }
    profile["markup_and_encoding"] = {col: dict(c) for col, c in markup.items()}
    profile["category"] = "not present: the ESCI products schema has no category column"
    profile["price"] = "not present: the ESCI products schema has no price column"
    return profile


# --------------------------------------------------------------------------- #
# Amazon Reviews 2023 metadata (streamed)
# --------------------------------------------------------------------------- #
def profile_amazon_metadata(
    shard_paths: list[Path], batch_size: int, placeholders: frozenset[str]
) -> dict[str, Any]:
    """Stream-profile all Electronics metadata shards."""
    tracker = MissingTracker()
    shards = []
    schema_names: list[list[str]] = []
    main_category: Counter[str] = Counter()
    level2: Counter[str] = Counter()
    leaf: Counter[str] = Counter()
    depth: Counter[int] = Counter()
    brand_counts: Counter[str] = Counter()
    brand_source: Counter[str] = Counter()
    brand_agreement: Counter[str] = Counter()
    placeholder_values: Counter[str] = Counter()
    price_status: Counter[str] = Counter()
    unparseable_examples: Counter[str] = Counter()
    prices: list[float] = []
    ratings: list[np.ndarray] = []
    rating_numbers: list[np.ndarray] = []
    asins: list[np.ndarray] = []
    title_hashes: list[np.ndarray] = []
    images_empty = 0
    details_errors = 0
    schema: pa.Schema | None = None

    for shard in shard_paths:
        shards.append(file_info(shard))
        shard_schema = pq.read_schema(shard)
        schema = schema or shard_schema
        schema_names.append(shard_schema.names)
        for batch in iter_batches(shard, batch_size):
            tracker.update(batch)
            asins.append(batch.column("parent_asin").to_numpy(zero_copy_only=False))
            title_hashes.append(
                pd.util.hash_array(
                    pc.utf8_lower(batch.column("title")).to_numpy(zero_copy_only=False)
                )
            )
            ratings.append(batch.column("average_rating").to_numpy(zero_copy_only=False))
            rating_numbers.append(
                batch.column("rating_number").to_numpy(zero_copy_only=False).astype(float)
            )
            large_images = pc.struct_field(batch.column("images"), "large")
            images_empty += int(pc.sum(pc.equal(pc.list_value_length(large_images), 0)).as_py())

            main_category.update(
                "<null>" if v is None else v for v in batch.column("main_category").to_pylist()
            )
            for cats in batch.column("categories").to_pylist():
                cats = cats or []
                depth[len(cats)] += 1
                if len(cats) > 1:
                    level2[cats[1]] += 1
                if cats:
                    leaf[cats[-1]] += 1
            for raw_price in batch.column("price").to_pylist():
                value, status = parse_price(raw_price)
                price_status[status.value] += 1
                if value is not None:
                    prices.append(value)
                elif status in (PriceStatus.UNPARSEABLE, PriceStatus.LOWER_BOUND_ONLY):
                    unparseable_examples[str(raw_price)] += 1
            for store_raw, details in zip(
                batch.column("store").to_pylist(), batch.column("details").to_pylist(), strict=True
            ):
                details_brand, error = extract_details_brand(details)
                details_errors += error
                store = clean_text(store_raw)
                if details_brand and store:
                    same = details_brand.casefold() == store.casefold()
                    brand_agreement["agree" if same else "disagree"] += 1
                brand, source = resolve_brand(details_brand, store)
                brand_source[str(source)] += 1
                display, key, is_placeholder = normalize_brand(brand, placeholders)
                if is_placeholder:
                    placeholder_values[str(display)] += 1
                elif key:
                    brand_counts[str(display)] += 1

    n = tracker.rows
    all_asins = pd.Series(np.concatenate(asins))
    price_arr = np.asarray(prices, dtype=float)
    rating_arr = np.concatenate(ratings).astype(float)
    rating_n = np.concatenate(rating_numbers)
    profile: dict[str, Any] = {
        "shards": shards,
        "rows": n,
        "size_bytes": sum(s["size_bytes"] for s in shards),
        "schema": schema_info(schema) if schema is not None else [],
        "schemas_identical_across_shards": all(s == schema_names[0] for s in schema_names),
        "missing": tracker.report(),
        "unique": {"parent_asin": int(all_asins.nunique())},
        "duplicates": {
            "duplicate_parent_asin": int(all_asins.duplicated().sum()),
            "exact_duplicate_rows": (
                "0 (implied: parent_asin is unique, so no two rows can be identical)"
                if not all_asins.duplicated().any()
                else "not computed: parent_asin has duplicates"
            ),
            "rows_sharing_identical_title": int(
                pd.Series(np.concatenate(title_hashes)).duplicated(keep=False).sum()
            ),
        },
        "id_format": {
            "length_counts": {
                str(k): int(v) for k, v in all_asins.str.len().value_counts().items()
            },
            "starts_with_B0": int(all_asins.str.startswith("B0").sum()),
        },
        "images_large_empty_rows": images_empty,
        "category": {
            "main_category_top": top_counts(main_category, n, 30),
            "main_category_distinct": len(main_category),
            "categories_depth_counts": {str(k): v for k, v in sorted(depth.items())},
            "categories_level2_top": top_counts(level2, n),
            "categories_leaf_top": top_counts(leaf, n),
            "categories_leaf_distinct": len(leaf),
        },
        "brand": {
            "resolution_rule": "details.Brand if present, else store",
            "source_counts": dict(brand_source),
            "details_brand_vs_store_when_both_present": dict(brand_agreement),
            "details_json_parse_errors": details_errors,
            "placeholder_rows": int(sum(placeholder_values.values())),
            "placeholder_values": top_counts(placeholder_values, n, 40),
            "distinct_brands": len(brand_counts),
            "top": top_counts(brand_counts, n),
        },
        "price": {
            "raw_type": "string",
            "status_counts": {
                s.value: {"count": price_status[s.value], "pct": pct(price_status[s.value], n)}
                for s in PriceStatus
            },
            "valid_price_distribution": distribution(price_arr),
            "valid_price_over_1000": int((price_arr > 1000).sum()),
            "valid_price_over_10000": int((price_arr > 10000).sum()),
            "valid_price_top10": sorted(price_arr.tolist(), reverse=True)[:10],
            "non_numeric_raw_examples": top_counts(unparseable_examples, n, 15),
        },
        "rating": {
            "average_rating": distribution(rating_arr),
            "average_rating_out_of_range_1_5": int(
                ((rating_arr < 1) | (rating_arr > 5)).sum()
            ),
            "rating_number": distribution(rating_n),
            "rating_number_zero": int((rating_n == 0).sum()),
            "rating_number_negative": int((rating_n < 0).sum()),
        },
    }
    return profile
