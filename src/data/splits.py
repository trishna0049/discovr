"""Query-level train / validation / test assignment for ESCI.

Rules (see ``reports/data/preprocessing_decisions.md``):

1. The official ``test`` split is preserved exactly: every official-test row is
   ``test`` and no other row is.
2. The splitting unit is the *query group*: ``(product_locale, query_normalized)``.
   Different query_ids whose text differs only by Unicode width, case, HTML
   entities or whitespace (e.g. full-width vs ASCII ``"fitbit"``) are the same
   search intent and always share a split.
3. Validation groups are sampled from official-train groups only, stratified by
   ``(product_locale, in_small_version)`` with a seeded RNG.
4. Official-train rows that would leak test information are marked ``excluded``
   (kept in the output, never used for training or validation):

   * official-train rows of a query_id that also has official-test rows
     (one exists: query_id 79706);
   * official-train queries whose query group also occurs in the official test
     split (near-duplicate test queries).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from src.data.parquet_io import DataValidationError

TRAIN, VALIDATION, TEST, EXCLUDED = "train", "validation", "test", "excluded"
DATASET_SPLITS = (TRAIN, VALIDATION, TEST, EXCLUDED)
LABELS = ("E", "S", "C", "I")

REASON_MIXED_OFFICIAL_SPLIT = "official_train_rows_of_test_query"
REASON_TEXT_MATCHES_TEST = "normalized_text_matches_test_query"


class SplitLeakageError(DataValidationError):
    """Raised when split assignments violate a leakage or preservation rule."""


@dataclass(frozen=True)
class SplitIntegrityReport:
    """Results of :func:`check_split_integrity` (every count must be zero)."""

    queries_in_multiple_splits: int
    official_test_rows_not_test: int
    test_rows_not_official_test: int
    excluded_rows_from_official_test: int
    query_groups_in_multiple_splits: int

    def as_dict(self) -> dict[str, int]:
        """Return the report as a plain dictionary."""
        return asdict(self)


def query_group_key(locale: pd.Series, query_normalized: pd.Series) -> pd.Series:
    """Build the ``"<locale>|<normalised query>"`` splitting key."""
    return locale.astype(str) + "|" + query_normalized.astype(str)


def build_query_table(examples: pd.DataFrame) -> pd.DataFrame:
    """Aggregate cleaned examples to one row per ``query_id``.

    Raises:
        DataValidationError: If a query_id maps to several query strings or locales.
    """
    grouped = examples.groupby("query_id", sort=True, observed=True)
    consistency = grouped.agg(n_query=("query", "nunique"), n_locale=("product_locale", "nunique"))
    bad = consistency[(consistency["n_query"] > 1) | (consistency["n_locale"] > 1)]
    if not bad.empty:
        raise DataValidationError(
            f"{len(bad)} query_ids map to several query strings or locales: "
            f"{bad.index[:10].tolist()}"
        )

    is_test = examples["official_split"].astype(str).eq(TEST)
    table = grouped.agg(
        query=("query", "first"),
        query_normalized=("query_normalized", "first"),
        product_locale=("product_locale", "first"),
        n_examples=("example_id", "size"),
        n_small_version_examples=("small_version", "sum"),
    )
    table["n_official_test_examples"] = is_test.groupby(examples["query_id"]).sum()
    labels = examples["esci_label"].astype(str)
    for label in LABELS:
        table[f"n_label_{label}"] = labels.eq(label).groupby(examples["query_id"]).sum()

    table["product_locale"] = table["product_locale"].astype(str)
    table["query_group"] = query_group_key(table["product_locale"], table["query_normalized"])
    table["in_small_version"] = table["n_small_version_examples"] > 0
    table["official_split"] = np.where(table["n_official_test_examples"] > 0, TEST, TRAIN)
    table["mixed_official_split"] = table["n_official_test_examples"].between(
        1, table["n_examples"] - 1
    )
    return table.reset_index()


def assign_query_splits(
    query_table: pd.DataFrame, validation_fraction: float, seed: int
) -> pd.DataFrame:
    """Add ``dataset_split`` and ``exclusion_reason`` columns per query.

    Deterministic for a given input, fraction and seed: strata and groups are
    processed in sorted order with one ``numpy.random.Generator``.
    """
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be in (0, 1)")
    table = query_table.copy()
    official_test = table["official_split"].eq(TEST)
    test_groups = set(table.loc[official_test, "query_group"])
    leaks_test = ~official_test & table["query_group"].isin(test_groups)

    table["dataset_split"] = np.where(official_test, TEST, TRAIN)
    table.loc[leaks_test, "dataset_split"] = EXCLUDED
    table["exclusion_reason"] = pd.Series(pd.NA, index=table.index, dtype="string")
    table.loc[leaks_test, "exclusion_reason"] = REASON_TEXT_MATCHES_TEST
    table.loc[table["mixed_official_split"], "exclusion_reason"] = REASON_MIXED_OFFICIAL_SPLIT

    candidates = table[table["dataset_split"].eq(TRAIN)]
    groups = candidates.groupby("query_group", sort=True).agg(
        product_locale=("product_locale", "first"), in_small_version=("in_small_version", "max")
    )
    rng = np.random.default_rng(seed)
    chosen: list[np.ndarray] = []
    for _, stratum in groups.groupby(["product_locale", "in_small_version"], sort=True):
        keys = np.sort(stratum.index.to_numpy())
        n_val = round(len(keys) * validation_fraction)
        chosen.append(keys[rng.permutation(len(keys))[:n_val]])
    if chosen:
        validation_groups = np.concatenate(chosen)
        is_val = table["dataset_split"].eq(TRAIN) & table["query_group"].isin(validation_groups)
        table.loc[is_val, "dataset_split"] = VALIDATION
    return table


def apply_query_splits(examples: pd.DataFrame, query_splits: pd.DataFrame) -> pd.DataFrame:
    """Attach ``dataset_split`` to every example row.

    Official-test rows are always ``test``. Official-train rows are ``excluded``
    if their query is a test query or was excluded at query level; otherwise
    they inherit the query's ``train`` / ``validation`` assignment.
    """
    split_map = query_splits.set_index("query_id")["dataset_split"]
    query_split = examples["query_id"].map(split_map)
    if query_split.isna().any():
        raise DataValidationError("Some examples have a query_id missing from the split table")
    official_test = examples["official_split"].astype(str).eq(TEST)
    dataset_split = np.where(
        official_test,
        TEST,
        np.where(query_split.isin([TEST, EXCLUDED]), EXCLUDED, query_split),
    )
    out = examples.copy()
    out["dataset_split"] = pd.Categorical(dataset_split, categories=list(DATASET_SPLITS))
    return out


def check_split_integrity(examples: pd.DataFrame) -> SplitIntegrityReport:
    """Verify preservation of the official test split and absence of query leakage.

    Requires ``query_id``, ``official_split``, ``dataset_split``,
    ``product_locale`` and ``query_normalized`` columns.

    Raises:
        SplitLeakageError: If any rule is violated (the report is in the message).
    """
    split = examples["dataset_split"].astype(str)
    official = examples["official_split"].astype(str)
    used = examples.loc[split.ne(EXCLUDED)]
    splits_per_query = used.groupby("query_id", observed=True)["dataset_split"].nunique()
    groups = query_group_key(used["product_locale"], used["query_normalized"])
    splits_per_group = used["dataset_split"].astype(str).groupby(groups).nunique()

    report = SplitIntegrityReport(
        queries_in_multiple_splits=int((splits_per_query > 1).sum()),
        official_test_rows_not_test=int((official.eq(TEST) & split.ne(TEST)).sum()),
        test_rows_not_official_test=int((split.eq(TEST) & official.ne(TEST)).sum()),
        excluded_rows_from_official_test=int((split.eq(EXCLUDED) & official.eq(TEST)).sum()),
        query_groups_in_multiple_splits=int((splits_per_group > 1).sum()),
    )
    failures = {k: v for k, v in report.as_dict().items() if v}
    if failures:
        raise SplitLeakageError(f"Split integrity violated: {failures}")
    return report
