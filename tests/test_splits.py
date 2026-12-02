"""Query-level split integrity: no leakage, official test preserved, determinism."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.esci import clean_examples
from src.data.splits import (
    EXCLUDED,
    REASON_MIXED_OFFICIAL_SPLIT,
    REASON_TEXT_MATCHES_TEST,
    TEST,
    TRAIN,
    VALIDATION,
    SplitLeakageError,
    apply_query_splits,
    assign_query_splits,
    build_query_table,
    check_split_integrity,
)

GAINS = {"E": 1.0, "S": 0.1, "C": 0.01, "I": 0.0}
COLUMNS = [
    "example_id",
    "query",
    "query_id",
    "product_id",
    "product_locale",
    "esci_label",
    "small_version",
    "large_version",
    "split",
]


def _make_examples() -> pd.DataFrame:
    """Hand-built examples covering the edge cases observed in the real data."""
    rows: list[tuple] = []
    eid = 0

    def add(query: str, qid: int, locale: str, split: str, n: int = 4, small: int = 0) -> None:
        nonlocal eid
        for i in range(n):
            rows.append((eid, query, qid, f"P{eid}", locale, "ESCI"[i % 4], small, 1, split))
            eid += 1

    # 40 ordinary train queries and 10 test queries across two locales.
    for qid in range(40):
        add(f"train query {qid}", qid, "us" if qid % 2 else "jp", "train", small=qid % 3 == 0)
    for qid in range(40, 50):
        add(f"test query {qid}", qid, "us", "test")
    # A query_id with rows in both official splits (like real query 79706).
    add("piano", 60, "us", "test", n=5)
    add("piano", 60, "us", "train", n=2)
    # A train query whose text equals a test query after width/case folding.
    add("ＴＥＳＴ query 41", 61, "us", "train")
    # Two train query_ids with the same normalised text must share a split.
    add("ｆｉｔｂｉｔ", 70, "jp", "train")
    add("fitbit", 71, "jp", "train")
    return pd.DataFrame(rows, columns=COLUMNS)


@pytest.fixture
def split_examples() -> tuple[pd.DataFrame, pd.DataFrame]:
    examples, _ = clean_examples(_make_examples(), GAINS)
    query_splits = assign_query_splits(build_query_table(examples), 0.25, seed=42)
    return apply_query_splits(examples, query_splits), query_splits


def test_official_test_split_is_preserved_exactly(split_examples) -> None:
    examples, _ = split_examples
    official_test = examples["official_split"].astype(str) == TEST
    assert (examples.loc[official_test, "dataset_split"] == TEST).all()
    assert (examples.loc[~official_test, "dataset_split"] != TEST).all()


def test_no_query_spans_multiple_splits(split_examples) -> None:
    examples, _ = split_examples
    used = examples[examples["dataset_split"] != EXCLUDED]
    assert (used.groupby("query_id", observed=True)["dataset_split"].nunique() == 1).all()


def test_no_product_of_a_query_leaks_into_another_split(split_examples) -> None:
    examples, _ = split_examples
    used = examples[examples["dataset_split"] != EXCLUDED]
    by_split = {
        s: set(used.loc[used["dataset_split"] == s, "query_id"]) for s in (TRAIN, VALIDATION, TEST)
    }
    assert not by_split[TRAIN] & by_split[VALIDATION]
    assert not by_split[TRAIN] & by_split[TEST]
    assert not by_split[VALIDATION] & by_split[TEST]


def test_mixed_official_split_query_train_rows_are_excluded(split_examples) -> None:
    examples, query_splits = split_examples
    piano = examples[examples["query_id"] == 60]
    assert sorted(piano["dataset_split"].astype(str).value_counts().items()) == [
        (EXCLUDED, 2),
        (TEST, 5),
    ]
    row = query_splits.set_index("query_id").loc[60]
    assert row["exclusion_reason"] == REASON_MIXED_OFFICIAL_SPLIT


def test_near_duplicate_of_test_query_is_excluded(split_examples) -> None:
    examples, query_splits = split_examples
    assert (examples.loc[examples["query_id"] == 61, "dataset_split"] == EXCLUDED).all()
    assert (
        query_splits.set_index("query_id").loc[61, "exclusion_reason"] == REASON_TEXT_MATCHES_TEST
    )


def test_same_normalized_text_shares_a_split(split_examples) -> None:
    _, query_splits = split_examples
    q = query_splits.set_index("query_id")
    assert q.loc[70, "query_group"] == q.loc[71, "query_group"] == "jp|fitbit"
    assert q.loc[70, "dataset_split"] == q.loc[71, "dataset_split"]


def test_validation_drawn_only_from_official_train(split_examples) -> None:
    _, query_splits = split_examples
    val = query_splits[query_splits["dataset_split"] == VALIDATION]
    assert len(val) > 0
    assert (val["official_split"] == TRAIN).all()


def test_every_row_is_accounted_for(split_examples) -> None:
    examples, _ = split_examples
    assert len(examples) == len(_make_examples())
    assert examples["dataset_split"].notna().all()


def test_assignment_is_deterministic_for_a_seed() -> None:
    examples, _ = clean_examples(_make_examples(), GAINS)
    table = build_query_table(examples)
    first = assign_query_splits(table, 0.25, seed=7)["dataset_split"].tolist()
    again = assign_query_splits(table, 0.25, seed=7)["dataset_split"].tolist()
    assert first == again


def test_integrity_check_passes_on_valid_assignment(split_examples) -> None:
    examples, _ = split_examples
    report = check_split_integrity(examples)
    assert all(v == 0 for v in report.as_dict().values())


def test_integrity_check_detects_query_leakage(split_examples) -> None:
    examples, _ = split_examples
    leaked = examples.copy()
    train_query = leaked.loc[leaked["dataset_split"] == TRAIN, "query_id"].iloc[0]
    idx = leaked.index[leaked["query_id"] == train_query][0]
    leaked["dataset_split"] = leaked["dataset_split"].astype(str)
    leaked.loc[idx, "dataset_split"] = VALIDATION
    with pytest.raises(SplitLeakageError, match="queries_in_multiple_splits"):
        check_split_integrity(leaked)


def test_integrity_check_detects_test_rows_moved_to_train(split_examples) -> None:
    examples, _ = split_examples
    broken = examples.copy()
    broken["dataset_split"] = broken["dataset_split"].astype(str)
    broken.loc[broken["official_split"].astype(str) == TEST, "dataset_split"] = TRAIN
    with pytest.raises(SplitLeakageError, match="official_test_rows_not_test"):
        check_split_integrity(broken)


def test_invalid_validation_fraction_raises() -> None:
    examples, _ = clean_examples(_make_examples(), GAINS)
    with pytest.raises(ValueError):
        assign_query_splits(build_query_table(examples), 1.0, seed=1)
