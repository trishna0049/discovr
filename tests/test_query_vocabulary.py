"""Vocabulary construction rules, serialisation and configuration validation."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from src.query.vocabulary import (
    BrandEntry,
    QueryVocabulary,
    brand_aliases,
    build_categories,
    select_brands,
    validate_brands_with_queries,
    vocabulary_fingerprint,
)
from src.utils.config import AppConfig, ConfigError, load_config
from tests.query_fixtures import fixture_vocabulary


def test_brand_aliases() -> None:
    assert brand_aliases("apple") == ("apple",)
    assert brand_aliases("levi's") == ("levi's",)
    assert brand_aliases("パナソニック(panasonic)") == (
        "パナソニック panasonic",
        "パナソニック",
        "panasonic",
    )
    assert brand_aliases("") == ()


def test_select_brands_rules(config: AppConfig) -> None:
    cfg = replace(config.query.brand, blocklist=frozenset({"blocked"}))
    products = Counter(
        {
            "apple": 500,
            "black": 20,
            "rare": 2,
            "123": 10,
            "x": 50,
            "blocked": 50,
            "under armour": 300,
        }
    )
    display = {k: Counter({k.title(): v}) for k, v in products.items()}
    title_df = Counter({"apple": 20000, "black": 90000})
    accepted, rejected = select_brands(products, display, title_df, cfg)
    assert set(accepted) == {"apple", "under armour"}
    assert rejected["black"].startswith("common_word")  # 20 / 90000 < min ratio
    assert rejected["blocked"] == "blocklist"
    assert "rare" not in accepted  # below min_products
    assert "123" not in accepted and "x" not in accepted  # numeric / too short


def test_global_ratio_rejects_english_words_in_other_locales(config: AppConfig) -> None:
    products = Counter({"you": 5, "sony": 400})
    display = {k: Counter({k: 1}) for k in products}
    local_df = Counter({"you": 10, "sony": 100})  # rare locally (e.g. Japanese titles)
    global_df = Counter({"you": 30000, "sony": 9000})
    accepted, rejected = select_brands(
        products,
        display,
        local_df,
        config.query.brand,
        Counter({"you": 5, "sony": 3000}),
        global_df,
    )
    assert "sony" in accepted and rejected["you"].startswith("common_word")


def test_query_validation_uses_compatibility_evidence(config: AppConfig) -> None:
    # samsung: 2/4 = 0.5 < 0.6 on raw counts, so compatibility evidence is gathered.
    cfg = replace(config.query.brand, validation_min_mentions=2, validation_min_support=0.6)
    accepted = {
        "samsung": BrandEntry("samsung", "Samsung", 100),
        "gap": BrandEntry("gap", "Gap", 100),
    }
    queries = pd.DataFrame(
        {
            "query_id": [1, 2, 3, 4, 5, 6, 7],
            "query_normalized": [
                "samsung tv",
                "samsung galaxy case",
                "samsung s21 case",
                "samsung phone",
                "gap filler",
                "gap jeans",
                "gap foam",
            ],
            "exact_brand_keys": [
                {"samsung"},
                {"otterbox"},
                {"spigen"},
                {"samsung"},
                {"dap"},
                {"gap"},
                {"great stuff"},
            ],
        }
    )
    titles = {
        2: ["otterbox case for samsung galaxy s21"],
        3: ["spigen case for samsung s21"],
        5: ["dap gap filler"],
        7: ["foam sealant"],
    }
    kept, rejected = validate_brands_with_queries(
        accepted, queries, cfg, ("for",), lambda qids: {q: titles.get(q, []) for q in qids}
    )
    assert kept["samsung"].query_supported == 2 and kept["samsung"].compatibility_mentions == 2
    assert kept["samsung"].query_support == 1.0
    assert rejected["gap"].startswith("low_query_support(1/3")


def test_build_categories(tmp_path: Path, config: AppConfig) -> None:
    rows = (
        [["Electronics", "Computers & Accessories", "Laptops"]] * 60
        + [["Electronics", "Headphones, Earbuds & Accessories"]] * 60
        + [["Electronics", "FREE Shipping Offer"]] * 60
        + [["Electronics", "Canon"]] * 60
        + [["Electronics", "Rare Node"]] * 3
    )
    path = tmp_path / "meta.parquet"
    pq.write_table(pa.table({"categories": rows}), path)
    cfg = replace(
        config.query.category, synonyms={"notebook computer": "laptops", "x": "missing node"}
    )
    entries, stats = build_categories(path, cfg, brand_surfaces={"canon"}, batch_size=50)
    assert entries["laptops"].name == "Laptops" and entries["laptop"].name == "Laptops"
    assert entries["laptops"].path == "Electronics > Computers & Accessories > Laptops"
    assert entries["headphones"].name == "Headphones, Earbuds & Accessories"
    assert entries["notebook computer"].via_synonym == "notebook computer"
    assert "canon" not in entries  # brand surfaces are not categories
    assert "rare node" not in entries  # below min_items
    assert not any("shipping" in p for p in entries)  # promotional node excluded
    assert "accessories" not in entries  # generic term
    assert stats["synonyms_skipped_missing_target"] == ["x->missing node"]


def test_vocabulary_round_trip(tmp_path: Path) -> None:
    vocab = fixture_vocabulary()
    path = tmp_path / "vocab.json.gz"
    vocab.save(path)
    assert QueryVocabulary.load(path) == vocab


def test_fingerprint_changes_with_settings(config: AppConfig) -> None:
    changed = replace(
        config, query=replace(config.query, brand=replace(config.query.brand, min_products=9))
    )
    assert vocabulary_fingerprint(config) == vocabulary_fingerprint(config)
    assert vocabulary_fingerprint(config) != vocabulary_fingerprint(changed)


# --------------------------------------------------------------------------- #
# Configuration errors
# --------------------------------------------------------------------------- #
def _broken(config: AppConfig, tmp_path: Path, mutate) -> Path:
    document = yaml.safe_load(config.config_path.read_text(encoding="utf-8"))
    mutate(document["query"])
    path = tmp_path / "broken.yaml"
    path.write_text(yaml.safe_dump(document, allow_unicode=True), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda q: q.update(vocabulary_query_splits=["train", "test"]), "vocabulary_query_splits"),
        (lambda q: q.update(vocabulary_query_splits=["validation"]), "vocabulary_query_splits"),
        (lambda q: q["typo"].update(min_similarity=1.5), "min_similarity"),
        (lambda q: q["typo"].update(min_confidence=0.4), "min_confidence"),
        (lambda q: q["typo"].update(similarity_margin=-0.1), "similarity_margin"),
        (lambda q: q["typo"].update(misspelled_target_ratio=1.0), "misspelled_target_ratio"),
        (lambda q: q["category"].update(min_confidence=2), "min_confidence"),
        (lambda q: q["category"].update(function_words=["for", True]), "function_words"),
        (lambda q: q["attributes"]["non_colour_phrases"].update(fr=["x"]), "non_colour_phrases"),
        (lambda q: q["typo"].update(enabled="maybe"), "enabled"),
        (lambda q: q["brand"].update(min_products=0), "min_products"),
        (lambda q: q["price"]["currency_symbols"].update({"$": "dollar"}), "currency_symbols"),
        (lambda q: q["attributes"].update(extractors=["colour", "smell"]), "extractors"),
        (lambda q: q["attributes"].update(custom_patterns={"bad": "(unclosed"}), "custom_patterns"),
        (lambda q: q["attributes"]["colours"].update(fr={"noir": "black"}), "colours"),
        (lambda q: q["locales"]["us"].update(language="english"), "language"),
        (lambda q: q["category"].update(excluded_node_patterns=["(bad"]), "excluded_node_patterns"),
        (lambda q: q.pop("typo"), "typo"),
    ],
)
def test_invalid_query_configuration_raises(
    config: AppConfig, tmp_path: Path, mutate, message: str
) -> None:
    with pytest.raises(ConfigError, match=message):
        load_config(_broken(config, tmp_path, mutate))


def test_query_configuration_loads(config: AppConfig) -> None:
    q = config.query
    assert q.vocabulary_query_splits == ("train",)
    assert q.locales["us"].typo_correction and not q.locales["es"].typo_correction
    assert not q.locales["jp"].category_extraction
    assert q.vocabulary_cache.is_relative_to(config.paths.models_dir)
    assert q.price.currency_symbols["₹"] == "INR"
    assert q.attributes.colours["ja"]["ブラック"] == "black"
