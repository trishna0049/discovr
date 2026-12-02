"""Attribute extraction (colour, RAM/storage, sizes, model identifiers)."""

from __future__ import annotations

import re
from dataclasses import replace

import pytest

from src.query.attributes import AttributeExtractor
from src.query.evaluation_cases import ATTRIBUTE_CASES
from src.query.normalize import normalise_query
from src.utils.config import AppConfig

LANG = {"us": "en", "es": "es", "jp": "ja"}


@pytest.fixture
def extractor(config: AppConfig) -> AttributeExtractor:
    return AttributeExtractor(config.query.attributes)


def _cases():
    for case in ATTRIBUTE_CASES:
        marks = (
            [pytest.mark.xfail(strict=True, reason="documented limitation: colour word in a name")]
            if case.known_limitation
            else []
        )
        yield pytest.param(case, id=case.query, marks=marks)


@pytest.mark.parametrize("case", list(_cases()))
def test_controlled_attribute_cases(extractor: AttributeExtractor, case) -> None:
    found = extractor.extract(normalise_query(case.query), LANG[case.locale])
    assert {(a.name, a.value) for a in found} == set(case.expected)


def test_ram_and_storage_are_not_confused(extractor: AttributeExtractor) -> None:
    found = {a.value: (a.name, a.evidence) for a in extractor.extract("16gb ram 512gb ssd", "en")}
    assert found == {"16gb": ("ram", "cue:ram"), "512gb": ("storage", "cue:ssd")}


def test_ambiguous_memory_size_is_not_guessed(extractor: AttributeExtractor) -> None:
    (only,) = extractor.extract("8gb", "en")
    assert (only.name, only.evidence) == ("capacity", "no_ram_or_storage_cue")


def test_exact_values_and_units_are_preserved(extractor: AttributeExtractor) -> None:
    (storage,) = extractor.extract("1 tb drive", "en")
    assert (storage.value, storage.normalized_value, storage.unit) == ("1tb", "1 TB", "TB")
    (size,) = extractor.extract("15.6-inch sleeve", "en")
    assert (size.value, size.normalized_value) == ("15.6-inch", "15.6 inch")


def test_colour_matching_is_token_bounded_and_language_specific(
    extractor: AttributeExtractor,
) -> None:
    assert extractor.extract("blackout curtains", "en") == []  # no substring match
    assert [a.normalized_value for a in extractor.extract("funda negra", "es")] == ["black"]
    assert extractor.extract("funda negra", "en") == []  # Spanish word not in English dictionary
    assert extractor.extract("ブラック", "und") == []  # no dictionary for unknown language


def test_quantities_are_not_model_identifiers(extractor: AttributeExtractor) -> None:
    for text in ["4k tv", "1080p camera", "2pack", "3rd gen", "usb3 hub", "mp4 player"]:
        assert not [a for a in extractor.extract(text, "en") if a.name == "model_identifier"], text


def test_disabled_extractors_do_not_run(config: AppConfig) -> None:
    cfg = replace(config.query.attributes, extractors=("colour",))
    found = AttributeExtractor(cfg).extract("black 256gb iphone 16", "en")
    assert {a.name for a in found} == {"colour"}


def test_custom_pattern_extractor(config: AppConfig) -> None:
    cfg = replace(
        config.query.attributes,
        custom_patterns={"pack_size": re.compile(r"(?P<value>\d+)\s?(?:pack|pk)\b")},
    )
    found = [
        a
        for a in AttributeExtractor(cfg).extract("aa batteries 24 pack", "en")
        if a.name == "pack_size"
    ]
    assert [(a.value, a.evidence) for a in found] == [("24", "custom_pattern")]
