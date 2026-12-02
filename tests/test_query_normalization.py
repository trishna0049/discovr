"""Query normalisation, tokenisation and language resolution."""

from __future__ import annotations

import pytest

from src.data.text import normalize_for_search
from src.query.evaluation_cases import NORMALISATION_CASES
from src.query.language import SOURCE_DEFAULT, SOURCE_LOCALE, SOURCE_SCRIPT, resolve_language
from src.query.normalize import normalisation_steps, normalise_query
from src.query.tokenize import HAN, HIRAGANA, KATAKANA, LATIN, token_texts, tokenize

LOCALES = {"us": "en", "es": "es", "jp": "ja"}


@pytest.mark.parametrize("case", NORMALISATION_CASES, ids=lambda c: repr(c.query))
def test_controlled_normalisation_cases(case) -> None:
    assert normalise_query(case.query) == case.expected


@pytest.mark.parametrize("query", ["", "   ", "\t\n", "​"])
def test_empty_and_whitespace_queries_normalise_to_empty(query: str) -> None:
    assert normalise_query(query) == ""


def test_normalisation_matches_phase1_function() -> None:
    for query in ["Ｓｏｎｙ  WH-1000XM4", "bowers &amp; wilkins", "Zapatos Niño", "ﾊﾞﾀｰｹｰｽ"]:
        assert normalise_query(query) == normalize_for_search(query)


def test_meaningful_punctuation_numbers_and_accents_are_kept() -> None:
    assert normalise_query("Levi's 501® jeans") == "levi's 501® jeans"
    assert normalise_query('15.6" Laptop $499.99') == '15.6" laptop $499.99'
    assert normalise_query("Cañón ACCIÓN") == "cañón acción"  # accents preserved, not stripped


def test_japanese_is_preserved() -> None:
    assert (
        normalise_query("ソニー　ヘッドホン") == "ソニー ヘッドホン"
    )  # ideographic space collapsed
    assert normalise_query("鬼滅の刃") == "鬼滅の刃"


def test_normalisation_steps_are_recorded() -> None:
    assert "html" in normalisation_steps("a &amp; b")
    assert "unicode_nfkc" in normalisation_steps("ｆｉｔｂｉｔ")
    assert "case_folding" in normalisation_steps("Apple")
    assert "whitespace" in normalisation_steps("  apple  ")
    assert "invisible" in normalisation_steps("​apple")
    assert normalisation_steps("apple") == []


def test_tokenize_splits_scripts_and_keeps_joined_words() -> None:
    tokens = tokenize("iphone8用ケース wh-1000xm4 levi's ひらがな")
    assert [(t.text, t.script) for t in tokens] == [
        ("iphone8", LATIN),
        ("用", HAN),
        ("ケース", KATAKANA),
        ("wh-1000xm4", LATIN),
        ("levi's", LATIN),
        ("ひらがな", HIRAGANA),
    ]
    text = "apple iphone"
    for token in tokenize(text):
        assert text[token.start : token.end] == token.text


def test_tokenize_handles_accents_and_prolonged_sound_mark() -> None:
    assert token_texts("niño pequeño") == ("niño", "pequeño")
    assert token_texts("コーヒー") == ("コーヒー",)


@pytest.mark.parametrize(
    ("text", "locale", "expected"),
    [
        ("running shoes", "us", ("en", SOURCE_LOCALE, True)),
        ("zapatillas", "es", ("es", SOURCE_LOCALE, True)),
        ("ソニー ヘッドホン", "jp", ("ja", SOURCE_LOCALE, True)),
        ("ssd", "jp", ("ja", SOURCE_LOCALE, False)),  # latin-only text in jp: not confident
        ("ソニー", "us", ("en", SOURCE_LOCALE, False)),  # script contradicts locale
        ("ソニー", None, ("ja", SOURCE_SCRIPT, True)),
        ("zapatillas", None, ("und", SOURCE_DEFAULT, False)),  # en vs es is not guessed
        ("", "us", ("en", SOURCE_LOCALE, False)),
    ],
)
def test_resolve_language(text: str, locale: str | None, expected: tuple[str, str, bool]) -> None:
    result = resolve_language(text, locale, LOCALES, "und")
    assert (result.language, result.source, result.confident) == expected
