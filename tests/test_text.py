"""Text cleaning and normalisation."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from src.data.text import (
    build_searchable_text,
    clean_text,
    clean_text_list,
    is_missing,
    normalize_brand,
    normalize_for_search,
    token_jaccard,
)

PLACEHOLDERS = frozenset({"unknown", "generic", "n/a", "ノーブランド品", "ノーブランド"})


@pytest.mark.parametrize("value", [None, float("nan"), pd.NA, "", "   ", "<br>", "\ufeff\u200b"])
def test_missing_or_blank_values_become_none(value: object) -> None:
    assert clean_text(value) is None


def test_is_missing() -> None:
    assert is_missing(None) and is_missing(math.nan) and is_missing(pd.NA)
    assert not is_missing("") and not is_missing(0)


def test_html_tags_are_removed_and_breaks_become_newlines() -> None:
    raw = "Fits normally.<br />Style 11D<p>100% cotton</p><b>Bold</b>"
    assert clean_text(raw, keep_newlines=True) == "Fits normally.\nStyle 11D\n100% cotton\nBold"
    assert clean_text(raw) == "Fits normally. Style 11D 100% cotton Bold"


def test_html_entities_are_unescaped() -> None:
    assert clean_text("Bowers &amp; Wilkins &quot;PX7&quot;") == 'Bowers & Wilkins "PX7"'


def test_comparison_signs_are_not_mistaken_for_tags() -> None:
    assert clean_text("size < 5 and > 2") == "size < 5 and > 2"


def test_invisible_characters_and_nbsp_are_normalised() -> None:
    assert clean_text("\ufeffcondom\u00a0box\u200b  of\t144 ") == "condom box of 144"


def test_keep_newlines_drops_blank_lines() -> None:
    assert clean_text("a\n\n  \n b  c \r\nd", keep_newlines=True) == "a\nb c\nd"


def test_case_and_accents_preserved_in_display_text() -> None:
    assert clean_text("Algodón ORGÁNICO") == "Algodón ORGÁNICO"


def test_replacement_character_is_left_untouched() -> None:
    # Upstream encoding loss cannot be recovered; the character is kept as-is.
    assert clean_text("algod\ufffdn") == "algod\ufffdn"


def test_normalize_for_search_folds_width_and_case() -> None:
    assert normalize_for_search("ｆｉｔｂｉｔ") == "fitbit"
    assert normalize_for_search("iphone８ ケース") == "iphone8 ケース"
    assert normalize_for_search("ﾊﾞﾀｰｹｰｽ") == "バターケース"
    assert normalize_for_search("  Bowers &amp;  Wilkins ") == "bowers & wilkins"
    assert normalize_for_search(None) is None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Nike", ("Nike", "nike", False)),
        ("  Generic ", ("Generic", None, True)),
        ("UNKNOWN", ("UNKNOWN", None, True)),
        ("N/Ａ", ("N/Ａ", None, True)),  # full-width A, matched after NFKC
        ("ﾉｰﾌﾞﾗﾝﾄﾞ", ("ﾉｰﾌﾞﾗﾝﾄﾞ", None, True)),  # half-width katakana
        (None, (None, None, False)),
        ("", (None, None, False)),
    ],
)
def test_normalize_brand(raw: object, expected: tuple[object, object, bool]) -> None:
    assert normalize_brand(raw, PLACEHOLDERS) == expected


def test_clean_text_list_drops_empty_elements() -> None:
    assert clean_text_list(["  a ", "", None, "<br>", "b&amp;c"]) == ["a", "b&c"]
    assert clean_text_list(None) == []


def test_token_jaccard() -> None:
    assert token_jaccard("Apple MacBook Air", "apple macbook air") == 1.0
    assert token_jaccard("a b", "c d") == 0.0
    assert token_jaccard("a b c", "a b d") == pytest.approx(0.5)
    assert token_jaccard(None, None) == 0.0


def test_build_searchable_text_joins_non_empty_parts() -> None:
    text = build_searchable_text(["Title", None, "", "line1\nline2", "desc"], max_chars=100)
    assert text == "Title | line1 line2 | desc"
    assert build_searchable_text([None, ""], max_chars=100) is None


def test_build_searchable_text_truncates_on_word_boundary() -> None:
    text = build_searchable_text(["word " * 50], max_chars=42)
    assert text is not None
    assert len(text) <= 42
    assert not text.endswith(" ")
    assert set(text.split()) == {"word"}
