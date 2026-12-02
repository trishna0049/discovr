"""Text cleaning and normalisation for product and query fields.

Two levels of normalisation are kept deliberately separate:

* :func:`clean_text` produces *display-quality* text: HTML tags and entities
  removed, invisible characters dropped, whitespace tidied, Unicode in NFC form.
  Case, accents and language are preserved.
* :func:`normalize_for_search` produces a *matching key*: NFKC-folded (e.g.
  full-width Japanese ASCII becomes ASCII) and case-folded. It is used for
  normalised queries and brand keys, never as a replacement for display text.

Raw-data note: a small number of raw ESCI strings contain U+FFFD replacement
characters, i.e. bytes that were already lost upstream. They cannot be
recovered and are intentionally left untouched.
"""

from __future__ import annotations

import html
import math
import re
import unicodedata
from collections.abc import Iterable
from typing import Any

import pandas as pd

# Tags that represent a line break or block boundary become newlines.
_BREAK_TAG_RE = re.compile(r"<\s*/?\s*(?:br|p|div|li|ul|ol|tr|h[1-6])\b[^<>]*>", re.IGNORECASE)
# Any other tag-like markup (must start with a letter, "/" or "!" to avoid
# stripping comparisons such as "size < 5 >").
_TAG_RE = re.compile(r"<\s*[a-zA-Z/!][^<>]*>")
_INVISIBLE_RE = re.compile("[\u200b\u200c\u200d\u2060\ufeff\u00ad]")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HSPACE_RE = re.compile(r"[ \t\u00a0\u2000-\u200a\u202f\u205f\u3000]+")
_WS_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"\w+")


def is_missing(value: Any) -> bool:
    """Return ``True`` for ``None``, float NaN and pandas ``NA``."""
    if value is None:
        return True
    if isinstance(value, float):
        return math.isnan(value)
    return value is pd.NA


def clean_text(value: Any, *, keep_newlines: bool = False) -> str | None:
    """Return display-quality text, or ``None`` if nothing meaningful remains.

    Steps: HTML-unescape, convert block/line-break tags to newlines, strip any
    remaining tags, drop zero-width and control characters, normalise to NFC,
    collapse horizontal whitespace, and drop blank lines.

    Args:
        value: Raw value (``None``/NaN are treated as missing).
        keep_newlines: Keep one line per non-empty line (useful for bullet
            lists); otherwise all whitespace collapses to single spaces.
    """
    if is_missing(value):
        return None
    text = str(value)
    if "&" in text:
        text = html.unescape(text)
    if "<" in text:
        text = _BREAK_TAG_RE.sub("\n", text)
        text = _TAG_RE.sub(" ", text)
    text = _INVISIBLE_RE.sub("", text)
    text = _CONTROL_RE.sub(" ", text)
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    if keep_newlines:
        lines = (_HSPACE_RE.sub(" ", line).strip() for line in text.split("\n"))
        text = "\n".join(line for line in lines if line)
    else:
        text = _WS_RE.sub(" ", text).strip()
    return text or None


def normalize_for_search(value: Any) -> str | None:
    """Return an NFKC-folded, case-folded, whitespace-collapsed matching key."""
    text = clean_text(value)
    if text is None:
        return None
    text = unicodedata.normalize("NFKC", text).casefold()
    return _WS_RE.sub(" ", text).strip() or None


def normalize_brand(
    value: Any, placeholders: frozenset[str]
) -> tuple[str | None, str | None, bool]:
    """Clean a brand value and detect "no brand" placeholders.

    Args:
        value: Raw brand string.
        placeholders: Normalised (NFKC + casefold) values meaning "unknown brand".

    Returns:
        ``(display, key, is_placeholder)`` where ``display`` is the cleaned brand
        as written, ``key`` is the normalised brand (``None`` for placeholders or
        missing values) and ``is_placeholder`` flags values such as "Generic".
    """
    display = clean_text(value)
    key = normalize_for_search(display)
    if key is None:
        return None, None, False
    if key in placeholders:
        return display, None, True
    return display, key, False


def clean_text_list(values: Any) -> list[str]:
    """Clean every element of a list-like value, dropping empty results."""
    if is_missing(values):
        return []
    cleaned = (clean_text(v) for v in values)
    return [v for v in cleaned if v]


def tokenize(value: Any) -> set[str]:
    """Return the set of normalised word tokens in ``value`` (for overlap checks)."""
    key = normalize_for_search(value)
    return set(_TOKEN_RE.findall(key)) if key else set()


def token_jaccard(left: Any, right: Any) -> float:
    """Jaccard similarity of the normalised token sets of two strings."""
    a, b = tokenize(left), tokenize(right)
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


def build_searchable_text(parts: Iterable[str | None], max_chars: int) -> str | None:
    """Join non-empty fields with ``" | "`` into one retrieval text field.

    Newlines inside parts are flattened to spaces. If the result exceeds
    ``max_chars`` it is cut at the last word boundary before the limit.
    """
    pieces = [_WS_RE.sub(" ", p).strip() for p in parts if p]
    text = " | ".join(p for p in pieces if p)
    if not text:
        return None
    if len(text) > max_chars:
        cut = text[:max_chars]
        space = cut.rfind(" ")
        text = (cut[:space] if space > max_chars // 2 else cut).rstrip(" |")
    return text
