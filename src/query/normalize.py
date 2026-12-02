"""Query normalisation.

The normalised query is produced by :func:`src.data.text.normalize_for_search`,
the same function that produced ``query_normalized`` in the Phase 1 processed
examples, so normalised queries join exactly with the processed data.

Steps (each recorded when it changes the text):

* ``html``        — HTML entities unescaped (``&amp;`` -> ``&``), stray tags removed;
* ``invisible``   — zero-width / BOM / soft-hyphen characters removed;
* ``unicode_nfkc``— compatibility folding: full-width ASCII -> ASCII
  (full-width ``fitbit`` -> ``fitbit``), half-width katakana -> full-width
  (``ﾊﾞﾀｰｹｰｽ`` -> ``バターケース``). Kanji, kana and accents are kept;
* ``case_folding``— Unicode case folding (no effect on Japanese; Spanish accents
  such as ``á`` and ``ñ`` are preserved);
* ``whitespace``  — leading/trailing whitespace trimmed, runs collapsed.

Punctuation, digits, model numbers (``wh-1000xm4``) and identifiers are kept.
Nothing is translated, stemmed, or stripped of accents.
"""

from __future__ import annotations

import html
import re
import unicodedata

from src.data.text import clean_text, normalize_for_search

_TAG_RE = re.compile(r"<\s*[a-zA-Z/!][^<>]*>")
_INVISIBLE_RE = re.compile("[\u200b\u200c\u200d\u2060\ufeff\u00ad]")
_WS_RE = re.compile(r"\s+")


def normalise_query(text: str) -> str:
    """Return the normalised form of ``text`` (``""`` for empty/blank input)."""
    return normalize_for_search(text) or ""


def normalisation_steps(text: str) -> list[str]:
    """List the normalisation steps that actually changed ``text``."""
    steps: list[str] = []
    if html.unescape(text) != text or _TAG_RE.search(text):
        steps.append("html")
    if _INVISIBLE_RE.search(text):
        steps.append("invisible")
    cleaned = clean_text(text) or ""
    folded = unicodedata.normalize("NFKC", cleaned)
    if folded != cleaned:
        steps.append("unicode_nfkc")
    if folded.casefold() != folded:
        steps.append("case_folding")
    if _WS_RE.sub(" ", text).strip() != text:
        steps.append("whitespace")
    return steps
