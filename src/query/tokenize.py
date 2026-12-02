"""Script-aware tokenisation for English, Spanish and Japanese queries.

Words are runs of Unicode letters/digits, optionally joined by hyphens, straight
or typographic apostrophes, ``.``, ``&`` or ``+`` (so ``wh-1000xm4``, ``levi's``,
``h&m`` and ``15.6`` stay whole). Each word is
then split wherever the writing system changes, because Japanese has no spaces:
``"iphone8ケース"`` becomes ``iphone8`` (latin) + ``ケース`` (katakana).

No dictionary-based Japanese segmentation is attempted: a kanji or kana run is
one token. This keeps the tokeniser dependency-free and predictable.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

LATIN, KATAKANA, HIRAGANA, HAN, OTHER = "latin", "katakana", "hiragana", "han", "other"

_WORD_RE = re.compile(r"[^\W_]+(?:['\u2019.&+\-][^\W_]+)*")


@dataclass(frozen=True)
class Token:
    """A token with its character span in the source text and its script."""

    text: str
    start: int
    end: int
    script: str


def char_script(char: str) -> str:
    """Classify one character by writing system."""
    code = ord(char)
    if 0x30A0 <= code <= 0x30FF or 0x31F0 <= code <= 0x31FF or 0xFF66 <= code <= 0xFF9F:
        return KATAKANA
    if 0x3040 <= code <= 0x309F:
        return HIRAGANA
    if 0x4E00 <= code <= 0x9FFF or 0x3400 <= code <= 0x4DBF or 0xF900 <= code <= 0xFAFF:
        return HAN
    if code == 0x3005:  # 々 iteration mark
        return HAN
    if char.isascii() or unicodedata.category(char)[0] in {"L", "N", "M"}:
        # Latin letters (incl. accents), digits, combining marks, joiners.
        return LATIN if (char.isascii() or "LATIN" in unicodedata.name(char, "")) else OTHER
    return OTHER


def tokenize(text: str) -> list[Token]:
    """Split ``text`` into script-homogeneous word tokens with character offsets."""
    tokens: list[Token] = []
    for match in _WORD_RE.finditer(text):
        word, base = match.group(), match.start()
        if word.isascii():  # fast path: ASCII words are always a single latin token
            tokens.append(Token(word, base, base + len(word), LATIN))
            continue
        run_start, run_script = 0, None
        for i, char in enumerate(word):
            script = char_script(char)
            if char in "'\u2019.&+-" or unicodedata.category(char) == "Mn":
                script = run_script or LATIN  # joiners/marks inherit the current run
            if run_script is None:
                run_script = script
            elif script != run_script:
                tokens.append(Token(word[run_start:i], base + run_start, base + i, run_script))
                run_start, run_script = i, script
        tokens.append(
            Token(word[run_start:], base + run_start, base + len(word), run_script or LATIN)
        )
    return tokens


def token_texts(text: str) -> tuple[str, ...]:
    """Return just the token strings of ``text`` (used to key phrase dictionaries)."""
    return tuple(token.text for token in tokenize(text))


def has_japanese(text: str) -> bool:
    """True if ``text`` contains kana or kanji."""
    return any(char_script(c) in {KATAKANA, HIRAGANA, HAN} for c in text)


def has_kana(text: str) -> bool:
    """True if ``text`` contains hiragana or katakana (decisive for Japanese)."""
    return any(char_script(c) in {KATAKANA, HIRAGANA} for c in text)
