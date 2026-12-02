"""Token-sequence phrase matching (brands, categories, colours).

Phrases are stored as tuples of tokens, so a phrase only matches on token
boundaries: ``"hp"`` cannot match inside ``"hpa"`` or ``"chp"``. Matching is
leftmost-longest and non-overlapping, which makes overlaps deterministic:
``"under armour shoes"`` yields ``under armour`` rather than ``under``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from src.query.tokenize import token_texts


@dataclass(frozen=True)
class PhraseMatch[V]:
    """A phrase found at token positions ``[start, end)``."""

    start: int
    end: int
    phrase: str
    value: V


class PhraseIndex[V]:
    """Dictionary of token-tuple phrases with leftmost-longest matching."""

    def __init__(self, phrases: Mapping[str, V], max_tokens: int = 6) -> None:
        self._index: dict[tuple[str, ...], tuple[str, V]] = {}
        for phrase, value in phrases.items():
            key = token_texts(phrase)
            if key and len(key) <= max_tokens:
                self._index.setdefault(key, (" ".join(key), value))
        self.max_tokens = max((len(k) for k in self._index), default=0)

    def __len__(self) -> int:
        return len(self._index)

    def __contains__(self, phrase: object) -> bool:
        return isinstance(phrase, str) and token_texts(phrase) in self._index

    def get(self, phrase: str) -> V | None:
        """Return the value stored for ``phrase`` (exact token match) or ``None``."""
        hit = self._index.get(token_texts(phrase))
        return hit[1] if hit else None

    def find(self, tokens: Sequence[str], blocked: Iterable[int] = ()) -> list[PhraseMatch[V]]:
        """Find non-overlapping phrases, skipping matches that touch ``blocked`` positions."""
        blocked_set = set(blocked)
        matches: list[PhraseMatch[V]] = []
        i = 0
        while i < len(tokens):
            found: PhraseMatch[V] | None = None
            for length in range(min(self.max_tokens, len(tokens) - i), 0, -1):
                span = range(i, i + length)
                if blocked_set.intersection(span):
                    continue
                hit = self._index.get(tuple(tokens[i : i + length]))
                if hit is not None:
                    found = PhraseMatch(i, i + length, hit[0], hit[1])
                    break
            if found is None:
                i += 1
            else:
                matches.append(found)
                i = found.end
        return matches
