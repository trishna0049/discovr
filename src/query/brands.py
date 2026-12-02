"""Brand extraction against the catalogue-derived brand vocabulary.

* Matching is on whole tokens (``hp`` never matches inside ``chp``), case-
  insensitive (the query is normalised), multi-word aware (``under armour``)
  and leftmost-longest, so overlaps resolve deterministically.
* A brand preceded by a compatibility cue (``for``, ``compatible with``,
  ``para``) or followed by a compatibility suffix (Japanese ``用``) has the role
  ``compatibility``: "case for samsung" mentions Samsung, but the wanted product
  is not a Samsung product. The primary ``brand`` is the first ``product``-role
  mention.
* Only brands accepted by :mod:`src.query.vocabulary` can match, so brand-like
  words that the catalogue and training data do not support are ignored.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

from src.query.matching import PhraseIndex
from src.query.schema import BrandMention
from src.query.vocabulary import BrandEntry


class BrandExtractor:
    """Reusable brand matcher for one locale."""

    def __init__(
        self,
        entries: Mapping[str, BrandEntry],
        *,
        compatibility_cues: Iterable[str] = (),
        compatibility_suffixes: Iterable[str] = (),
        max_tokens: int = 6,
    ) -> None:
        self._index: PhraseIndex[BrandEntry] = PhraseIndex(dict(entries), max_tokens)
        self._cues: PhraseIndex[bool] = PhraseIndex(dict.fromkeys(compatibility_cues, True))
        self._suffixes = frozenset(compatibility_suffixes)
        self.protected_tokens = frozenset(t for s in entries for t in s.split())

    def __len__(self) -> int:
        return len(self._index)

    def extract(
        self, tokens: Sequence[str], blocked: Iterable[int] = ()
    ) -> tuple[list[BrandMention], set[int]]:
        """Return brand mentions (in query order) and the token positions they cover."""
        cue_ends = {m.end for m in self._cues.find(tokens)}
        mentions: list[BrandMention] = []
        covered: set[int] = set()
        seen: set[tuple[str, str]] = set()
        for match in self._index.find(tokens, blocked):
            entry = match.value
            next_token = tokens[match.end] if match.end < len(tokens) else None
            role = (
                "compatibility"
                if match.start in cue_ends or next_token in self._suffixes
                else "product"
            )
            covered.update(range(match.start, match.end))
            if (entry.key, role) in seen:
                continue
            seen.add((entry.key, role))
            mentions.append(
                BrandMention(
                    brand=entry.display,
                    brand_key=entry.key,
                    matched_text=match.phrase,
                    role=role,
                    catalogue_products=entry.products,
                    query_support=(
                        round(entry.query_support, 4) if entry.query_support is not None else None
                    ),
                )
            )
        return mentions, covered
