"""Category-intent extraction against the Amazon metadata category tree.

The ESCI product catalogue has no category field (verified in Phase 1), so the
only category source is the Amazon Reviews 2023 *Electronics* metadata, which is
US/English. Locales without a category vocabulary return no category — nothing
is translated or invented.

Matching is token-bounded and leftmost-longest over phrases derived from node
names (plus configured synonyms). Tokens used by a brand are skipped.

Evidence and confidence (each mention carries both):

==========================  ==========  ==========================================
evidence                    confidence  meaning
==========================  ==========  ==========================================
``multiword_phrase``        0.90        a multi-word category phrase ("monitor arm")
``synonym``                 0.80        a configured synonym ("earbuds")
``single_word_head``        0.70        one word in head position ("gaming laptop")
``... + _modifier``         halved      followed by another content word, i.e. used
                                        as a modifier inside a longer product
                                        phrase ("**memory** foam pillow", "**laptop**
                                        bag")
==========================  ==========  ==========================================

Tokens that do not count as a following *content word*: function words
("for", "with"...), generic terms, numbers/codes, and tokens already explained
as attributes, brands or prices ("laptop 16gb", "headphones wireless").

Primary category: matches after a compatibility cue ("for", "compatible with",
"para") describe what the product is *for* ("adapter for laptop") and get the
role ``compatibility``. The primary category is the last ``product`` mention
with confidence >= ``min_confidence``. Category is a *soft* signal: it is
exposed as a ranking hint, never as a mandatory filter.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

from src.query.matching import PhraseIndex
from src.query.schema import CategoryMention
from src.query.vocabulary import CategoryEntry

CONFIDENCE = {"multiword_phrase": 0.9, "synonym": 0.8, "single_word_head": 0.7}
MODIFIER_FACTOR = 0.5


class CategoryExtractor:
    """Reusable category matcher for one locale."""

    def __init__(
        self,
        entries: Mapping[str, CategoryEntry],
        max_tokens: int = 5,
        compatibility_cues: Iterable[str] = (),
        function_words: Iterable[str] = (),
        generic_terms: Iterable[str] = (),
    ) -> None:
        self._index: PhraseIndex[CategoryEntry] = PhraseIndex(dict(entries), max_tokens)
        self._cues: PhraseIndex[bool] = PhraseIndex(dict.fromkeys(compatibility_cues, True))
        self._non_content = frozenset(function_words) | frozenset(generic_terms)

    def __len__(self) -> int:
        return len(self._index)

    def extract(
        self,
        tokens: Sequence[str],
        blocked: Iterable[int] = (),
        neutral: Iterable[int] = (),
    ) -> list[CategoryMention]:
        """Return category mentions in query order with confidence and evidence.

        Args:
            tokens: Normalised query tokens.
            blocked: Positions that may not be part of a category (brands, price).
            neutral: Positions explained by other extractors (attributes, brands,
                price); they never make a preceding category word a modifier.
        """
        cues = self._cues.find(tokens)
        first_cue = min((m.start for m in cues), default=len(tokens))
        cue_positions = {i for m in cues for i in range(m.start, m.end)}
        neutral_set = set(neutral) | cue_positions
        mentions: list[CategoryMention] = []
        for match in self._index.find(tokens, set(blocked) | cue_positions):
            if match.value.via_synonym:
                evidence = "synonym"
            elif match.end - match.start > 1:
                evidence = "multiword_phrase"
            else:
                evidence = "single_word_head"
            confidence = CONFIDENCE[evidence]
            nxt = match.end
            if nxt < len(tokens) and self._is_content(tokens[nxt], nxt, neutral_set):
                evidence += "_modifier"
                confidence *= MODIFIER_FACTOR
            mentions.append(
                CategoryMention(
                    category=match.value.name,
                    category_path=match.value.path,
                    matched_phrase=match.phrase,
                    via_synonym=match.value.via_synonym,
                    role="compatibility" if match.start > first_cue else "product",
                    confidence=round(confidence, 3),
                    evidence=evidence,
                )
            )
        return mentions

    def _is_content(self, token: str, position: int, neutral: set[int]) -> bool:
        """A following word that makes the category word a modifier."""
        if position in neutral or token in self._non_content:
            return False
        return token.isalpha()


def primary_category(
    mentions: Sequence[CategoryMention], min_confidence: float = 0.0
) -> CategoryMention | None:
    """The last confident product-role mention (``None`` if there is none)."""
    eligible = [m for m in mentions if m.role == "product" and m.confidence >= min_confidence]
    return eligible[-1] if eligible else None
