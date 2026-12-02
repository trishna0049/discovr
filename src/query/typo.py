"""Conservative, explainable typo correction against a catalogue-derived vocabulary.

Eligibility — a token is only considered if it is purely alphabetic in the
language's alphabet (numbers and model codes such as ``x100f`` are never
touched), has at least ``min_token_length`` characters, and is not *known*:

* not frequent in the locale's product-title vocabulary (``known_word_min_count``);
* not a protected term (every catalogue brand name, model series, colour words);
* not the plural of a known word (``sharpies`` / ``sharpie``);
* not a known word in another supported Latin-script catalogue (Spanish words
  typed into US queries).

Proposal — the closest frequent vocabulary word (``candidate_min_count``) within
``max_edit_distance`` edits (optimal string alignment: insert, delete,
substitute, swap adjacent letters). ``similarity = 1 - distance / max(len)``.

Decision — the proposal is *applied* only if every check passes; otherwise the
corrector abstains and the reason is recorded:

* ``below_min_similarity``: similarity < ``min_similarity``;
* ``ambiguous``: **confidence margin** — other candidates whose similarity is
  within ``similarity_margin`` of the best one are competitors (singular/plural
  forms of the best word are not competitors), and the best
  candidate must hold at least ``min_confidence`` of best + runner-up frequency
  (``confidence = f_best / (f_best + f_runner_up)``);
* ``target_looks_misspelled``: the proposed word is itself one edit away from a
  word ``misspelled_target_ratio`` times more frequent (catalogue titles contain
  frequent misspellings such as ``vaccum`` for ``vacuum``).

Every proposal — applied or not — is returned with its scores, so callers can
record it; only applied corrections may change the retrieval query.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from rapidfuzz import process
from rapidfuzz.distance import OSA

from src.query.schema import Correction, TypoProposal
from src.utils.config import TypoConfig

_ALPHABETS: dict[str, re.Pattern[str]] = {
    "en": re.compile(r"[a-z]+"),
    "es": re.compile(r"[a-záéíóúüñ]+"),
}

APPLIED = "applied"
BELOW_MIN_SIMILARITY = "below_min_similarity"
AMBIGUOUS = "ambiguous"
TARGET_LOOKS_MISSPELLED = "target_looks_misspelled"


def _inflections(token: str) -> set[str]:
    """Singular forms of ``token`` (a plural of a known word is not a typo).

    Only the plural -> singular direction is used: adding an "s" would make
    "wireles" look like the singular of "wireless" and block a genuine fix.
    """
    variants: set[str] = set()
    if token.endswith("ies"):
        variants.add(token[:-3] + "y")
    if token.endswith("es"):
        variants.add(token[:-2])
    if token.endswith("s"):
        variants.add(token[:-1])
    return variants


@dataclass(frozen=True)
class TypoDecision:
    """A proposal and whether it was applied (``correction`` is set only if applied)."""

    proposal: TypoProposal
    correction: Correction | None


class TypoCorrector:
    """Per-locale typo corrector (deterministic; results are memoised)."""

    def __init__(
        self,
        word_counts: Mapping[str, int],
        config: TypoConfig,
        language: str,
        protected: Iterable[str] = (),
        also_known: Iterable[Mapping[str, int]] = (),
    ) -> None:
        if language not in _ALPHABETS:
            raise ValueError(f"typo correction is not supported for language {language!r}")
        self.config = config
        self.language = language
        self.counts = word_counts
        self.protected = frozenset(protected)
        self._also_known = tuple(also_known)
        self._alphabet = _ALPHABETS[language]
        self._by_length: dict[int, list[str]] = defaultdict(list)
        for word, count in sorted(word_counts.items()):
            if count >= config.candidate_min_count and self._alphabet.fullmatch(word):
                self._by_length[len(word)].append(word)
        self._cache: dict[str, TypoDecision | None] = {}

    @property
    def vocabulary_size(self) -> int:
        """Number of words that can be proposed as corrections."""
        return sum(len(words) for words in self._by_length.values())

    def is_known(self, word: str) -> bool:
        """True if ``word`` is frequent enough in any of the vocabularies."""
        threshold = self.config.known_word_min_count
        return self.counts.get(word, 0) >= threshold or any(
            other.get(word, 0) >= threshold for other in self._also_known
        )

    def is_eligible(self, token: str) -> bool:
        """True if ``token`` may be considered for correction at all."""
        if len(token) < self.config.min_token_length or token in self.protected:
            return False
        if self._alphabet.fullmatch(token) is None or self.is_known(token):
            return False
        return not any(self.is_known(v) for v in _inflections(token))

    def decide(self, token: str) -> TypoDecision | None:
        """Propose a correction for ``token`` and decide whether to apply it.

        Returns ``None`` when the token is ineligible or has no candidate at all.
        """
        if token not in self._cache:
            self._cache[token] = self._decide(token) if self.is_eligible(token) else None
        return self._cache[token]

    def correct(self, token: str) -> Correction | None:
        """The applied correction for ``token``, or ``None`` (abstained / not needed)."""
        decision = self.decide(token)
        return decision.correction if decision else None

    # ------------------------------------------------------------------ #
    def _candidates(self, word: str, max_distance: int) -> list[tuple[int, str]]:
        """(distance, word) for vocabulary words within ``max_distance`` of ``word``."""
        found: list[tuple[int, str]] = []
        for length in range(max(1, len(word) - max_distance), len(word) + max_distance + 1):
            pool = self._by_length.get(length)
            if not pool:
                continue
            matches = process.extract(
                word, pool, scorer=OSA.distance, score_cutoff=max_distance, limit=None
            )
            found += [(int(d), w) for w, d, _ in matches if w != word]
        return found

    def _decide(self, token: str) -> TypoDecision | None:
        cfg = self.config
        found = self._candidates(token, cfg.max_edit_distance)
        if not found:
            return None
        scored = sorted(
            ((1.0 - d / max(len(token), len(w)), self.counts[w], d, w) for d, w in found),
            key=lambda x: (-x[0], -x[1], x[3]),
        )
        best_sim, best_count, best_d, best = scored[0]
        # Singular/plural forms of the best word are the same word, not competitors.
        same_word = _inflections(best) | {w for w in (best + "s", best + "es") if w}
        competitors = [
            s
            for s in scored[1:]
            if s[0] >= best_sim - cfg.similarity_margin
            and s[3] not in same_word
            and best not in _inflections(s[3])
        ]
        runner = max(competitors, key=lambda s: (s[1], s[3]), default=None)
        confidence = best_count / (best_count + runner[1]) if runner else 1.0

        if best_sim < cfg.min_similarity:
            reason = BELOW_MIN_SIMILARITY
        elif confidence < cfg.min_confidence:
            reason = AMBIGUOUS
        elif self._looks_misspelled(best, token, best_count):
            reason = TARGET_LOOKS_MISSPELLED
        else:
            reason = APPLIED
        proposal = TypoProposal(
            original=token,
            candidate=best,
            similarity=round(best_sim, 4),
            edit_distance=best_d,
            candidate_frequency=best_count,
            runner_up=runner[3] if runner else None,
            runner_up_frequency=runner[1] if runner else None,
            confidence=round(confidence, 4),
            decision=reason,
        )
        correction = None
        if reason == APPLIED:
            correction = Correction(
                original=token,
                corrected=best,
                similarity=proposal.similarity,
                edit_distance=best_d,
                candidate_frequency=best_count,
                confidence=proposal.confidence,
            )
        return TypoDecision(proposal, correction)

    def _looks_misspelled(self, candidate: str, token: str, count: int) -> bool:
        """True if ``candidate`` is one edit from a much more frequent *different* word.

        Singular/plural forms of the candidate ("capsule" / "capsules") are the same
        word and never make it look misspelled.
        """
        threshold = self.config.misspelled_target_ratio * count
        same_word = _inflections(candidate) | {candidate + "s", candidate + "es"}
        return any(
            neighbour != token
            and neighbour not in same_word
            and candidate not in _inflections(neighbour)
            and self.counts[neighbour] >= threshold
            for _, neighbour in self._candidates(candidate, 1)
        )
