"""BM25 term analysis for products and queries (one function for both sides).

Built on Phase 2: text is normalised with :func:`src.query.normalize.normalise_query`
(HTML, NFKC width folding, case folding — accents kept, nothing translated) and split
with the script-aware :func:`src.query.tokenize.tokenize`.

Terms per token (``query.tokenization`` / ``retrieval.tokenization``):

* **Latin / digits** (English, Spanish, codes): the token itself (``wh-1000xm4``,
  ``levi's``, ``15.6``, ``niño``). With ``split_compounds`` a joined token also adds its
  compact form and parts (``wh1000xm4``, ``wh``, ``1000xm4``) so ``WH1000XM4`` and
  ``WH-1000XM4`` match. With ``split_alphanumeric`` letter/digit runs are added
  (``rtx4070`` → ``rtx``, ``4070``; ``iphone16`` → ``iphone``, ``16``), so the query
  ``iphone 16`` and the title ``iPhone16`` share terms. Derived terms are added once per
  token (no duplicate inflation). Decimal numbers (``15.6``) are kept whole.
* **Japanese** (kana / kanji runs): the whole run, plus — in ``runs+bigrams`` mode —
  overlapping character bigrams (the Lucene ``CJKAnalyzer`` approach). This is a
  dependency-free baseline, **not** linguistic segmentation: ``ソニーテレビ`` yields the
  bigrams ``ソニ ニー ーテ テレ レビ``, which overlap ``ソニー`` / ``テレビ`` but also
  produce meaningless pairs.
* Tokens shorter than ``min_token_length`` are dropped unless they are all digits;
  punctuation never forms a token.
"""

from __future__ import annotations

import re

from src.query.normalize import normalise_query
from src.query.tokenize import HAN, HIRAGANA, KATAKANA, tokenize
from src.utils.config import RetrievalTokenizationConfig

TOKENIZER_VERSION = "1"

_JOINERS_RE = re.compile(r"['\u2019.&+\-]+")
_ALNUM_RUN_RE = re.compile(r"[^\W\d_]+|\d+")
_DECIMAL_RE = re.compile(r"\d+(?:[.,]\d+)+")
_CJK_SCRIPTS = frozenset({KATAKANA, HIRAGANA, HAN})


def analyze(text: str | None, config: RetrievalTokenizationConfig) -> list[str]:
    """Return the BM25 terms of ``text`` in order (repeats kept for term frequency)."""
    if not text:
        return []
    normalised = normalise_query(text)
    terms: list[str] = []
    for token in tokenize(normalised):
        if token.script in _CJK_SCRIPTS:
            terms.extend(_cjk_terms(token.text, config))
            continue
        word = token.text
        if not _keep(word, config):
            continue
        terms.append(word)
        derived: dict[str, None] = {}
        if _DECIMAL_RE.fullmatch(word):  # "15.6" stays a number (no "156", "15", "6")
            continue
        if config.split_compounds and _JOINERS_RE.search(word):
            derived.setdefault(_JOINERS_RE.sub("", word), None)
            for part in _JOINERS_RE.split(word):
                derived.setdefault(part, None)
        if config.split_alphanumeric:
            for piece in [word, *derived]:
                runs = _ALNUM_RUN_RE.findall(piece)
                if len(runs) > 1:
                    for run in runs:
                        derived.setdefault(run, None)
        terms.extend(t for t in derived if t != word and _keep(t, config))
    return terms


def _keep(term: str, config: RetrievalTokenizationConfig) -> bool:
    return bool(term) and (len(term) >= config.min_token_length or term.isdigit())


def _cjk_terms(run: str, config: RetrievalTokenizationConfig) -> list[str]:
    terms = [run]
    if config.japanese_mode == "runs+bigrams" and len(run) > 2:
        terms.extend(run[i : i + 2] for i in range(len(run) - 1))
    return terms


def tokenizer_signature(config: RetrievalTokenizationConfig) -> dict[str, object]:
    """Everything that changes index terms (stored in the index manifest)."""
    return {
        "tokenizer_version": TOKENIZER_VERSION,
        "min_token_length": config.min_token_length,
        "split_compounds": config.split_compounds,
        "split_alphanumeric": config.split_alphanumeric,
        "japanese_mode": config.japanese_mode,
    }
