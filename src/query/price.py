"""Price-intent extraction (English, Spanish and Japanese surface forms).

Applied to the *normalised* query (NFKC + case-folded), so a full-width dollar amount
and ``$100`` are handled identically. Every decision is rule-based and recorded:

* ``under/below/less than/menos de``       -> ``<``  (max price)
* ``up to/upto/within/maximum/at most/hasta/máximo`` -> ``<=``
* ``over/above/more than/más de``          -> ``>``  (min price)
* ``at least/minimum/starting at/al menos/mínimo`` -> ``>=``
* ``between A and B / entre A y B``        -> ``between``
* ``from A to B / de A a B``, ``A-B``, ``A to B``, ``A~B`` -> ``between``
  (bare ranges need a currency or a price cue such as "price"/"precio"/"予算")
* Japanese: ``1000円以下/以内/まで`` (<=), ``未満`` (<), ``以上/から`` (>=),
  ``1000円~2000円`` (between); a yen marker is required.

Guards that return *no* filter: a quantity unit after a bare number (``under
5 lbs``), an age context before a bare number (``gifts for men over 50``),
weak operators (``max``, ``min``, ``from``, ``desde``) without a currency
(``air max 90``), ``min > max``, conflicting currencies, unparseable numbers, and
amounts without any operator (``$10 blanket`` describes the product).
Currency is only set when written in the query; nothing is converted.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.query.schema import PriceIntent
from src.query.tokenize import token_texts
from src.utils.config import PriceConfig

_OPS: dict[str, tuple[str, str]] = {  # phrase -> (bound, operator)
    # English
    "under": ("max", "<"),
    "below": ("max", "<"),
    "less than": ("max", "<"),
    "lower than": ("max", "<"),
    "cheaper than": ("max", "<"),
    "up to": ("max", "<="),
    "upto": ("max", "<="),
    "within": ("max", "<="),
    "maximum": ("max", "<="),
    "at most": ("max", "<="),
    "no more than": ("max", "<="),
    "not more than": ("max", "<="),
    "over": ("min", ">"),
    "above": ("min", ">"),
    "more than": ("min", ">"),
    "greater than": ("min", ">"),
    "at least": ("min", ">="),
    "minimum": ("min", ">="),
    "starting at": ("min", ">="),
    "starting from": ("min", ">="),
    # Spanish
    "menos de": ("max", "<"),
    "por menos de": ("max", "<"),
    "por debajo de": ("max", "<"),
    "inferior a": ("max", "<"),
    "hasta": ("max", "<="),
    "máximo": ("max", "<="),
    "como máximo": ("max", "<="),
    "más de": ("min", ">"),
    "superior a": ("min", ">"),
    "al menos": ("min", ">="),
    "mínimo": ("min", ">="),
    "como mínimo": ("min", ">="),
    # Symbols
    "<=": ("max", "<="),
    "≤": ("max", "<="),
    "<": ("max", "<"),
    ">=": ("min", ">="),
    "≥": ("min", ">="),
    ">": ("min", ">"),
}
# Operators that are too ambiguous without an explicit currency.
_WEAK_OPS: dict[str, tuple[str, str]] = {
    "max": ("max", "<="),
    "min": ("min", ">="),
    "from": ("min", ">="),
    "desde": ("min", ">="),
}
_JA_SUFFIX_OPS: dict[str, tuple[str, str]] = {
    "以下": ("max", "<="),
    "以内": ("max", "<="),
    "まで": ("max", "<="),
    "未満": ("max", "<"),
    "以上": ("min", ">="),
    "から": ("min", ">="),
}
_PRICE_CUES = frozenset(
    {"price", "priced", "budget", "cost", "precio", "presupuesto", "価格", "予算"}
)


@dataclass
class PriceExtraction:
    """Result of price extraction: the intent (if any), its span, and decision notes."""

    intent: PriceIntent | None = None
    span: tuple[int, int] | None = None
    notes: list[str] = field(default_factory=list)


@dataclass
class _Amount:
    value: float
    currency: str | None
    start: int
    end: int


def parse_number(text: str, language: str) -> float | None:
    """Parse a price number, resolving separators; ``None`` when ambiguous.

    Accepted: ``20000``, ``20,000``, ``1,00,000`` (Indian grouping), ``19.99``,
    ``1,234.56``; for Spanish also ``1.000`` (thousands) and ``19,99`` (decimal).
    """
    if re.fullmatch(r"\d+", text):
        return float(text)
    if re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?", text):  # 20,000 / 1,234.56
        return float(text.replace(",", ""))
    if re.fullmatch(r"\d{1,2}(?:,\d{2})+,\d{3}", text):  # 1,00,000 (Indian grouping)
        return float(text.replace(",", ""))
    if language == "es":
        if re.fullmatch(r"\d{1,3}(?:\.\d{3})+(?:,\d{1,2})?", text):  # 1.000 / 1.234,56
            return float(text.replace(".", "").replace(",", "."))
        if re.fullmatch(r"\d+,\d{1,2}", text):  # 19,99
            return float(text.replace(",", "."))
    if re.fullmatch(r"\d+\.\d+", text):
        return float(text)
    return None


class PriceExtractor:
    """Configurable, rule-based price-intent extractor."""

    def __init__(self, config: PriceConfig) -> None:
        self.config = config
        symbols = "".join(re.escape(s) for s in sorted(config.currency_symbols))
        words = "|".join(re.escape(w) for w in sorted(config.currency_words, key=len, reverse=True))
        self._symbols = symbols
        self._words = words
        ops = "|".join(_phrase(p) for p in sorted(_OPS, key=len, reverse=True))
        weak = "|".join(_phrase(p) for p in sorted(_WEAK_OPS, key=len, reverse=True))
        ja_ops = "|".join(_JA_SUFFIX_OPS)
        sep = r"\s*(?:-|\u2013|\u2014|~|\u301c|から)\s*|\s+(?:to|a|hasta)\s+"
        self._rules: list[tuple[str, re.Pattern[str]]] = [
            (
                "between",
                re.compile(
                    rf"(?P<op>between|entre)\s+{self._amount(1)}\s+(?:and|y|&)\s+{self._amount(2)}"
                ),
            ),
            (
                "from_to",
                re.compile(
                    rf"(?P<op>from|de|desde)\s+{self._amount(1)}\s+(?:to|a|hasta)\s+{self._amount(2)}"
                ),
            ),
            ("ja_single", re.compile(rf"{self._amount(1)}\s*(?P<op>{ja_ops})")),
            ("bare_range", re.compile(rf"{self._amount(1)}(?:{sep}){self._amount(2)}(?:\s*まで)?")),
            ("single", re.compile(rf"(?<![a-z])(?P<op>{ops})\s*{self._amount(1)}")),
            ("weak_single", re.compile(rf"(?<![a-z])(?P<op>{weak})\s*{self._amount(1)}")),
        ]
        self._any_amount = re.compile(self._amount(1))

    def _amount(self, n: int) -> str:
        """Regex for one amount with optional currency before or after it."""
        currency_pre = (
            rf"(?:(?P<ps{n}>[{self._symbols}])\s?|(?<![a-z])(?P<pw{n}>{self._words})\s?)?"
        )
        number = rf"(?<![a-z0-9.,])(?P<num{n}>\d+(?:[.,]\d+)*)(?P<k{n}>k)?"
        currency_post = rf"(?:\s?(?P<ss{n}>[{self._symbols}])|\s?(?P<sw{n}>{self._words}))?"
        return rf"{currency_pre}{number}{currency_post}(?![a-z0-9])"

    # ------------------------------------------------------------------ #
    def extract(self, text: str, language: str) -> PriceExtraction:
        """Extract at most one price intent from normalised ``text``."""
        result = PriceExtraction()
        tokens = token_texts(text)
        candidates: list[tuple[int, int, PriceIntent]] = []
        taken: list[tuple[int, int]] = []
        for kind, pattern in self._rules:
            for match in pattern.finditer(text):
                span = match.span()
                if any(span[0] < e and s < span[1] for s, e in taken):
                    continue
                intent, note = self._interpret(kind, match, text, tokens, language)
                if note:
                    result.notes.append(note)
                if intent is not None:
                    candidates.append((*span, intent))
                    taken.append(span)
                elif note and not note.startswith("rejected:weak"):
                    taken.append(span)  # a rejected expression must not be re-read as a price
        # Amounts that are not part of any operator expression are recorded only.
        for match in self._any_amount.finditer(text):
            has_currency = any(match.group(g) for g in ("ps1", "pw1", "ss1", "sw1"))
            if has_currency and not any(s <= match.start() < e for s, e in taken):
                result.notes.append(f"amount_without_operator:{match.group().strip()}")

        if not candidates:
            return result
        candidates.sort()
        if len(candidates) == 1:
            start, end, intent = candidates[0]
            result.intent, result.span = intent, (start, end)
            return result
        merged = _merge(candidates)
        if merged is None:
            result.notes.append("ambiguous:multiple_price_expressions")
            return result
        result.intent, result.span = merged
        return result

    # ------------------------------------------------------------------ #
    def _interpret(
        self,
        kind: str,
        match: re.Match[str],
        text: str,
        tokens: tuple[str, ...],
        language: str,
    ) -> tuple[PriceIntent | None, str | None]:
        raw = match.group().strip()
        first = self._read_amount(match, 1, language)
        if first is None:
            return None, f"rejected:unparseable_number:{raw}"
        second = self._read_amount(match, 2, language) if "num2" in match.groupdict() else None
        if "num2" in match.groupdict() and second is None:
            return None, f"rejected:unparseable_number:{raw}"
        amounts = [a for a in (first, second) if a is not None]
        currencies = {a.currency for a in amounts if a.currency}
        if len(currencies) > 1:
            return None, f"rejected:conflicting_currencies:{raw}"
        currency = currencies.pop() if currencies else None

        if currency is None:
            if kind in {"ja_single", "weak_single"}:
                return None, f"rejected:weak_operator_without_currency:{raw}"
            if kind == "bare_range" and not self._has_price_cue(text, match.start()):
                return None, None  # e.g. "10-20 gauge": not a price expression at all
            unit = self._unit_after(text, amounts[-1].end)
            if unit or (second is not None and self._unit_after(text, first.end)):
                return None, f"rejected:quantity_unit:{raw}"
            if self._age_context(text, match.start()):
                return None, f"rejected:age_context:{raw}"

        if kind in {"between", "from_to", "bare_range"}:
            assert second is not None
            if first.value > second.value:
                return None, f"rejected:invalid_range:{raw}"
            return (
                PriceIntent(
                    min_price=first.value,
                    max_price=second.value,
                    currency=currency,
                    price_operator="between",
                    raw_price_expression=raw,
                ),
                None,
            )
        op_text = re.sub(r"\s+", " ", match.group("op"))
        table = {**_OPS, **_WEAK_OPS, **_JA_SUFFIX_OPS}
        bound, operator = table[op_text]
        return (
            PriceIntent(
                min_price=first.value if bound == "min" else None,
                max_price=first.value if bound == "max" else None,
                currency=currency,
                price_operator=operator,  # type: ignore[arg-type]
                raw_price_expression=raw,
            ),
            None,
        )

    def _read_amount(self, match: re.Match[str], n: int, language: str) -> _Amount | None:
        number = match.group(f"num{n}")
        if number is None:
            return None
        value = parse_number(number, language)
        if value is None:
            return None
        if match.group(f"k{n}"):
            value *= 1000
        currency = None
        for group in (f"ps{n}", f"ss{n}"):
            if match.group(group):
                currency = self.config.currency_symbols[match.group(group)]
        for group in (f"pw{n}", f"sw{n}"):
            if match.group(group):
                currency = self.config.currency_words[match.group(group)]
        # The amount ends after any "k" suffix and trailing currency, so the unit
        # check does not mistake the "k" in "20k" for a quantity unit.
        end = max(match.end(g) for g in (f"num{n}", f"k{n}", f"ss{n}", f"sw{n}") if match.group(g))
        return _Amount(value, currency, match.start(f"num{n}"), end)

    def _unit_after(self, text: str, position: int) -> str | None:
        """Return the quantity unit immediately following a number, if any."""
        rest = text[position:]
        if rest.startswith("%"):
            return "%"
        following = token_texts(rest[:24])
        if following and following[0] in self.config.non_price_units:
            return following[0]
        return None

    def _age_context(self, text: str, position: int) -> bool:
        """True if one of the three tokens before ``position`` is an age/person word."""
        before = token_texts(text[:position])[-3:]
        return any(t in self.config.age_context_words for t in before)

    @staticmethod
    def _has_price_cue(text: str, position: int) -> bool:
        before = token_texts(text[:position])[-3:]
        return any(t in _PRICE_CUES for t in before)


def _phrase(phrase: str) -> str:
    """Regex for an operator phrase with flexible inner whitespace and word boundaries."""
    body = r"\s+".join(re.escape(part) for part in phrase.split())
    return body + (r"(?![a-z])" if phrase[-1].isalpha() else "")


def _merge(
    candidates: list[tuple[int, int, PriceIntent]],
) -> tuple[PriceIntent, tuple[int, int]] | None:
    """Combine exactly one min-only and one max-only intent into a range."""
    if len(candidates) != 2:
        return None
    (s1, _, a), (_, e2, b) = candidates
    mins = [i for i in (a, b) if i.min_price is not None and i.max_price is None]
    maxs = [i for i in (a, b) if i.max_price is not None and i.min_price is None]
    if len(mins) != 1 or len(maxs) != 1:
        return None
    currencies = {c for c in (a.currency, b.currency) if c}
    if len(currencies) > 1:
        return None
    low, high = mins[0].min_price, maxs[0].max_price
    assert low is not None and high is not None
    if low > high:
        return None
    intent = PriceIntent(
        min_price=low,
        max_price=high,
        currency=currencies.pop() if currencies else None,
        price_operator="between",
        raw_price_expression=f"{a.raw_price_expression} ... {b.raw_price_expression}",
    )
    return intent, (s1, e2)
