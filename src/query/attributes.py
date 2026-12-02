"""Product-attribute extraction (colour, RAM, storage, size, battery, model ids).

Each extractor is a small function registered in :data:`EXTRACTORS`; the
configuration selects which run (``query.attributes.extractors``) and custom
regex extractors can be added via ``query.attributes.custom_patterns``.

Values are kept exactly as written in the normalised query (``value``) with an
optional ``normalized_value`` (e.g. ``"256 GB"``, canonical colour ``"black"``)
and an ``evidence`` string explaining the decision.

RAM vs storage (``8gb`` alone is genuinely ambiguous):

* RAM only with an adjacent RAM cue (``8gb ram``, ``ram 8gb``, ``16gb ddr4``);
* storage with an adjacent storage cue (``ssd``, ``sd card``...), a TB unit, or a
  GB value >= ``storage_min_gb`` (default 64: ``256gb`` phones);
* otherwise the neutral ``capacity`` attribute — no guess is made.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.query.matching import PhraseIndex
from src.query.schema import AttributeMention
from src.query.tokenize import Token, tokenize
from src.utils.config import AttributeConfig

_L = r"(?<![a-z0-9.])"  # left boundary for latin/digit patterns (works inside Japanese text)
_R = r"(?![a-z0-9])"
_GB_RE = re.compile(rf"{_L}(?P<num>\d+(?:\.\d+)?)\s?(?P<unit>gb|tb|mb){_R}")
_SCREEN_RE = re.compile(
    rf"{_L}(?P<num>\d{{1,3}}(?:\.\d{{1,2}})?)\s?-?\s?"
    r"(?P<unit>inches|inch|in(?!\s*\d)|\"|pulgadas|インチ|型)(?![a-z0-9])"
)
_BATTERY_RE = re.compile(rf"{_L}(?P<num>\d{{3,6}})\s?(?P<unit>mah){_R}")
_UNIT_TOKEN_RE = re.compile(
    r"^\d+(?:\.\d+)?(?:gb|tb|mb|kb|mah|wh|w|v|mm|cm|m|km|k|p|hz|ghz|mhz|in|inch|ft|oz|ml|l|g|kg|"
    r"mg|lb|lbs|x|pcs|pc|pack|pk|ct|s|th|st|nd|rd|d|v|a|ah|gen|yr|yrs|ply|w)$"
)


Span = tuple[int, int, AttributeMention]


@dataclass(frozen=True)
class _Context:
    text: str
    tokens: list[Token]
    language: str


def _neighbours(
    ctx: _Context, start: int, end: int, window: int = 2
) -> tuple[list[str], list[str]]:
    """Up to ``window`` token texts before ``start`` and after ``end``."""
    before = [t.text for t in ctx.tokens if t.end <= start][-window:]
    after = [t.text for t in ctx.tokens if t.start >= end][:window]
    return before, after


def _fmt_number(num: str) -> str:
    return num.rstrip("0").rstrip(".") if "." in num else num


class AttributeExtractor:
    """Configured attribute extractors, compiled once and reused for every query."""

    def __init__(self, config: AttributeConfig) -> None:
        self.config = config
        self.enabled = frozenset(config.extractors)
        self._not_models = config.non_model_codes | config.ram_cues | config.storage_cues
        self._colours = {lang: PhraseIndex(words) for lang, words in config.colours.items()}
        self._non_colour = {
            lang: PhraseIndex(dict.fromkeys(phrases, True))
            for lang, phrases in config.non_colour_phrases.items()
        }
        series = "|".join(
            re.escape(s).replace(r"\ ", r"\s+")
            for s in sorted(config.model_series, key=len, reverse=True)
        )
        self._series_re = re.compile(
            rf"{_L}(?P<series>{series})\s?-?\s?(?P<model>[a-z]{{0,4}}\d{{1,5}}[a-z]{{0,3}})"
            r"(?P<suffix>(?:\s(?:pro max|pro|max|plus|ultra|mini|lite|ti|super|fe|xl|se)){0,2})"
            r"(?![a-z0-9])"
        )

    # ------------------------------------------------------------------ #
    def extract(self, text: str, language: str) -> list[AttributeMention]:
        """Run the enabled extractors on normalised ``text`` (deterministic order)."""
        return [a for _, _, a in self.extract_spans(text, language)]

    def extract_spans(self, text: str, language: str) -> list[Span]:
        """Like :meth:`extract` but keeps character spans."""
        return self.analyse(text, language)[0]

    def analyse(self, text: str, language: str) -> tuple[list[Span], list[str]]:
        """Attribute spans plus notes about suppressed matches (e.g. colour in a name)."""
        ctx = _Context(text=text, tokens=tokenize(text), language=language)
        notes: list[str] = []
        found: list[Span] = []
        if self.enabled & {"ram", "storage", "capacity"}:
            found += [x for x in self._memory(ctx) if x[2].name in self.enabled]
        if "size" in self.enabled:
            found += self._size(ctx)
        if "battery_capacity" in self.enabled:
            found += self._battery(ctx)
        if "colour" in self.enabled:
            found += self._colour(ctx, notes)
        if "model_identifier" in self.enabled:
            found += self._model_identifier(ctx)
        for name, pattern in self.config.custom_patterns.items():
            for m in pattern.finditer(text):
                value = m.groupdict().get("value") or m.group()
                mention = AttributeMention(
                    name=name, value=value, matched_text=m.group(), evidence="custom_pattern"
                )
                found.append((m.start(), m.end(), mention))
        # Specific attributes take priority over generic alphanumeric codes covering them.
        specific = [(s, e) for s, e, a in found if a.evidence != "alphanumeric_code"]
        kept = [
            (s, e, a)
            for s, e, a in found
            if a.evidence != "alphanumeric_code"
            or not any(s < se and ss < e for ss, se in specific)
        ]
        kept.sort(key=lambda item: (item[0], item[1], item[2].name))
        return kept, notes

    # ------------------------------------------------------------------ #
    def _memory(self, ctx: _Context) -> list[Span]:
        """Classify every ``<number> GB/TB/MB`` as ram, storage or capacity."""
        out: list[Span] = []
        cfg = self.config
        for m in _GB_RE.finditer(ctx.text):
            num, unit = m.group("num"), m.group("unit")
            before, after = _neighbours(ctx, m.start(), m.end())
            nxt = (after[1:2] if after[:1] == ["of"] else after[:1]) or [""]
            prev = before[-1] if before else ""
            # A preceding cue belongs to an earlier quantity in "16gb ram 512gb ssd".
            prev_is_free = len(before) < 2 or not _GB_RE.fullmatch(before[-2])
            storage_near = [t for t in [*after, *before] if t in cfg.storage_cues]
            if nxt[0] in cfg.ram_cues:
                name, evidence = "ram", f"cue:{nxt[0]}"
            elif nxt[0] in cfg.storage_cues:
                name, evidence = "storage", f"cue:{nxt[0]}"
            elif prev in cfg.ram_cues and prev_is_free:
                name, evidence = "ram", f"cue:{prev}"
            elif storage_near and not (set(after) & cfg.ram_cues):
                name, evidence = "storage", f"cue:{storage_near[0]}"
            elif unit == "tb":
                name, evidence = "storage", "unit:tb"
            elif unit == "gb" and float(num) >= cfg.storage_min_gb:
                name, evidence = "storage", f"value>={cfg.storage_min_gb}gb"
            else:
                name, evidence = "capacity", "no_ram_or_storage_cue"
            mention = AttributeMention(
                name=name,
                value=m.group().replace(" ", ""),
                normalized_value=f"{_fmt_number(num)} {unit.upper()}",
                unit=unit.upper(),
                matched_text=m.group(),
                evidence=evidence,
            )
            out.append((m.start(), m.end(), mention))
        return out

    @staticmethod
    def _size(ctx: _Context) -> list[Span]:
        """Sizes in inches: ``42 inch``, ``15.6-inch``, ``3in`` (mattress), ``32インチ``."""
        out: list[Span] = []
        for m in _SCREEN_RE.finditer(ctx.text):
            mention = AttributeMention(
                name="size",
                value=m.group().replace(" ", ""),
                normalized_value=f"{_fmt_number(m.group('num'))} inch",
                unit="inch",
                matched_text=m.group(),
                evidence=f"unit:{m.group('unit')}",
            )
            out.append((m.start(), m.end(), mention))
        return out

    @staticmethod
    def _battery(ctx: _Context) -> list[Span]:
        """``5000mah`` battery capacity."""
        out: list[Span] = []
        for m in _BATTERY_RE.finditer(ctx.text):
            mention = AttributeMention(
                name="battery_capacity",
                value=m.group().replace(" ", ""),
                normalized_value=f"{m.group('num')} mAh",
                unit="mAh",
                matched_text=m.group(),
                evidence="unit:mah",
            )
            out.append((m.start(), m.end(), mention))
        return out

    def _colour(self, ctx: _Context, notes: list[str]) -> list[Span]:
        """Colour words from the query language's dictionary (token-bounded).

        Colour words inside a configured fixed expression ("black panther",
        "white noise", "blue yeti") are not colours; each suppression is noted.
        """
        index = self._colours.get(ctx.language)
        if index is None:
            return []
        texts = [t.text for t in ctx.tokens]
        names = self._non_colour.get(ctx.language)
        inside_name: dict[int, str] = {}
        for name in names.find(texts) if names is not None else []:
            inside_name.update(dict.fromkeys(range(name.start, name.end), name.phrase))
        out: list[Span] = []
        for match in index.find(texts):
            phrase = inside_name.get(match.start)
            if phrase is not None:
                notes.append(f"colour_in_name:{phrase}")
                continue
            start, end = ctx.tokens[match.start].start, ctx.tokens[match.end - 1].end
            mention = AttributeMention(
                name="colour",
                value=ctx.text[start:end],
                normalized_value=match.value,
                matched_text=ctx.text[start:end],
                evidence=f"dictionary:{ctx.language}",
            )
            out.append((start, end, mention))
        return out

    def _model_identifier(self, ctx: _Context) -> list[Span]:
        """``<series> <number>`` patterns and mixed letter/digit product codes.

        * configured series: ``iphone 16``, ``galaxy s25``, ``rtx 4070``, ``iphone8``;
        * codes such as ``x100f``, ``wh-1000xm4``, ``a2338``: tokens with letters and
          digits that are not quantities (``256gb``, ``4k``, ``1080p``, ``2pack``).
        """
        out: list[Span] = []
        for m in self._series_re.finditer(ctx.text):
            mention = AttributeMention(
                name="model_identifier",
                value=m.group(),
                normalized_value=re.sub(r"\s+", " ", m.group()),
                matched_text=m.group(),
                evidence=f"series:{re.sub(r'\s+', ' ', m.group('series'))}",
            )
            out.append((m.start(), m.end(), mention))
        covered = [(s, e) for s, e, _ in out]
        for token in ctx.tokens:
            text = token.text
            if token.script != "latin" or len(text) < 3:
                continue
            if not (re.search(r"[a-z]", text) and re.search(r"\d", text)):
                continue
            if _UNIT_TOKEN_RE.match(text) or text in self._not_models:
                continue
            if any(s <= token.start < e for s, e in covered):
                continue
            mention = AttributeMention(
                name="model_identifier",
                value=text,
                normalized_value=text,
                matched_text=text,
                evidence="alphanumeric_code",
            )
            out.append((token.start, token.end, mention))
        return out
