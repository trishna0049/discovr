"""Hand-labelled controlled test cases for the query-understanding evaluation.

Expected values describe what a *correct* interpretation is, not what the
current rules happen to produce. Cases that the rules are known to get wrong
are kept (``known_limitation=True``) so the evaluation reports them honestly.

These are deterministic, contain no data from the ESCI test split, and are used
both by ``scripts/evaluate_query_understanding.py`` and by the test suite.
"""

from __future__ import annotations

from dataclasses import dataclass, field


def fullwidth(text: str) -> str:
    """Return the full-width form of printable ASCII ``text`` (U+FF01..U+FF5E)."""
    return "".join(chr(ord(c) + 0xFEE0) if "!" <= c <= "~" else c for c in text)


@dataclass(frozen=True)
class PriceCase:
    """Expected price interpretation (``expected=None`` means no price filter)."""

    query: str
    locale: str
    expected: tuple[float | None, float | None, str | None, str] | None  # min, max, cur, op
    note: str = ""


@dataclass(frozen=True)
class AttributeCase:
    """Expected attribute set as ``{(name, value)}``."""

    query: str
    locale: str
    expected: frozenset[tuple[str, str]]
    known_limitation: bool = False


@dataclass(frozen=True)
class NormalisationCase:
    """Expected normalised form."""

    query: str
    expected: str


@dataclass(frozen=True)
class TypoCase:
    """Expected corrections ``{original: corrected}`` (empty = must not change)."""

    query: str
    locale: str
    expected: dict[str, str] = field(default_factory=dict)
    note: str = ""


@dataclass(frozen=True)
class BrandCase:
    """Expected primary brand and compatibility brands, as normalised surfaces."""

    query: str
    locale: str
    primary: str | None
    compatibility: frozenset[str] = frozenset()


@dataclass(frozen=True)
class CategoryCase:
    """Expected primary category node name (``None`` = no category)."""

    query: str
    locale: str
    expected: str | None


PRICE_CASES: tuple[PriceCase, ...] = (
    # English — the expressions listed in the Phase 2 brief and close variants
    PriceCase("laptop under 20000", "us", (None, 20000, None, "<")),
    PriceCase("phone below ₹20,000", "us", (None, 20000, "INR", "<")),
    PriceCase("headphones less than 500", "us", (None, 500, None, "<")),
    PriceCase("watch above $100", "us", (100, None, "USD", ">")),
    PriceCase("tv over 1000", "us", (1000, None, None, ">")),
    PriceCase("speaker between 500 and 1000", "us", (500, 1000, None, "between")),
    PriceCase("phone ₹15000 to ₹25000", "us", (15000, 25000, "INR", "between")),
    PriceCase("shoes at least 500", "us", (500, None, None, ">=")),
    PriceCase("bag maximum 3000", "us", (None, 3000, None, "<=")),
    PriceCase("camera minimum 1000", "us", (1000, None, None, ">=")),
    PriceCase("earbuds under $49.99", "us", (None, 49.99, "USD", "<"), "decimal"),
    PriceCase("tablet under 1,00,000 rs", "us", (None, 100000, "INR", "<"), "Indian grouping"),
    PriceCase("gift under 20k", "us", (None, 20000, None, "<"), "k suffix"),
    PriceCase("monitor from $150 to $300", "us", (150, 300, "USD", "between")),
    PriceCase("chair $50-$100", "us", (50, 100, "USD", "between")),
    PriceCase("toys under 10 dollars", "us", (None, 10, "USD", "<"), "currency word"),
    PriceCase("jacket up to 2000 inr", "us", (None, 2000, "INR", "<="), "currency code"),
    PriceCase("ring under £200", "us", (None, 200, "GBP", "<")),
    PriceCase("laptop price 500-800", "us", (500, 800, None, "between"), "price cue"),
    PriceCase("bike over €300", "us", (300, None, "EUR", ">")),
    PriceCase("under 500 over 100", "us", (100, 500, None, "between"), "two bounds merged"),
    # English — must NOT produce a price filter
    PriceCase("air max 90", "us", None, "model name, weak operator"),
    PriceCase("multivitamin for men over 50", "us", None, "age context"),
    PriceCase("toys for kids under 5", "us", None, "age context"),
    PriceCase("laptop under 5 lbs", "us", None, "quantity unit"),
    PriceCase("led bulbs over 100 watts", "us", None, "quantity unit"),
    PriceCase("10-20 gauge wire", "us", None, "bare range without currency"),
    PriceCase("$25 gift card", "us", None, "amount without operator"),
    PriceCase("under armour hoodie", "us", None, "brand, no number"),
    PriceCase("between 900 and 500 dollars", "us", None, "invalid range min > max"),
    PriceCase("between $10 and €20", "us", None, "conflicting currencies"),
    PriceCase("over 50% off", "us", None, "percentage"),
    # Spanish
    PriceCase("zapatillas menos de 50€", "es", (None, 50, "EUR", "<")),
    PriceCase("auriculares por menos de 30 euros", "es", (None, 30, "EUR", "<")),
    PriceCase("móvil entre 100 y 200 euros", "es", (100, 200, "EUR", "between")),
    PriceCase("reloj hasta 1.000 €", "es", (None, 1000, "EUR", "<="), "Spanish thousands"),
    PriceCase("funda más de 19,99€", "es", (19.99, None, "EUR", ">"), "Spanish decimal comma"),
    PriceCase("mochila desde 20", "es", None, "weak operator without currency"),
    # Japanese
    PriceCase("イヤホン 3000円以下", "jp", (None, 3000, "JPY", "<=")),
    PriceCase("ケース 1000円未満", "jp", (None, 1000, "JPY", "<")),
    PriceCase("財布 5000円以上", "jp", (5000, None, "JPY", ">=")),
    PriceCase("時計 1000円~3000円", "jp", (1000, 3000, "JPY", "between")),
    PriceCase("¥2000以下 充電器", "jp", (None, 2000, "JPY", "<=")),
    PriceCase("マウス 2000以下", "jp", None, "no yen marker"),
)

ATTRIBUTE_CASES: tuple[AttributeCase, ...] = (
    AttributeCase(
        "apple iphone 16 black 256gb",
        "us",
        frozenset({("model_identifier", "iphone 16"), ("colour", "black"), ("storage", "256gb")}),
    ),
    AttributeCase(
        "laptop 16gb ram 512gb ssd", "us", frozenset({("ram", "16gb"), ("storage", "512gb")})
    ),
    AttributeCase("8gb ram", "us", frozenset({("ram", "8gb")})),
    AttributeCase("ram 8gb laptop", "us", frozenset({("ram", "8gb")})),
    AttributeCase(
        "laptop with 8 gb of ram and 256 gb storage",
        "us",
        frozenset({("ram", "8gb"), ("storage", "256gb")}),
    ),
    AttributeCase("32gb micro sd card", "us", frozenset({("storage", "32gb")})),
    AttributeCase("1tb external hard drive", "us", frozenset({("storage", "1tb")})),
    AttributeCase("16gb usb flash drive", "us", frozenset({("storage", "16gb")})),
    AttributeCase("8gb", "us", frozenset({("capacity", "8gb")})),
    AttributeCase("galaxy s25 ultra", "us", frozenset({("model_identifier", "galaxy s25 ultra")})),
    AttributeCase("rtx 4070 graphics card", "us", frozenset({("model_identifier", "rtx 4070")})),
    AttributeCase("sony wh-1000xm4", "us", frozenset({("model_identifier", "wh-1000xm4")})),
    AttributeCase("42 inch tv", "us", frozenset({("size", "42inch")})),
    AttributeCase("15.6-inch laptop sleeve", "us", frozenset({("size", "15.6-inch")})),
    AttributeCase("5000mah power bank", "us", frozenset({("battery_capacity", "5000mah")})),
    AttributeCase("rose gold watch", "us", frozenset({("colour", "rose gold")})),
    AttributeCase("5 in 1 usb hub", "us", frozenset()),
    AttributeCase("4k tv", "us", frozenset()),
    AttributeCase("mp3 player", "us", frozenset()),
    # Colour words inside names / fixed expressions are not colours.
    AttributeCase("black panther figure", "us", frozenset()),
    AttributeCase("white noise machine", "us", frozenset()),
    AttributeCase("white noise", "us", frozenset()),
    AttributeCase("blue yeti microphone", "us", frozenset()),
    AttributeCase("black panther costume black", "us", frozenset({("colour", "black")})),
    AttributeCase("white noise machine white", "us", frozenset({("colour", "white")})),
    AttributeCase("black iphone case", "us", frozenset({("colour", "black")})),
    AttributeCase("pantera negra disfraz", "es", frozenset()),
    AttributeCase(
        "funda negra iphone 12",
        "es",
        frozenset({("colour", "negra"), ("model_identifier", "iphone 12")}),
    ),
    AttributeCase("televisor 55 pulgadas", "es", frozenset({("size", "55pulgadas")})),
    AttributeCase("ブラック イヤホン", "jp", frozenset({("colour", "ブラック")})),
    AttributeCase("テレビ 32インチ", "jp", frozenset({("size", "32インチ")})),
    AttributeCase("iphone8用ケース", "jp", frozenset({("model_identifier", "iphone8")})),
)

NORMALISATION_CASES: tuple[NormalisationCase, ...] = (
    NormalisationCase("  Apple   iPhone  ", "apple iphone"),
    NormalisationCase(fullwidth("fitbit"), "fitbit"),
    NormalisationCase("ﾊﾞﾀｰｹｰｽ", "バターケース"),
    NormalisationCase("bowers &amp; wilkins", "bowers & wilkins"),
    NormalisationCase("Algodón ORGÁNICO", "algodón orgánico"),
    NormalisationCase("iPhone" + fullwidth("8") + " ケース", "iphone8 ケース"),
    NormalisationCase("WH-1000XM4", "wh-1000xm4"),
    NormalisationCase("\u200bSony\ufeff", "sony"),
    NormalisationCase("Zapatillas Niño", "zapatillas niño"),
    NormalisationCase("", ""),
)

TYPO_CASES: tuple[TypoCase, ...] = (
    TypoCase("bluetoth speaker", "us", {"bluetoth": "bluetooth"}),
    TypoCase("samsnug tv", "us", {"samsnug": "samsung"}),
    TypoCase("wireles mouse", "us", {"wireles": "wireless"}),
    TypoCase("headphnoes", "us", {"headphnoes": "headphones"}, "transposition"),
    TypoCase("keybaord", "us", {"keybaord": "keyboard"}, "transposition"),
    TypoCase("backpak", "us", {"backpak": "backpack"}),
    TypoCase("sunglases", "us", {"sunglases": "sunglasses"}),
    TypoCase("microphne", "us", {"microphne": "microphone"}),
    TypoCase("umbrela", "us", {"umbrela": "umbrella"}),
    TypoCase("jewlery box", "us", {"jewlery": "jewelry"}),
    # Must not change
    TypoCase("iphone 15 pro", "us", note="known product name"),
    TypoCase("sony wh-1000xm4", "us", note="brand and model code"),
    TypoCase("fujifilm x100f", "us", note="brand and model code"),
    TypoCase("kitchenaid mixer", "us", note="brand"),
    TypoCase("skullcandy earbuds", "us", note="brand"),
    TypoCase("oneplus nord", "us", note="brand and series"),
    TypoCase("bose qc45", "us", note="model code"),
    TypoCase("hdmi", "us", note="short token"),
    TypoCase("usb c", "us", note="short query"),
    TypoCase("lenovo thinkpad", "us", note="brand and series"),
    TypoCase("zapatillas runing", "es", note="Spanish: typo correction disabled"),
    TypoCase("auriculres inalambricos", "es", note="Spanish: typo correction disabled"),
    TypoCase("ヘッドホン", "jp", note="Japanese: typo correction disabled"),
    TypoCase("iphnoe ケース", "jp", note="Japanese locale: disabled"),
)

BRAND_CASES: tuple[BrandCase, ...] = (
    BrandCase("apple iphone 16", "us", "apple"),
    BrandCase("under armour hoodie", "us", "under armour"),
    BrandCase("otterbox case for samsung galaxy s21", "us", "otterbox", frozenset({"samsung"})),
    BrandCase("nike air max", "us", "nike"),
    BrandCase("new balance 574", "us", "new balance"),
    BrandCase("hp laptop", "us", "hp"),
    BrandCase("levi's jeans", "us", "levi's"),
    BrandCase("amazon basics hdmi cable", "us", "amazon basics"),
    BrandCase("avengers lego set", "us", "lego"),
    BrandCase("case for iphone", "us", None),
    BrandCase("gap filler foam", "us", None),
    BrandCase("batman toys", "us", None),
    BrandCase("black dress", "us", None),
    BrandCase("zapatillas adidas", "es", "adidas"),
    BrandCase("funda para samsung", "es", None, frozenset({"samsung"})),
    BrandCase("パナソニック ドライヤー", "jp", "パナソニック"),
    BrandCase("ソニー イヤホン", "jp", "ソニー"),
    BrandCase("fitbit バンド", "jp", "fitbit"),
)

CATEGORY_CASES: tuple[CategoryCase, ...] = (
    CategoryCase("wireless earbuds", "us", "Earbud Headphones"),
    CategoryCase("gaming laptop", "us", "Laptops"),
    CategoryCase("55 inch tv", "us", "Televisions"),
    CategoryCase("webcam for pc", "us", "Webcams"),
    CategoryCase("usb flash drive", "us", "USB Flash Drives"),
    CategoryCase("computer mouse", "us", "Mice"),
    CategoryCase("monitor arm", "us", "Monitor Arms"),
    CategoryCase("memory card 64gb", "us", "Memory Cards"),
    CategoryCase("running shoes", "us", None),
    CategoryCase("memory foam pillow", "us", None),
    CategoryCase("memory foam mattress topper", "us", None),
    CategoryCase("nintendo switch", "us", None),
    CategoryCase("auriculares bluetooth", "es", None),
    CategoryCase("ワイヤレスイヤホン", "jp", None),
)
