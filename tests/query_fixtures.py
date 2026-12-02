"""Small, hand-built vocabularies for deterministic query-understanding tests."""

from __future__ import annotations

from src.query.vocabulary import BrandEntry, CategoryEntry, QueryVocabulary


def brand(key: str, display: str, products: int = 100) -> BrandEntry:
    return BrandEntry(
        key=key, display=display, products=products, query_mentions=10, query_supported=9
    )


US_BRANDS = {
    "apple": brand("apple", "Apple"),
    "samsung": brand("samsung", "SAMSUNG"),
    "hp": brand("hp", "HP"),
    "under armour": brand("under armour", "Under Armour"),
    "otterbox": brand("otterbox", "OtterBox"),
    "new balance": brand("new balance", "New Balance"),
    "dell": brand("dell", "Dell"),
    "sony": brand("sony", "Sony"),
    "red wing": brand("red wing", "Red Wing"),
}
ES_BRANDS = {"nike": brand("nike", "NIKE"), "samsung": brand("samsung", "Samsung")}
JP_BRANDS = {
    "パナソニック": brand("パナソニック(panasonic)", "パナソニック(Panasonic)"),
    "panasonic": brand("パナソニック(panasonic)", "パナソニック(Panasonic)"),
    "ソニー": brand("ソニー(sony)", "ソニー(SONY)"),
}

US_CATEGORIES = {
    "laptop": CategoryEntry("Laptops", "Electronics > Computers & Accessories > Laptops", 900),
    "laptops": CategoryEntry("Laptops", "Electronics > Computers & Accessories > Laptops", 900),
    "earbud headphones": CategoryEntry(
        "Earbud Headphones", "Electronics > Headphones > Earbud Headphones", 500
    ),
    "earbuds": CategoryEntry(
        "Earbud Headphones", "Electronics > Headphones > Earbud Headphones", 500, "earbuds"
    ),
    "bag": CategoryEntry("Bags", "Electronics > Accessories > Bags", 300),
    "adapter": CategoryEntry("Adapters", "Electronics > Accessories > Adapters", 300),
    "case": CategoryEntry("Cases", "Electronics > Accessories > Cases", 300),
    "tv": CategoryEntry("Televisions", "Electronics > Television & Video > Televisions", 400, "tv"),
    "monitor": CategoryEntry("Monitors", "Electronics > Computers & Accessories > Monitors", 400),
    "memory": CategoryEntry("Memory", "Electronics > Computer Components > Memory", 400),
    "memory card": CategoryEntry("Memory Cards", "Electronics > Data Storage > Memory Cards", 300),
}

US_WORDS = {
    "bluetooth": 5000,
    "speaker": 8000,
    "wireless": 9000,
    "keyboard": 4000,
    "headphones": 6000,
    "charger": 7000,
    "charge": 500,
    "chargers": 800,
    "laptop": 5000,
    "case": 9000,
    "sharpie": 50,
    "mouse": 3000,
    "house": 2900,
    "mice": 400,
    "samsung": 3000,
    "apple": 4000,
    "phone": 9000,
    "black": 12000,
    "under": 3000,
    "shoes": 4000,
    "armour": 100,
}
ES_WORDS = {"zapatillas": 900, "bolso": 300, "negras": 200}


def fixture_vocabulary() -> QueryVocabulary:
    """A tiny vocabulary covering all three locales."""
    return QueryVocabulary(
        fingerprint="test-fixture",
        brands={"us": dict(US_BRANDS), "es": dict(ES_BRANDS), "jp": dict(JP_BRANDS)},
        rejected_brands={"us": {}, "es": {}, "jp": {}},
        categories={"us": dict(US_CATEGORIES)},
        word_counts={"us": dict(US_WORDS), "es": dict(ES_WORDS), "jp": {}},
        protected_terms={"us": ["bombas"], "es": [], "jp": []},
        stats={"query_splits_used": ["train"]},
    )
