"""Phrase matching, brand extraction and category extraction (fixture vocabularies)."""

from __future__ import annotations

from src.query.brands import BrandExtractor
from src.query.categories import CategoryExtractor, primary_category
from src.query.matching import PhraseIndex
from src.query.tokenize import token_texts
from tests.query_fixtures import JP_BRANDS, US_BRANDS, US_CATEGORIES

US = BrandExtractor(US_BRANDS, compatibility_cues=("for", "compatible with"), max_tokens=6)
JP = BrandExtractor(JP_BRANDS, compatibility_suffixes=("用",))
CATS = CategoryExtractor(
    US_CATEGORIES,
    compatibility_cues=("for",),
    function_words=("for", "with", "and"),
    generic_terms=("wireless", "bluetooth"),
)


def brands(extractor: BrandExtractor, text: str) -> list[tuple[str, str]]:
    mentions, _ = extractor.extract(list(token_texts(text)))
    return [(m.brand, m.role) for m in mentions]


def test_phrase_index_is_leftmost_longest_and_token_bounded() -> None:
    index = PhraseIndex({"under": 1, "under armour": 2, "hp": 3})
    matches = index.find(list(token_texts("under armour hp chp hpa")))
    assert [(m.phrase, m.value) for m in matches] == [("under armour", 2), ("hp", 3)]


def test_blocked_positions_are_skipped() -> None:
    index = PhraseIndex({"apple": 1})
    assert index.find(["apple", "apple"], blocked={0})[0].start == 1


def test_single_and_multiword_brands() -> None:
    assert brands(US, "apple iphone 16") == [("Apple", "product")]
    assert brands(US, "under armour hoodie") == [("Under Armour", "product")]
    assert brands(US, "new balance 574") == [("New Balance", "product")]


def test_brand_substring_false_positives() -> None:
    assert brands(US, "chp sensor") == []
    assert brands(US, "applesauce") == []
    assert brands(US, "pineapple slicer") == []
    assert brands(US, "dellwood") == []


def test_unknown_brands_are_not_extracted() -> None:
    assert brands(US, "acme rocket skates") == []


def test_overlapping_and_multiple_brands_are_deterministic() -> None:
    assert brands(US, "dell vs hp laptop") == [("Dell", "product"), ("HP", "product")]
    assert brands(US, "apple apple") == [("Apple", "product")]  # deduplicated


def test_compatibility_role() -> None:
    assert brands(US, "otterbox case for samsung galaxy") == [
        ("OtterBox", "product"),
        ("SAMSUNG", "compatibility"),
    ]
    assert brands(US, "charger compatible with sony") == [("Sony", "compatibility")]
    assert brands(JP, "パナソニック用 フィルター") == [("パナソニック(Panasonic)", "compatibility")]


def test_japanese_aliases_map_to_one_brand() -> None:
    assert brands(JP, "パナソニック ドライヤー") == brands(JP, "panasonic ドライヤー")
    assert brands(JP, "ソニーテレビ") == []  # documented: no segmentation inside kana runs


def test_brand_mentions_carry_catalogue_evidence() -> None:
    (mention,), covered = US.extract(["samsung", "tv"])
    assert mention.brand_key == "samsung" and mention.catalogue_products == 100
    assert mention.query_support == 0.9
    assert covered == {0}


def categories(text: str, blocked: set[int] | None = None) -> tuple[list[str], str | None]:
    mentions = CATS.extract(list(token_texts(text)), blocked or set())
    primary = primary_category(mentions)
    return [m.category for m in mentions], primary.category if primary else None


def test_category_phrases_and_synonyms() -> None:
    assert categories("wireless earbud headphones") == (["Earbud Headphones"], "Earbud Headphones")
    mentions = CATS.extract(["earbuds"])
    assert mentions[0].via_synonym == "earbuds"


def test_primary_category_is_head_noun_before_compatibility_cue() -> None:
    assert categories("laptop bag") == (["Laptops", "Bags"], "Bags")
    assert categories("monitor adapter for laptop") == (
        ["Monitors", "Adapters", "Laptops"],
        "Adapters",
    )
    assert categories("for laptop")[1] is None  # only a compatibility mention


def test_category_substring_and_missing_cases() -> None:
    assert categories("laptopbag") == ([], None)
    assert categories("running shoes") == ([], None)
    assert categories("hp laptop", blocked={0}) == (["Laptops"], "Laptops")


# --------------------------------------------------------------------------- #
# Category confidence and evidence
# --------------------------------------------------------------------------- #
def _mentions(text: str, neutral: set[int] | None = None):
    return CATS.extract(list(token_texts(text)), neutral=neutral or set())


def test_generic_word_inside_a_longer_phrase_is_only_a_modifier() -> None:
    (memory,) = _mentions("memory foam pillow")
    assert (memory.category, memory.evidence) == ("Memory", "single_word_head_modifier")
    assert memory.confidence == 0.35
    assert primary_category([memory], min_confidence=0.5) is None


def test_valid_multiword_category_has_strong_evidence() -> None:
    (card,) = _mentions("memory card 64gb", neutral={2})
    assert (card.category, card.evidence, card.confidence) == (
        "Memory Cards",
        "multiword_phrase",
        0.9,
    )
    assert primary_category([card], min_confidence=0.5) is card


def test_head_noun_wins_over_modifier() -> None:
    mentions = _mentions("laptop bag")
    assert [(m.category, m.evidence) for m in mentions] == [
        ("Laptops", "single_word_head_modifier"),
        ("Bags", "single_word_head"),
    ]
    assert primary_category(mentions, 0.5).category == "Bags"


def test_function_words_generic_terms_and_neutral_tokens_keep_head_position() -> None:
    assert _mentions("laptop for students")[0].evidence == "single_word_head"
    assert _mentions("earbuds wireless bluetooth")[0].evidence == "synonym"
    assert _mentions("laptop black", neutral={1})[0].evidence == "single_word_head"
    assert _mentions("laptop black")[0].evidence == "single_word_head_modifier"


def test_unavailable_category_information_returns_nothing() -> None:
    empty = CategoryExtractor({})
    assert empty.extract(list(token_texts("gaming laptop"))) == []
    assert primary_category([], 0.5) is None
