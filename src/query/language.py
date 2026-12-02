"""Lightweight, explainable language resolution.

No language-identification model is used. The marketplace locale is the primary
signal (ESCI queries always carry one: us -> en, es -> es, jp -> ja), and the
writing system is used to check it:

* the locale's language is used, and marked *confident* when the script agrees
  (Latin-only text for en/es; kana or kanji present for ja);
* without a locale, kana means Japanese; anything else is the configured default
  (``und`` by default), because English and Spanish cannot be told apart reliably
  from short queries without a model.

Language-specific transformations (typo correction) only run when the result is
confident, so uncertain input is left untouched.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.query.tokenize import has_japanese, has_kana

SOURCE_LOCALE, SOURCE_SCRIPT, SOURCE_DEFAULT = "locale", "script", "default"


@dataclass(frozen=True)
class LanguageResult:
    """Resolved language, where it came from, and whether it is trustworthy."""

    language: str
    source: str
    confident: bool


def resolve_language(
    text: str, locale: str | None, locale_languages: dict[str, str], default_language: str
) -> LanguageResult:
    """Resolve the language of a normalised query.

    Args:
        text: Normalised query text.
        locale: Marketplace locale (``us``/``es``/``jp``) or ``None``.
        locale_languages: Locale -> language code from configuration.
        default_language: Language used when nothing else is decisive.
    """
    japanese = has_japanese(text)
    if locale is not None and locale in locale_languages:
        language = locale_languages[locale]
        confident = japanese if language == "ja" else not japanese
        return LanguageResult(language, SOURCE_LOCALE, bool(text) and confident)
    if has_kana(text):
        return LanguageResult("ja", SOURCE_SCRIPT, True)
    return LanguageResult(default_language, SOURCE_DEFAULT, False)
