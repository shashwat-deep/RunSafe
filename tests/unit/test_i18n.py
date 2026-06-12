"""Message catalog and locale negotiation."""

from runsafe.i18n import DEFAULT_LOCALE, negotiate_locale, translate


def test_translate_default_locale() -> None:
    assert translate("recommendation.low") == "Safe to increase training load up to 10%."


def test_translate_formats_params() -> None:
    message = translate("guardrail.rule.acwr_exceeded", "en", acwr=1.81, threshold=1.5)
    assert "1.81" in message and "1.50" in message


def test_unknown_locale_falls_back_to_english() -> None:
    assert translate("recommendation.low", "fr") == translate("recommendation.low", "en")


def test_partial_locale_falls_back_per_key() -> None:
    # 'es' translates recommendations but not error messages
    assert translate("recommendation.low", "es").startswith("Es seguro")
    assert translate("error.user_not_found", "es", user_id=7) == translate(
        "error.user_not_found", "en", user_id=7
    )


def test_unknown_key_returns_key() -> None:
    assert translate("nonexistent.key") == "nonexistent.key"


def test_bad_params_do_not_raise() -> None:
    assert translate("error.user_not_found", "en") == _raw("error.user_not_found")


def _raw(key: str) -> str:
    from runsafe.i18n import _CATALOG

    return _CATALOG["en"][key]


def test_negotiate_locale() -> None:
    assert negotiate_locale("es-ES,es;q=0.9,en;q=0.8") == "es"
    assert negotiate_locale("fr-FR,fr;q=0.9") == DEFAULT_LOCALE
    assert negotiate_locale(None) == DEFAULT_LOCALE
    assert negotiate_locale("en-US") == "en"
