"""Phase 6 Streamlit frontend, run headless with ``streamlit.testing`` against the API.

The page's HTTP client is pointed at the in-process FastAPI app (``TestClient``) or at
a transport that refuses connections; no server, index or model is started.
"""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from src.api import client as api_client
from src.api.main import create_app
from src.utils.config import AppConfig
from tests.api_fixtures import FakeRanker, make_service

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest

APP = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"


def _use_backend(monkeypatch: pytest.MonkeyPatch, http: httpx.Client) -> None:
    real = api_client.DiscovrClient

    def factory(base_url: str | None = None, **_: object) -> api_client.DiscovrClient:
        return real("http://testserver", client=http)

    monkeypatch.setattr(api_client, "DiscovrClient", factory)


def _app() -> AppTest:
    at = AppTest.from_file(str(APP), default_timeout=30)
    at.run()
    assert not at.exception, at.exception
    return at


def _search(at: AppTest, query: str) -> AppTest:
    at.text_input[0].input(query)
    at.button[0].click()
    at.run()
    assert not at.exception, at.exception
    return at


def _texts(elements: object) -> str:
    return " ".join(str(e.value) for e in elements)  # type: ignore[attr-defined]


def test_search_results_and_summary_are_rendered(
    config: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    _use_backend(monkeypatch, TestClient(create_app(make_service(config))))
    at = _app()
    assert at.title[0].value == "DISCOVR"
    assert list(at.selectbox(key="locale").options) == [
        "English (US)",
        "Spanish (ES)",
        "Japanese (JP)",
    ]
    assert "Status: ok" in _texts(at.sidebar.success)
    users = at.selectbox(key="user_us").options
    assert users[0] == "Anonymous (no user)" and len(users) == 4
    _search(at, "headphones under $50")
    markdown = _texts(at.markdown)
    assert "1. Product 1" in markdown and "10. Product 10" in markdown
    assert "11. Product 11" not in markdown  # top 10 only
    assert "Query processed" in markdown and "headphones" in markdown
    assert "Non-personalised XGBoost" in markdown and "Personalisation not applied" in markdown
    captions = _texts(at.caption)
    assert "no prices" in captions and "SIMULATED" in captions


def test_selected_simulated_user_is_sent_to_the_backend(
    config: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    ranker = FakeRanker()
    _use_backend(monkeypatch, TestClient(create_app(make_service(config, ranker))))
    at = _app()
    at.selectbox(key="locale").select("es").run()
    selector = at.selectbox(key="user_es")
    selector.select_index(1).run()
    _search(at, "auriculares")
    assert ranker.calls[-1]["user_id"] == "sim-es-00001" and ranker.calls[-1]["locale"] == "es"
    assert "Personalisation applied" in _texts(at.markdown)


def test_empty_results_show_a_helpful_message(
    config: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = make_service(config, FakeRanker(results=[]))
    _use_backend(monkeypatch, TestClient(create_app(service)))
    at = _search(_app(), "qwertyuiop")
    assert "No products found" in _texts(at.info)


def test_blank_query_asks_for_input(config: AppConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    ranker = FakeRanker()
    _use_backend(monkeypatch, TestClient(create_app(make_service(config, ranker))))
    at = _search(_app(), "   ")
    assert "Enter a search query" in _texts(at.warning)
    assert ranker.calls == []


def test_unreachable_backend_shows_a_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    _use_backend(monkeypatch, httpx.Client(transport=httpx.MockTransport(refuse)))
    at = _app()
    assert "API not reachable" in _texts(at.sidebar.error)
    assert at.selectbox(key="user_us").options == ["Anonymous (no user)"]
    at = _search(at, "usb cable")
    assert "not reachable" in _texts(at.error)
