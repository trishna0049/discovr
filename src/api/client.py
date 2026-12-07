"""Minimal HTTP client for the DISCOVR API (used by the Streamlit frontend).

Depends only on ``httpx`` so the frontend does not need FastAPI or the ML stack. Any
``httpx.Client`` can be passed in, including FastAPI's ``TestClient`` in tests.
"""

from __future__ import annotations

import os
from typing import Any

import httpx

DEFAULT_API_URL = "http://127.0.0.1:8000"
API_URL_ENV = "DISCOVR_API_URL"


def default_api_url() -> str:
    """``DISCOVR_API_URL`` or the local default."""
    return (os.getenv(API_URL_ENV) or DEFAULT_API_URL).rstrip("/")


class BackendUnavailableError(RuntimeError):
    """The API could not be reached (not running, wrong URL, or timed out)."""


class BackendError(RuntimeError):
    """The API answered with an error status."""

    def __init__(self, status_code: int, detail: str, errors: list[dict[str, Any]] | None = None):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail
        self.errors = errors or []

    def message(self) -> str:
        """Readable message including field errors."""
        if not self.errors:
            return self.detail
        fields = "; ".join(f"{e.get('field')}: {e.get('message')}" for e in self.errors)
        return f"{self.detail} ({fields})"


class DiscovrClient:
    """Thin wrapper over the three endpoints."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        client: httpx.Client | None = None,
        timeout: float = 60.0,
    ) -> None:
        self.base_url = (base_url or default_api_url()).rstrip("/")
        self._client = client or httpx.Client(base_url=self.base_url, timeout=timeout)

    def _request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        try:
            return self._client.request(method, path, **kwargs)
        except httpx.TransportError as exc:  # connection refused, DNS, timeout, ...
            raise BackendUnavailableError(
                f"Cannot reach the DISCOVR API at {self.base_url} ({type(exc).__name__})"
            ) from exc

    @staticmethod
    def _json(response: httpx.Response, *, allow: tuple[int, ...] = ()) -> dict[str, Any]:
        try:
            body = response.json()
        except ValueError:
            body = {"detail": response.text[:200] or response.reason_phrase}
        if response.is_success or response.status_code in allow:
            return body
        detail = body.get("detail") if isinstance(body, dict) else None
        errors = body.get("errors") if isinstance(body, dict) else None
        raise BackendError(response.status_code, str(detail or "request failed"), errors)

    def health(self) -> dict[str, Any]:
        """Health report (also returned when the API answers 503 'unavailable')."""
        return self._json(self._request("GET", "/health"), allow=(503,))

    def users(self, locale: str | None = None) -> list[dict[str, Any]]:
        """Simulated users, optionally for one locale."""
        params = {"locale": locale} if locale else None
        return self._json(self._request("GET", "/users", params=params))["users"]

    def search(self, query: str, locale: str, user_id: str | None = None) -> dict[str, Any]:
        """Run one search."""
        payload = {"query": query, "locale": locale, "user_id": user_id}
        return self._json(self._request("POST", "/search", json=payload))
