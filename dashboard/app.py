"""DISCOVR Streamlit frontend: search UI over the FastAPI backend.

Run from the project root (the API must be running, see README "Phase 6")::

    streamlit run dashboard/app.py

The backend URL comes from ``DISCOVR_API_URL`` (default ``http://127.0.0.1:8000``).
The page only calls the API; it loads no models or indexes itself.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # allow `streamlit run dashboard/app.py` without an install
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from src.api import client as api_client  # noqa: E402

LOCALES = {"us": "English (US)", "es": "Spanish (ES)", "jp": "Japanese (JP)"}
PLACEHOLDERS = {"us": "wireless earbuds", "es": "auriculares bluetooth", "jp": "ワイヤレスイヤホン"}
METHODS = {
    "personalized": "Personalised XGBoost (model B)",
    "non_personalized": "Non-personalised XGBoost (model A)",
    "hybrid_rrf": "Hybrid RRF order (no re-ranking)",
}
SOURCES = {
    "bm25_original": "BM25",
    "bm25_corrected": "BM25 (corrected)",
    "semantic_original": "Semantic",
    "semantic_corrected": "Semantic (corrected)",
}
ANONYMOUS = ""


def get_client() -> api_client.DiscovrClient:
    """API client for the configured backend URL."""
    return api_client.DiscovrClient(api_client.default_api_url())


def users_for(client: api_client.DiscovrClient, locale: str) -> list[dict[str, Any]] | None:
    """Simulated users of ``locale`` (cached per session); ``None`` if unavailable."""
    cache = st.session_state.setdefault("users", {})
    if locale not in cache:
        try:
            cache[locale] = client.users(locale)
        except (api_client.BackendUnavailableError, api_client.BackendError):
            return None
    return cache[locale]


def user_label(user: dict[str, Any] | None) -> str:
    """Selector label: id, segment and observable history size."""
    if user is None:
        return "Anonymous (no user)"
    eligible = "" if user["personalisation_eligible"] else " - baseline ranking"
    return (
        f"{user['user_id']} · {user['segment']} · "
        f"{user['history_interactions']} interactions{eligible}"
    )


def render_sidebar(client: api_client.DiscovrClient) -> None:
    """Backend status and what the app does (and does not) claim."""
    with st.sidebar:
        st.header("Backend")
        st.caption(client.base_url)
        try:
            health = client.health()
        except api_client.BackendUnavailableError:
            st.error("API not reachable")
            health = None
        except api_client.BackendError as exc:
            st.error(f"Health check failed: {exc.message()}")
            health = None
        if health:
            status = health.get("status", "unknown")
            show = {"ok": st.success, "degraded": st.warning}.get(status, st.error)
            show(f"Status: {status}")
            locales = health.get("locales", {})
            st.caption(" · ".join(f"{loc}: {info.get('status')}" for loc, info in locales.items()))
            problems = {
                name: info
                for name, info in health.get("components", {}).items()
                if info.get("status") != "ok"
            }
            for name, info in problems.items():
                st.caption(f"{name}: {info.get('status')} - {info.get('detail') or ''}")
        st.header("About")
        st.markdown(
            "Query understanding → hybrid retrieval (BM25 + multilingual E5) → "
            "XGBoost re-ranking with cold-start fallback.\n\n"
            "- Users and their histories are **simulated**.\n"
            "- In offline evaluation the personalised and non-personalised rankers "
            "performed about the same overall; personalisation is shown here as a "
            "demonstration, not as a proven relevance gain.\n"
            "- The catalogue has no prices or images, so none are shown."
        )


def render_summary(result: dict[str, Any]) -> None:
    """Compact search summary."""
    query = result["query"]
    with st.container(border=True):
        c1, c2, c3, c4, c5 = st.columns([3, 2, 1.3, 3, 1.4])
        c1.markdown(f"**Query processed**  \n{query['retrieval_query'] or '(empty)'}")
        c2.markdown(f"**Locale**  \n{LOCALES.get(result['locale'], result['locale'])}")
        c3.markdown(f"**Candidates**  \n{result['candidates_retrieved']}")
        personalised = "applied" if result["personalization_applied"] else "not applied"
        c4.markdown(
            f"**Ranking**  \n{METHODS.get(result['ranking_method'], result['ranking_method'])}"
            f"  \nPersonalisation {personalised}"
        )
        c5.markdown(f"**Latency**  \n{result['processing_time_ms']:.0f} ms")
        notes = []
        if query.get("corrected_query_variant"):
            notes.append(f"Also searched the corrected query “{query['corrected_query_variant']}”.")
        if query.get("price_filter"):
            notes.append(query["price_filter"]["note"])
        if result.get("fallback_reason"):
            notes.append(f"Ranking note: {result['fallback_reason']}.")
        for note in notes:
            st.caption(note)


def render_results(result: dict[str, Any]) -> None:
    """Ranked products, or an empty state."""
    results = result["results"]
    if not results:
        st.info(
            f"No products found for “{result['query']['original_query']}”. "
            "Try fewer or different words, or another locale."
        )
        return
    score_name = {"xgboost": "XGBoost score", "rrf": "RRF score"}
    for item in results:
        with st.container(border=True):
            left, right = st.columns([5, 1.4])
            left.markdown(f"**{item['rank']}. {item['title'] or '(untitled product)'}**")
            brand = item.get("brand") or "brand not listed"
            found = " · ".join(
                f"{SOURCES.get(name, name)} #{src['rank']}"
                for name, src in item.get("retrieval_sources", {}).items()
            )
            left.caption(f"{brand} · {item['product_id']} · found by {found}")
            right.markdown(f"{score_name[item['score_type']]}  \n**{item['score']:.4f}**")
            right.caption(f"hybrid rank {item['rrf_rank']}")


def main() -> None:
    """Page entry point."""
    st.set_page_config(page_title="DISCOVR", page_icon="🔎", layout="wide")
    client = get_client()
    render_sidebar(client)

    st.title("DISCOVR")
    st.caption("Personalised marketplace product discovery · English, Spanish and Japanese")

    col_locale, col_user = st.columns([1, 2])
    locale = col_locale.selectbox(
        "Locale", list(LOCALES), format_func=LOCALES.__getitem__, key="locale"
    )
    users = users_for(client, locale)
    options: list[dict[str, Any] | None] = [None, *(users or [])]
    user = col_user.selectbox(
        "Simulated user (optional)", options, format_func=user_label, key=f"user_{locale}"
    )
    if users is None:
        col_user.caption("Simulated users could not be loaded; searching anonymously.")

    with st.form("search"):
        col_q, col_btn = st.columns([5, 1], vertical_alignment="bottom")
        query = col_q.text_input("Search", placeholder=f"e.g. {PLACEHOLDERS[locale]}")
        submitted = col_btn.form_submit_button("Search", width="stretch")

    if submitted:
        st.session_state.pop("result", None)
        if not query.strip():
            st.warning("Enter a search query.")
        else:
            try:
                with st.spinner("Searching..."):
                    st.session_state["result"] = client.search(
                        query, locale, None if user is None else user["user_id"]
                    )
            except api_client.BackendUnavailableError:
                st.error(
                    f"The DISCOVR API is not reachable at {client.base_url}. Start the backend "
                    "(`python -m src.api.main`) or set DISCOVR_API_URL, then try again."
                )
            except api_client.BackendError as exc:
                show = st.warning if exc.status_code == 422 else st.error
                show(f"Search failed ({exc.status_code}): {exc.message()}")

    result = st.session_state.get("result")
    if result:
        render_summary(result)
        render_results(result)
        st.caption(result.get("notice", ""))


main()
