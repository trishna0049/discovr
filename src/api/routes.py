"""HTTP endpoints: ``GET /health``, ``GET /users`` and ``POST /search``."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import JSONResponse

from src.api.dependencies import (
    InvalidSearchError,
    SearchService,
    ServiceUnavailableError,
    get_service,
)
from src.api.schemas import (
    ErrorResponse,
    HealthResponse,
    Locale,
    SearchRequest,
    SearchResponse,
    UsersResponse,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter()
Service = Annotated[SearchService, Depends(get_service)]

ERRORS = {
    422: {"model": ErrorResponse, "description": "Invalid request"},
    500: {"model": ErrorResponse, "description": "Internal error (details are only logged)"},
    503: {"model": ErrorResponse, "description": "Component unavailable"},
}


@router.get(
    "/health",
    response_model=HealthResponse,
    responses={503: {"model": HealthResponse, "description": "Search unavailable"}},
)
def health(service: Service) -> JSONResponse:
    """Component availability as verified at startup (HTTP 503 when nothing can search)."""
    report = service.health()
    code = 503 if report.status == "unavailable" else 200
    return JSONResponse(status_code=code, content=report.model_dump(mode="json"))


@router.get("/users", response_model=UsersResponse, responses=ERRORS)
def users(service: Service, locale: Annotated[Locale | None, Query()] = None) -> UsersResponse:
    """Simulated users that can be selected for personalised search."""
    return UsersResponse(
        users=service.list_users(locale),
        min_history_interactions=service.config.personalization.min_history_interactions,
    )


@router.post("/search", response_model=SearchResponse, responses=ERRORS)
def search(request: SearchRequest, service: Service) -> SearchResponse:
    """Query understanding -> hybrid retrieval -> personalised ranking -> top results."""
    try:
        return service.search(request.query, request.locale, request.user_id)
    except InvalidSearchError as exc:  # configured limits (query length)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ServiceUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
