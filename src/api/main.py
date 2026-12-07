"""DISCOVR FastAPI application.

Run locally (from the project root, with the virtual environment active)::

    python -m src.api.main                      # host/port from configs/config.yaml (api.*)
    uvicorn src.api.main:app --port 8000        # equivalent

The search pipeline is loaded once, in the application lifespan, before the server
accepts requests (about a minute on a laptop with all three locales preloaded).
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from src import __version__
from src.api.dependencies import SearchService
from src.api.routes import router
from src.utils.config import get_config
from src.utils.logger import get_logger, setup_logging

logger = get_logger(__name__)


def _load_default_service() -> SearchService:
    config = get_config()
    setup_logging(config.logging)
    return SearchService.load(config)


def create_app(
    service: SearchService | None = None,
    *,
    loader: Callable[[], SearchService] = _load_default_service,
) -> FastAPI:
    """Build the application; ``service`` (tests) skips loading at startup."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if app.state.service is None:
            app.state.service = await run_in_threadpool(loader)
        yield

    app = FastAPI(
        title="DISCOVR Search API",
        version=__version__,
        description=(
            "Marketplace product search: Phase 2 query understanding, Phase 4 hybrid "
            "(BM25 + semantic) retrieval and Phase 5 XGBoost re-ranking with cold-start "
            "fallback. Users are simulated."
        ),
        lifespan=lifespan,
    )
    app.state.service = service
    app.include_router(router)

    @app.exception_handler(RequestValidationError)
    async def _invalid_request(_: Request, exc: RequestValidationError) -> JSONResponse:
        errors = [
            {
                "field": ".".join(str(p) for p in err.get("loc", ()) if p != "body") or "body",
                "message": str(err.get("msg", "invalid value")),
            }
            for err in exc.errors()
        ]
        return JSONResponse(
            status_code=422, content={"detail": "Invalid request", "errors": errors}
        )

    @app.exception_handler(Exception)
    async def _unexpected(_: Request, exc: Exception) -> JSONResponse:
        logger.error("Unhandled error", exc_info=exc)  # details stay in the server log
        return JSONResponse(status_code=500, content={"detail": "Internal server error"})

    return app


app = create_app()


def main() -> None:
    """Start Uvicorn with ``api.host`` / ``api.port`` from the configuration."""
    import uvicorn

    cfg = get_config().api
    uvicorn.run("src.api.main:app", host=cfg.host, port=cfg.port, reload=cfg.reload)


if __name__ == "__main__":
    main()
