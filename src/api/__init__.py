"""Phase 6 serving: FastAPI search API over the existing Phase 2-5 pipeline.

* :mod:`src.api.main` - application factory and ``app`` (``python -m src.api.main``)
* :mod:`src.api.routes` - ``GET /health``, ``GET /users``, ``POST /search``
* :mod:`src.api.dependencies` - :class:`SearchService`, loaded once at startup
* :mod:`src.api.schemas` - request / response models
* :mod:`src.api.client` - small HTTP client used by the Streamlit frontend

Nothing is imported here, so the frontend can use :mod:`src.api.client` without
installing FastAPI or the ML stack.
"""
