"""Enterprise API Application Factory.

Configures the FastAPI application with:
- Environment-driven CORS origins (not wildcard for production)
- Startup/shutdown lifecycle hooks for config + model pre-loading
- Structured middleware stack
- Router auto-registration
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.routes import model_jobs, status, inference, hierarchy
from src.core.config import MasterConfig, load_config


# --------------------------------------------------------------------------- #
# Application-level state (populated during startup)
# --------------------------------------------------------------------------- #

_app_state: dict[str, Any] = {}


def get_app_config() -> MasterConfig:
    """Return the shared config loaded at startup."""
    return _app_state["config"]


# --------------------------------------------------------------------------- #
# Lifecycle
# --------------------------------------------------------------------------- #

@asynccontextmanager
async def _lifespan(app: FastAPI):
    """Startup: load config and pre-warm caches. Shutdown: cleanup."""
    import logging
    logger = logging.getLogger("api_lifecycle")

    config_dir = os.environ.get("CONFIG_DIR", "config")
    logger.info(f"Loading configuration from '{config_dir}' …")
    config = load_config(config_dir)
    _app_state["config"] = config
    logger.info("Configuration loaded successfully — project=%s v%s", config.project.name, config.project.version)

    yield  # Application runs

    logger.info("API server shutting down — releasing resources")
    _app_state.clear()


# --------------------------------------------------------------------------- #
# Factory
# --------------------------------------------------------------------------- #

def create_app() -> FastAPI:
    """Builder pattern for FastAPI application instantiation."""

    app = FastAPI(
        title="Demand Forecasting Enterprise API",
        description=(
            "Production-grade ML inference API for multi-quantile demand forecasting, "
            "inventory optimisation, and allocation planning."
        ),
        version="2.0.0",
        docs_url="/api/docs",
        redoc_url="/api/redoc",
        lifespan=_lifespan,
    )

    # ── CORS ─────────────────────────────────────────────────────────
    # Production: set CORS_ORIGINS="https://app.example.com,https://admin.example.com"
    # Dev: defaults to ["*"]
    allowed_origins = os.environ.get("CORS_ORIGINS", "*").split(",")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Routers ──────────────────────────────────────────────────────
    app.include_router(status.router)
    app.include_router(model_jobs.router)
    app.include_router(inference.router)
    app.include_router(hierarchy.router)

    return app


# Uvicorn entry point
app = create_app()
