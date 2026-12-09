"""FastAPI application entrypoint for ExcelRAG."""

from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.analytics import router as analytics_router
from app.api.health import router as health_router
from app.api.ingestion import router as ingestion_router
from app.api.pipeline import router as pipeline_router
from app.api.query import router as query_router
from app.api.records import router as records_router
from app.config import get_settings
from app.database.init_db import init_db
from app.llm.query_parser import get_cached_genai_adapter

if not logging.getLogger().handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Validate configuration, warm DB/LLM clients, and ensure schema exists on startup."""
    settings = get_settings()
    logger.info(
        "Starting %s (env=%s, google_auth_mode=%s, expected_year=%s, gemini_timeout=%.1fs)",
        settings.app_name,
        settings.app_env,
        settings.google_auth_mode,
        settings.expected_year,
        settings.gemini_timeout_seconds,
    )
    try:
        init_db()
    except Exception as exc:
        logger.warning("Database initialization skipped/deferred on startup: %s", exc)

    if settings.gemini_api_key.strip():
        try:
            get_cached_genai_adapter(
                settings.gemini_api_key.strip(),
                timeout_seconds=settings.gemini_timeout_seconds,
            )
        except Exception as exc:
            logger.warning("Gemini client warmup deferred: %s", exc)
    yield


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    settings = get_settings()

    application = FastAPI(
        title=settings.app_name,
        description="Token-Efficient Financial Data Retrieval & Analytics System",
        version="0.1.0",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    application.include_router(health_router)
    application.include_router(ingestion_router)
    application.include_router(records_router)
    application.include_router(query_router)
    application.include_router(analytics_router)
    application.include_router(pipeline_router)
    return application


app = create_app()
