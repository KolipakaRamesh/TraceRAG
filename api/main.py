"""FastAPI application: lifespan, CORS, route registration."""
import os
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from api.middleware import register_exception_handlers
from api.routes import upload, query, chunks
from logging_config.logger import configure_logging, get_logger
from services.vector_store import load_index

logger = get_logger(__name__)


def _configure_langsmith() -> None:
    """
    Propagates LangSmith settings from Pydantic config → OS env vars.
    The langsmith SDK auto-enables tracing when LANGSMITH_TRACING=true is set.
    """
    from config.settings import settings  # local import to avoid circular refs
    if settings.langsmith_tracing:
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGSMITH_ENDPOINT"] = settings.langsmith_endpoint
        os.environ["LANGSMITH_API_KEY"] = settings.langsmith_api_key
        os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project
        logger.info(
            "langsmith_tracing_enabled",
            project=settings.langsmith_project,
            endpoint=settings.langsmith_endpoint,
        )
    else:
        logger.info("langsmith_tracing_disabled")


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging()
    _configure_langsmith()
    load_index()  # warm FAISS on startup
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="TraceRAG",
        description="Production-ready local RAG system — Phi + FAISS + nomic-embed-text",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    register_exception_handlers(app)

    app.include_router(upload.router, prefix="/api", tags=["Upload"])
    app.include_router(query.router, prefix="/api", tags=["Query"])
    app.include_router(chunks.router, prefix="/api", tags=["Chunks"])

    @app.get("/health", tags=["Health"])
    async def health():
        return {"status": "ok", "service": "TraceRAG"}

    @app.get("/", include_in_schema=False)
    async def root():
        return RedirectResponse(url="/ui/index.html")

    app.mount("/ui", StaticFiles(directory="static"), name="static")

    return app


app = create_app()
