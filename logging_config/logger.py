"""structlog configuration for JSON-line logging."""
import structlog
import logging
import os
from pathlib import Path
from config.settings import settings


def _ensure_log_file() -> None:
    Path(settings.query_log_path).parent.mkdir(parents=True, exist_ok=True)


def configure_logging() -> None:
    _ensure_log_file()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    structlog.configure(
        processors=[
            structlog.stdlib.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(logging.DEBUG),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
    )


def get_logger(name: str = "tracerag") -> structlog.BoundLogger:
    return structlog.get_logger(name)


def log_query_event(event: dict) -> None:
    """Appends a query event dict as a JSON line to the audit log file."""
    import json
    _ensure_log_file()
    with open(settings.query_log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")
