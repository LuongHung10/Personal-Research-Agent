from __future__ import annotations

import functools
import inspect
import json
import logging
import os
import sys
import time
from typing import Any, Callable

from src.config import settings

logger = logging.getLogger(__name__)

_configured = False
_tracing_enabled = False


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def setup_logging() -> None:
    """Configure root logging once. Logs go to stderr (stdout is reserved for
    MCP stdio servers)."""
    global _configured
    if _configured:
        return
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(
        JsonFormatter()
        if settings.log_json
        else logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    )
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(settings.log_level.upper())
    for noisy in ("httpx", "httpcore", "psycopg", "urllib3", "mcp"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    _configured = True


# --------------------------------------------------------------------------- #
# Langfuse
# --------------------------------------------------------------------------- #
def setup_tracing() -> bool:
    """Enable Langfuse tracing when LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are set.

    The Langfuse SDK reads its configuration from environment variables, so the
    values loaded from .env are exported here. Returns True when tracing is on.
    """
    global _tracing_enabled
    if not (settings.langfuse_public_key and settings.langfuse_secret_key):
        _tracing_enabled = False
        return False
    os.environ["LANGFUSE_PUBLIC_KEY"] = settings.langfuse_public_key
    os.environ["LANGFUSE_SECRET_KEY"] = settings.langfuse_secret_key
    os.environ["LANGFUSE_HOST"] = settings.langfuse_host
    os.environ["LANGFUSE_BASE_URL"] = settings.langfuse_host
    try:
        import langfuse.langchain  # noqa: F401  (fail early if the package is missing)
    except ImportError:
        logger.warning("Langfuse keys are set but the 'langfuse' package is not installed")
        _tracing_enabled = False
        return False
    _tracing_enabled = True
    logger.info("Langfuse tracing enabled (host=%s)", settings.langfuse_host)
    return True


def tracing_enabled() -> bool:
    return _tracing_enabled


def run_config(
    name: str,
    *,
    session_id: str | None = None,
    user_id: str | None = None,
    tags: list[str] | None = None,
    **metadata: Any,
) -> dict[str, Any]:
    """Config for `graph.ainvoke(..., config=run_config("research"))`.

    Adds a fresh Langfuse callback handler (one per run, so each run is one
    trace) when tracing is enabled. Always sets the run name and recursion limit.
    """
    meta: dict[str, Any] = dict(metadata)
    config: dict[str, Any] = {"run_name": name, "recursion_limit": 40, "metadata": meta}
    if _tracing_enabled:
        from langfuse.langchain import CallbackHandler

        config["callbacks"] = [CallbackHandler()]
        if session_id:
            meta["langfuse_session_id"] = session_id
        if user_id:
            meta["langfuse_user_id"] = user_id
        if tags:
            meta["langfuse_tags"] = tags
    return config


def flush_tracing() -> None:
    """Send buffered traces now (call at the end of scripts and evals)."""
    if _tracing_enabled:
        try:
            from langfuse import get_client

            get_client().flush()
        except Exception:  # noqa: BLE001
            logger.exception("Langfuse flush failed")


def shutdown_tracing() -> None:
    if _tracing_enabled:
        try:
            from langfuse import get_client

            get_client().shutdown()
        except Exception:  # noqa: BLE001
            logger.exception("Langfuse shutdown failed")


# --------------------------------------------------------------------------- #
# Misc
# --------------------------------------------------------------------------- #
def get_logger(name: str) -> logging.Logger:
    setup_logging()
    return logging.getLogger(name)


def timed(name: str | None = None) -> Callable:
    """Decorator that logs the duration of a sync or async function."""

    def decorator(fn: Callable) -> Callable:
        label = name or fn.__qualname__
        log = logging.getLogger("timing")

        if inspect.iscoroutinefunction(fn):

            @functools.wraps(fn)
            async def async_wrapper(*args: Any, **kwargs: Any):
                start = time.perf_counter()
                try:
                    return await fn(*args, **kwargs)
                finally:
                    log.info("%s took %.2fs", label, time.perf_counter() - start)

            return async_wrapper

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any):
            start = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                log.info("%s took %.2fs", label, time.perf_counter() - start)

        return wrapper

    return decorator


def init() -> None:
    """Call once at process start."""
    setup_logging()
    setup_tracing()