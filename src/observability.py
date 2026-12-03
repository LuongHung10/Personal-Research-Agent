from __future__ import annotations

import logging
import os
import sys
from typing import Any

from src.config import settings

logger = logging.getLogger(__name__)

_tracing_enabled = False


def setup_logging() -> None:
    """Log to stderr (stdout is reserved for the MCP stdio servers)."""
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s"))
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(settings.log_level.upper())
    for noisy in ("httpx", "httpcore", "psycopg", "urllib3", "mcp"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def setup_tracing() -> bool:
    """Enable Langfuse when both LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are set.

    The Langfuse SDK reads its config from environment variables, so the values
    loaded from .env are exported here.
    """
    global _tracing_enabled
    _tracing_enabled = False
    if not (settings.langfuse_public_key and settings.langfuse_secret_key):
        return False
    os.environ["LANGFUSE_PUBLIC_KEY"] = settings.langfuse_public_key
    os.environ["LANGFUSE_SECRET_KEY"] = settings.langfuse_secret_key
    os.environ["LANGFUSE_HOST"] = os.environ["LANGFUSE_BASE_URL"] = settings.langfuse_host
    try:
        import langfuse.langchain  # noqa: F401  (fail early if the package is missing)
    except ImportError:
        logger.warning("Langfuse keys are set but the 'langfuse' package is not installed")
        return False
    _tracing_enabled = True
    logger.info("Langfuse tracing enabled (host=%s)", settings.langfuse_host)
    return True


def run_config(
    name: str,
    *,
    session_id: str | None = None,
    user_id: str | None = None,
    tags: list[str] | None = None,
    **metadata: Any,
) -> dict[str, Any]:
    """Config for `graph.ainvoke(..., config=run_config("research"))`.

    Adds a fresh Langfuse callback handler per run (one run = one trace) when tracing is on.
    """
    config: dict[str, Any] = {"run_name": name, "recursion_limit": 40, "metadata": dict(metadata)}
    if _tracing_enabled:
        from langfuse.langchain import CallbackHandler

        config["callbacks"] = [CallbackHandler()]
        for key, value in (("session_id", session_id), ("user_id", user_id), ("tags", tags)):
            if value:
                config["metadata"][f"langfuse_{key}"] = value
    return config


def _langfuse_call(method: str) -> None:
    if _tracing_enabled:
        try:
            from langfuse import get_client

            getattr(get_client(), method)()
        except Exception:  # noqa: BLE001
            logger.exception("Langfuse %s failed", method)


def flush_tracing() -> None:
    """Send buffered traces now (end of scripts and evals)."""
    _langfuse_call("flush")


def shutdown_tracing() -> None:
    _langfuse_call("shutdown")


def init() -> None:
    """Call once at process start."""
    setup_logging()
    setup_tracing()