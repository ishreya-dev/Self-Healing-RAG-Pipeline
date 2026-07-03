"""
Optional LangSmith tracing integration.

Per TRD Section 10.3. Disabled by default; enable via LANGSMITH_TRACING=true in .env.

PRIVACY CONSIDERATION (TRD 10.3): LangSmith logs execution data to a third-party
service. Leave disabled for private or sensitive deployments.
"""
from __future__ import annotations

import os

from config.settings import settings
from observability.logger import get_logger

logger = get_logger(__name__)


class LangSmithError(Exception):
    """Raised when LangSmith configuration fails."""
    pass


def maybe_enable_langsmith() -> None:
    """Enable LangSmith tracing if configured in settings.
    
    Per TRD Section 10.3: sets environment variables for LangSmith integration.
    
    Raises:
        LangSmithError: If LangSmith is enabled but required configuration is missing
    """
    if not settings.langsmith_enabled:
        logger.debug("LangSmith tracing is disabled")
        return
    
    try:
        # Set required environment variables for LangChain tracing
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ.setdefault("LANGSMITH_PROJECT", "self-healing-rag")
        
        # Validate API key is set
        if not os.getenv("LANGSMITH_API_KEY"):
            raise LangSmithError(
                "LANGSMITH_TRACING is enabled but LANGSMITH_API_KEY is not set. "
                "Add LANGSMITH_API_KEY to your .env file or disable tracing."
            )
        
        logger.info(
            "LangSmith tracing enabled",
            extra={
                "fields": {
                    "project": os.getenv("LANGSMITH_PROJECT", "self-healing-rag"),
                    "endpoint": os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com"),
                }
            },
        )
        
    except LangSmithError:
        raise
    except Exception as exc:
        logger.error(f"Failed to enable LangSmith tracing: {exc}", exc_info=True)
        raise LangSmithError(f"Failed to enable LangSmith tracing: {exc}") from exc
