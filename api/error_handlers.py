"""
API-layer error handling, per TRD Section 3.3 (Explicit fallback exits:
'Any unhandled exception: caught at API layer; return error response').
"""
from fastapi import Request
from fastapi.responses import JSONResponse

from observability.logger import get_logger

logger = get_logger(__name__)


async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.error(
        f"Unhandled exception on {request.url.path}: {exc}",
        exc_info=exc,
        extra={"fields": {"path": str(request.url.path)}},
    )
    return JSONResponse(
        status_code=500,
        content={
            "status": "ERROR",
            "answer": None,
            "error": "An internal error occurred while processing your request.",
        },
    )
