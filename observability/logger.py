"""Thin wrapper around config.logging_config for convenient per-module loggers."""
from config.logging_config import configure_logging, get_logger as _get_logger  # noqa: F401

# Lazy configuration to avoid circular imports
# config.settings -> config.presets -> observability.logger -> config.settings
_configured = False


def _ensure_configured():
    """Ensure logging is configured (lazy initialization)."""
    global _configured
    if not _configured:
        try:
            from config.settings import settings
            configure_logging(settings.logging_level)
            _configured = True
        except Exception:
            # If settings aren't available yet, use default logging
            configure_logging("INFO")
            _configured = True


def get_logger(name: str):
    """Get a logger instance, ensuring logging is configured first.
    
    Args:
        name: Logger name (typically __name__)
        
    Returns:
        Logger instance
    """
    _ensure_configured()
    return _get_logger(name)
