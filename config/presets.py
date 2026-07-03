"""
Model-selection presets, per TRD Section 12.4 (Model Selection Flags)
and Section 8.2 (LLM Selection Strategy).

Provides predefined configuration profiles for different use cases:
- cost_optimized: Minimize API costs using cheaper models
- quality_optimized: Maximize answer quality using best models
- privacy_optimized: Use local models only, no data leaves the machine
- free_openrouter: Use OpenRouter free tier models with local embeddings
- balanced: Default balanced profile (no changes from defaults)
"""
from __future__ import annotations

from copy import deepcopy
from typing import TypeVar

from config.settings import RAGConfig
from observability.logger import get_logger

logger = get_logger(__name__)

# Type variable for generic config type
T = TypeVar("T", bound=RAGConfig)

# Valid preset names
VALID_PRESETS = {
    "cost_optimized",
    "quality_optimized",
    "privacy_optimized",
    "free_openrouter",
    "balanced",
}


class PresetError(Exception):
    """Raised when preset application fails."""
    pass


def _apply_cost_optimized(cfg: RAGConfig) -> RAGConfig:
    """Apply cost-optimized preset configuration.
    
    Uses cheaper models and local embeddings to minimize API costs.
    """
    logger.info("Applying cost_optimized preset")
    cfg.llm_model_generator = "gpt-3.5-turbo"
    cfg.llm_model_critic = "gpt-3.5-turbo"
    cfg.llm_model_rewriter = "gpt-3.5-turbo"
    cfg.critic_mode = "lenient"
    cfg.embedding_model = "bge-small-en-v1.5"
    cfg.embedding_model_local = True
    cfg.max_retries = 1
    return cfg


def _apply_quality_optimized(cfg: RAGConfig) -> RAGConfig:
    """Apply quality-optimized preset configuration.
    
    Uses best-in-class models for maximum answer quality.
    """
    logger.info("Applying quality_optimized preset")
    cfg.llm_model_generator = "gpt-4-turbo"
    cfg.llm_model_critic = "gpt-4-turbo"
    cfg.llm_model_rewriter = "gpt-4-turbo"
    cfg.critic_mode = "strict"
    cfg.embedding_model = "text-embedding-3-large"
    cfg.max_retries = 2
    return cfg


def _apply_privacy_optimized(cfg: RAGConfig) -> RAGConfig:
    """Apply privacy-optimized preset configuration.
    
    Uses only local models to ensure data never leaves the machine.
    """
    logger.info("Applying privacy_optimized preset")
    cfg.embedding_model = "bge-base-en-v1.5"
    cfg.embedding_model_local = True
    cfg.llm_model_generator = "llama-3.1-70b-instruct"
    cfg.llm_model_critic = "llama-3.1-70b-instruct"
    cfg.llm_model_rewriter = "llama-3.1-70b-instruct"
    cfg.langsmith_enabled = False
    return cfg


def _apply_free_openrouter(cfg: RAGConfig) -> RAGConfig:
    """Apply free OpenRouter preset configuration.
    
    Uses OpenRouter free tier models with local embeddings.
    Requires: pip install sentence-transformers
    
    Note: Model slugs on OpenRouter change often. Verify current free IDs at
    https://openrouter.ai/models?order=pricing-low-to-high before relying on these.
    """
    logger.info("Applying free_openrouter preset")
    cfg.llm_model_generator = "qwen/qwen3-next-80b-a3b-instruct:free"
    cfg.llm_model_critic = "qwen/qwen3-next-80b-a3b-instruct:free"
    cfg.llm_model_rewriter = "qwen/qwen3-next-80b-a3b-instruct:free"
    cfg.critic_mode = "lenient"  # fewer/cheaper LLM calls; free tier is rate-limited
    cfg.embedding_model = "BAAI/bge-small-en-v1.5"
    cfg.embedding_model_local = True  # runs locally via sentence-transformers, $0, no rate limits
    cfg.max_retries = 1  # keep total calls per request low against the daily free cap
    return cfg


def _apply_balanced(cfg: RAGConfig) -> RAGConfig:
    """Apply balanced preset configuration.
    
    This is the default profile, so no changes are needed.
    """
    logger.info("Applying balanced preset (using defaults)")
    return cfg


# Preset application functions mapping
_PRESET_APPLIERS = {
    "cost_optimized": _apply_cost_optimized,
    "quality_optimized": _apply_quality_optimized,
    "privacy_optimized": _apply_privacy_optimized,
    "free_openrouter": _apply_free_openrouter,
    "balanced": _apply_balanced,
}


def apply_preset(cfg: RAGConfig, preset_name: str) -> RAGConfig:
    """Apply a configuration preset to the RAG config.
    
    Per TRD Section 12.4 (Model Selection Flags) and Section 8.2 (LLM Selection Strategy).
    
    Args:
        cfg: Base RAGConfig to modify
        preset_name: Name of the preset to apply (case-insensitive)
        
    Returns:
        Modified RAGConfig with preset values applied
        
    Raises:
        PresetError: If preset_name is not recognized
        
    Example:
        >>> cfg = RAGConfig()
        >>> cfg = apply_preset(cfg, "cost_optimized")
        >>> cfg.llm_model_generator
        'gpt-3.5-turbo'
    """
    # Normalize preset name
    preset_name_lower = preset_name.lower()
    
    # Validate preset name
    if preset_name_lower not in VALID_PRESETS:
        raise PresetError(
            f"Unknown RAG_PRESET '{preset_name}'. "
            f"Choose from: {', '.join(sorted(VALID_PRESETS))}"
        )
    
    # Deep copy to avoid modifying the original
    cfg_copy = deepcopy(cfg)
    
    # Apply the preset
    applier = _PRESET_APPLIERS[preset_name_lower]
    cfg_copy = applier(cfg_copy)
    
    logger.info(
        "Applied preset successfully",
        extra={
            "fields": {
                "preset": preset_name_lower,
                "generator_model": cfg_copy.llm_model_generator,
                "critic_model": cfg_copy.llm_model_critic,
                "embedding_model": cfg_copy.embedding_model,
                "embedding_local": cfg_copy.embedding_model_local,
                "critic_mode": cfg_copy.critic_mode,
                "max_retries": cfg_copy.max_retries,
            }
        },
    )
    
    return cfg_copy
