"""
Central runtime configuration for the Self-Healing RAG System.
Mirrors TRD Section 12.1 (RAG_CONFIG) and 12.3 (LOGGING_CONFIG).

Values are loaded from environment variables (.env) with sane defaults,
then optionally overridden by a preset (config/presets.py).
"""
import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


@dataclass
class RAGConfig:
    # ---- LLM Provider Configuration ----
    llm_priority: str = "groq,ollama,openrouter"
    groq_model: str = "llama-3.3-70b-versatile"
    ollama_model: str = "qwen3:8b"
    openrouter_model: str = "qwen/qwen3-next-80b-a3b-instruct:free"
    
    # ---- Retrieval ----
    embedding_provider: str = "local"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_model_local: bool = True
    top_k: int = 5
    similarity_threshold: float = 0.0

    # ---- Generation ----
    llm_model_generator: str = "groq:llama-3.3-70b-versatile"
    generator_temperature: float = 0.3
    generator_max_tokens: int = 500

    # ---- Critique ----
    llm_model_critic: str = "groq:llama-3.3-70b-versatile"
    critic_mode: str = "balanced"  # strict | balanced | lenient
    critic_temperature: float = 0.0
    critic_max_tokens: int = 300
    heuristic_prefilter_enabled: bool = True
    heuristic_similarity_threshold_high: float = 0.65
    heuristic_similarity_threshold_low: float = 0.45

    # ---- Query Rewriting ----
    llm_model_rewriter: str = "groq:llama-3.3-70b-versatile"
    rewriter_temperature: float = 0.5
    rewriter_max_tokens: int = 100

    # ---- Retry & Control ----
    max_retries: int = 2
    query_similarity_threshold_loop_prevention: float = 0.9

    # ---- Observability ----
    logging_level: str = "INFO"
    trace_enabled: bool = True
    langsmith_enabled: bool = False

    # ---- Knowledge Base ----
    faiss_index_path: str = "data/faiss_index.bin"
    chunk_store_path: str = "data/chunk_store.pkl"

    # ---- API & Timeouts ----
    llm_call_timeout_seconds: int = 30
    faiss_query_timeout_seconds: int = 5
    host: str = "0.0.0.0"
    port: int = 8000
    debug: bool = False


def load_config() -> RAGConfig:
    cfg = RAGConfig(
        llm_priority=os.getenv("LLM_PRIORITY", "groq,ollama,openrouter"),
        groq_model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
        ollama_model=os.getenv("OLLAMA_MODEL", "qwen3:8b"),
        openrouter_model=os.getenv("OPENROUTER_MODEL", "qwen/qwen3-next-80b-a3b-instruct:free"),
        embedding_provider=os.getenv("EMBEDDING_PROVIDER", "local"),
        embedding_model=os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"),
        embedding_model_local=os.getenv("EMBEDDING_MODEL_LOCAL", "true").lower() == "true",
        faiss_index_path=os.getenv("FAISS_INDEX_PATH", "data/faiss_index.bin"),
        chunk_store_path=os.getenv("CHUNK_STORE_PATH", "data/chunk_store.pkl"),
        logging_level=os.getenv("LOG_LEVEL", "INFO"),
        langsmith_enabled=os.getenv("LANGSMITH_TRACING", "false").lower() == "true",
    )

    preset_name = os.getenv("RAG_PRESET")
    if preset_name:
        # Lazy import to avoid circular dependency
        # config.presets -> observability.logger -> config.settings
        from config.presets import apply_preset
        cfg = apply_preset(cfg, preset_name)

    return cfg


settings = load_config()
