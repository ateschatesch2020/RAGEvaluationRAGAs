"""Centralized configuration: environment loading, model lists, and constants.

This is the single place that reads environment variables and defines the
OpenRouter model lists used for comparison. No other module should read
os.environ directly.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

OPENROUTER_API_KEY: str = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL: str = "https://openrouter.ai/api/v1"

# Embedding models compared when building the vector DB (one Chroma collection
# per entry). NOTE: OpenRouter's /embeddings endpoint supports a much smaller
# model catalog than its chat-completions endpoint. The open-source entry
# below is a best-guess placeholder -- verify it is actually available on
# OpenRouter's current embeddings model list before running, and edit this
# list if it is not.
EMBEDDING_MODELS: list[str] = [
    "openai/text-embedding-3-small",  # frontier
    "baai/bge-m3",  # open source (verify availability on OpenRouter)
]

# Generation models compared for answering questions from retrieved context.
# Each entry maps a display label to its connection details; all run through
# OpenRouter. "anthropic/claude-3.5-sonnet" was removed -- OpenRouter
# reported "No endpoints found" for it.
GENERATION_MODELS: dict[str, dict[str, str]] = {
    "GPT-4o Mini": {"model": "openai/gpt-4o-mini", "base_url": OPENROUTER_BASE_URL, "api_key": OPENROUTER_API_KEY},
    "GPT-5.4 Nano": {"model": "openai/gpt-5.4-nano", "base_url": OPENROUTER_BASE_URL, "api_key": OPENROUTER_API_KEY},
    "GPT-4.1 Mini": {"model": "openai/gpt-4.1-mini", "base_url": OPENROUTER_BASE_URL, "api_key": OPENROUTER_API_KEY},
    "GPT-5.4 Mini": {"model": "openai/gpt-5.4-mini", "base_url": OPENROUTER_BASE_URL, "api_key": OPENROUTER_API_KEY},
    "minimax/minimax-m2.7": {"model": "minimax/minimax-m2.7", "base_url": OPENROUTER_BASE_URL, "api_key": OPENROUTER_API_KEY},
    "GLM 5.2": {"model": "z-ai/glm-5.2", "base_url": OPENROUTER_BASE_URL, "api_key": OPENROUTER_API_KEY},
    "DeepSeek V4 Flash": {"model": "deepseek/deepseek-v4-flash", "base_url": OPENROUTER_BASE_URL, "api_key": OPENROUTER_API_KEY},
    "Qwen4 35B A3B": {"model": "qwen/qwen4-35b-a3b", "base_url": OPENROUTER_BASE_URL, "api_key": OPENROUTER_API_KEY},
    "Qwen3.6 35B A3B": {"model": "qwen/qwen3.6-35b-a3b", "base_url": OPENROUTER_BASE_URL, "api_key": OPENROUTER_API_KEY},
    "Qwen3.8 Flash": {"model": "qwen/qwen3.8-flash", "base_url": OPENROUTER_BASE_URL, "api_key": OPENROUTER_API_KEY},
    "Qwen3.5 122B A10B": {"model": "qwen/qwen3.5-122b-a10b", "base_url": OPENROUTER_BASE_URL, "api_key": OPENROUTER_API_KEY},
    "DeepSeek V4 Flash 0731": {"model": "deepseek/deepseek-v4-flash-0731", "base_url": OPENROUTER_BASE_URL, "api_key": OPENROUTER_API_KEY},
    "Qwen3.8 27B": {"model": "qwen/qwen3.8-27b", "base_url": OPENROUTER_BASE_URL, "api_key": OPENROUTER_API_KEY},
    "GLM 5.3": {"model": "z-ai/glm-5.3", "base_url": OPENROUTER_BASE_URL, "api_key": OPENROUTER_API_KEY},
    "Gemma 4 31B": {"model": "google/gemma-4-31b-it", "base_url": OPENROUTER_BASE_URL, "api_key": OPENROUTER_API_KEY},
}

# Single fixed model used for the one-time text cleanup pass.
PREPROCESSING_MODEL: str = "openai/gpt-4o-mini"

# Models used internally by RAGAs for testset generation and evaluation.
EVALUATOR_MODEL: str = "openai/gpt-4o-mini"
EVALUATOR_EMBEDDING_MODEL: str = "openai/text-embedding-3-small"

# Languages selectable in the UI for test questions, references, and answers.
LANGUAGES: list[str] = ["English", "German"]

# Number of synthetic question/ground-truth pairs to auto-generate per PDF.
TESTSET_SIZE: int = 8

# Number of retrieved chunks per question.
RETRIEVER_TOP_K: int = 4

CHROMA_PERSIST_ROOT: Path = Path("chroma_db")
UPLOAD_DIR: Path = Path("uploaded_pdfs")
REPORTS_DIR: Path = Path("reports")


def load_and_validate_config() -> None:
    """Validate that required environment variables are set, raising a clear error if not."""
    if not OPENROUTER_API_KEY:
        raise RuntimeError(
            "OPENROUTER_API_KEY is not set. Copy .env.example to .env and fill in your key."
        )
