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
    "GPT-4o Mini (undisclosed)": {"model": "openai/gpt-4o-mini", "base_url": OPENROUTER_BASE_URL, "api_key": OPENROUTER_API_KEY},
    "GPT-5.4 Nano (undisclosed)": {"model": "openai/gpt-5.4-nano", "base_url": OPENROUTER_BASE_URL, "api_key": OPENROUTER_API_KEY},
    "GPT-4.1 Mini (undisclosed)": {"model": "openai/gpt-4.1-mini", "base_url": OPENROUTER_BASE_URL, "api_key": OPENROUTER_API_KEY},
    "GPT-5.4 Mini (undisclosed)": {"model": "openai/gpt-5.4-mini", "base_url": OPENROUTER_BASE_URL, "api_key": OPENROUTER_API_KEY},
    "minimax/minimax-m2.7 (MoE)": {"model": "minimax/minimax-m2.7", "base_url": OPENROUTER_BASE_URL, "api_key": OPENROUTER_API_KEY},
    "GLM 5.2 (MoE)": {"model": "z-ai/glm-5.2", "base_url": OPENROUTER_BASE_URL, "api_key": OPENROUTER_API_KEY},
    "DeepSeek V4 Flash (MoE)": {"model": "deepseek/deepseek-v4-flash", "base_url": OPENROUTER_BASE_URL, "api_key": OPENROUTER_API_KEY},
    "Qwen4 35B A3B (MoE)": {"model": "qwen/qwen4-35b-a3b", "base_url": OPENROUTER_BASE_URL, "api_key": OPENROUTER_API_KEY},
    "Qwen3.6 35B A3B (MoE)": {"model": "qwen/qwen3.6-35b-a3b", "base_url": OPENROUTER_BASE_URL, "api_key": OPENROUTER_API_KEY},
    "Qwen3.8 Flash (MoE)": {"model": "qwen/qwen3.8-flash", "base_url": OPENROUTER_BASE_URL, "api_key": OPENROUTER_API_KEY},
    "Qwen3.5 122B A10B (MoE)": {"model": "qwen/qwen3.5-122b-a10b", "base_url": OPENROUTER_BASE_URL, "api_key": OPENROUTER_API_KEY},
    "DeepSeek V4 Flash 0731 (MoE)": {"model": "deepseek/deepseek-v4-flash-0731", "base_url": OPENROUTER_BASE_URL, "api_key": OPENROUTER_API_KEY},
    "Qwen3.8 27B (Dense)": {"model": "qwen/qwen3.8-27b", "base_url": OPENROUTER_BASE_URL, "api_key": OPENROUTER_API_KEY},
    "GLM 5.3 (MoE)": {"model": "z-ai/glm-5.3", "base_url": OPENROUTER_BASE_URL, "api_key": OPENROUTER_API_KEY},
    "Gemma 4 31B (Dense)": {"model": "google/gemma-4-31b-it", "base_url": OPENROUTER_BASE_URL, "api_key": OPENROUTER_API_KEY},
    "Gemma 4 26B A4B (MoE)": {"model": "google/gemma-4-26b-a4b-it", "base_url": OPENROUTER_BASE_URL, "api_key": OPENROUTER_API_KEY},
    "Mistral Small 4 (MoE)": {"model": "mistralai/mistral-small-2603", "base_url": OPENROUTER_BASE_URL, "api_key": OPENROUTER_API_KEY},
}

# Single fixed model used for the one-time text cleanup pass.
PREPROCESSING_MODEL: str = "openai/gpt-4o-mini"

# Models used internally by RAGAs for testset generation and evaluation.
EVALUATOR_MODEL: str = "openai/gpt-4o-mini"
EVALUATOR_EMBEDDING_MODEL: str = "openai/text-embedding-3-small"

# Caps for RAGAs judge calls. OpenRouter reserves each in-flight request's
# worst-case cost against the credit balance; without a max_tokens cap and with
# many concurrent jobs, expensive judges hit 402 "in_flight_budget_exhausted"
# (and providers return 429), which RAGAs silently turns into NaN scores.
EVALUATOR_MAX_TOKENS: int = 4096
EVALUATOR_MAX_WORKERS: int = 4

# Judge models selectable in the UI for RAGAs scoring (first = default, cheapest).
# Testset generation always uses EVALUATOR_MODEL.
EVALUATOR_MODELS: list[str] = [
    EVALUATOR_MODEL,
    "openai/gpt-6.3-astra",
    "openai/gpt-6.2-astra",
    "anthropic/claude-opus-5.6",
    "anthropic/claude-sonnet-5.6",
    # Smaller, cheaper recent models.
    "openai/gpt-6.1-terra",
    "openai/gpt-6-luna",
    "anthropic/claude-haiku-5.5",
]

# OpenRouter list prices (USD per 1M tokens: input, output) shown in the UI.
# Checked 2026-12-23 -- update by hand when prices change.
EVALUATOR_MODEL_PRICES: dict[str, tuple[float, float]] = {
    "openai/gpt-4o-mini": (0.15, 0.60),
    "openai/gpt-6.3-astra": (8.00, 40.00),
    "openai/gpt-6.2-astra": (8.00, 40.00),
    "anthropic/claude-opus-5.6": (4.00, 20.00),
    "anthropic/claude-sonnet-5.6": (2.00, 10.00),
    "openai/gpt-6.1-terra": (1.00, 5.00),
    "openai/gpt-6-luna": (0.10, 0.50),
    "anthropic/claude-haiku-5.5": (0.10, 0.50),
}

# Languages selectable in the UI for test questions, references, and answers.
LANGUAGES: list[str] = ["English", "German"]

# Pre-selected values in the UI.
DEFAULT_EMBEDDING_MODELS: list[str] = ["baai/bge-m3"]
DEFAULT_GENERATION_MODELS: list[str] = [
    "Qwen4 35B A3B (MoE)",
    "Qwen3.8 Flash (MoE)",
    "Qwen3.8 27B (Dense)",
    "Gemma 4 31B (Dense)",
]
DEFAULT_LANGUAGE: str = "German"
DEFAULT_EVALUATOR_MODEL: str = "openai/gpt-6-luna"

# Number of synthetic question/ground-truth pairs to auto-generate per PDF
# (default of the UI slider; the slider allows TESTSET_SIZE_MIN..TESTSET_SIZE_MAX).
TESTSET_SIZE: int = 10
TESTSET_SIZE_MIN: int = 5
TESTSET_SIZE_MAX: int = 100

# Number of retrieved chunks per question.
RETRIEVER_TOP_K: int = 4

# Retrieval strategies compared in the Model Comparison tab. Every strategy
# passes RETRIEVER_TOP_K chunks to the generation model so they are comparable.
#   vector              -- dense embedding search only
#   BM25+vector         -- keyword (BM25) and vector results fused (reciprocal rank fusion)
#   BM25+vector+rerank  -- RERANK_CANDIDATES fused candidates re-scored by a local cross-encoder
RETRIEVAL_STRATEGIES: list[str] = ["vector", "BM25+vector", "BM25+vector+rerank"]
# Free, local, multilingual (incl. German) cross-encoder; downloaded (~2.3 GB) on first use, runs on CPU.
RERANKER_MODEL: str = "BAAI/bge-reranker-v2-m3"
# Token cap per (question, chunk) pair; without it long chunks pad the whole batch and exhaust RAM.
RERANKER_MAX_LENGTH: int = 512
RERANK_CANDIDATES: int = 20

CHROMA_PERSIST_ROOT: Path = Path("chroma_db")
UPLOAD_DIR: Path = Path("uploaded_pdfs")
REPORTS_DIR: Path = Path("reports")


def load_and_validate_config() -> None:
    """Validate that required environment variables are set, raising a clear error if not."""
    if not OPENROUTER_API_KEY:
        raise RuntimeError(
            "OPENROUTER_API_KEY is not set. Copy .env.example to .env and fill in your key."
        )
