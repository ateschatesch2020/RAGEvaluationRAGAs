"""Per-embedding-model Chroma vector store construction and retrieval."""

import re

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_openai import OpenAIEmbeddings

from backend.config import (
    CHROMA_PERSIST_ROOT,
    OPENROUTER_API_KEY,
    OPENROUTER_BASE_URL,
    RETRIEVER_TOP_K,
)


def get_collection_name(embedding_model: str) -> str:
    """Derive a filesystem/Chroma-safe collection name from an OpenRouter embedding model id."""
    return re.sub(r"[^a-zA-Z0-9_-]", "-", embedding_model)


def build_vector_store(
    documents: list[Document], embedding_model: str, collection_suffix: str = ""
) -> Chroma:
    """Embed the given chunked documents with the specified embedding model and persist them into a model-specific Chroma collection."""
    embeddings = OpenAIEmbeddings(
        model=embedding_model,
        api_key=OPENROUTER_API_KEY,
        base_url=OPENROUTER_BASE_URL,
        # Send raw strings, not tiktoken token arrays: non-OpenAI embedding
        # models on OpenRouter (e.g. baai/bge-m3) reject token input with 422.
        check_embedding_ctx_length=False,
    )
    base_name = get_collection_name(embedding_model)
    if collection_suffix:
        sanitized_suffix = re.sub(r"[^a-zA-Z0-9_-]", "-", collection_suffix)
        sanitized_suffix = re.sub(r"-+", "-", sanitized_suffix).strip("-")
    else:
        sanitized_suffix = ""
    collection_name = f"{base_name}-{sanitized_suffix}" if sanitized_suffix else base_name
    persist_directory = str(CHROMA_PERSIST_ROOT / collection_name)
    return Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        collection_name=collection_name,
        persist_directory=persist_directory,
    )


def get_retriever(vector_store: Chroma, k: int = RETRIEVER_TOP_K) -> VectorStoreRetriever:
    """Return a retriever from the given Chroma vector store configured to fetch top-k chunks."""
    return vector_store.as_retriever(search_kwargs={"k": k})
