"""Retrieval strategies: dense vector search, hybrid BM25 + vector, and hybrid + local cross-encoder reranking."""

import re

from langchain_chroma import Chroma
from langchain_classic.retrievers import EnsembleRetriever
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

from backend.config import RERANK_CANDIDATES, RERANKER_MAX_LENGTH, RERANKER_MODEL, RETRIEVER_TOP_K
from backend.vector_store import get_retriever

# Loaded once per process: the model is large and slow to load.
_cross_encoder: HuggingFaceCrossEncoder | None = None


def _tokenize(text: str) -> list[str]:
    """Lowercase word tokens for BM25, so matches ignore case and attached punctuation."""
    return re.findall(r"\w+", text.lower())


def _hybrid_retriever(chunks: list[Document], vector_store: Chroma, k: int) -> EnsembleRetriever:
    """Fuse BM25 and vector top-k results with reciprocal rank fusion (equal weights)."""
    bm25 = BM25Retriever.from_documents(chunks, k=k, preprocess_func=_tokenize)
    return EnsembleRetriever(retrievers=[bm25, get_retriever(vector_store, k)], weights=[0.5, 0.5])


def retrieve_contexts(
    strategy: str, questions: list[str], chunks: list[Document], vector_store: Chroma, k: int = RETRIEVER_TOP_K
) -> list[list[Document]]:
    """Return the top-k chunks for every question using one of config.RETRIEVAL_STRATEGIES."""
    if strategy == "vector":
        retriever = get_retriever(vector_store, k)
        return [retriever.invoke(question) for question in questions]

    if strategy == "BM25+vector":
        retriever = _hybrid_retriever(chunks, vector_store, k)
        return [retriever.invoke(question)[:k] for question in questions]

    # "BM25+vector+rerank": fetch a wider fused candidate set, then let the cross-encoder pick the top-k.
    global _cross_encoder
    if _cross_encoder is None:
        _cross_encoder = HuggingFaceCrossEncoder(
            model_name=RERANKER_MODEL, model_kwargs={"max_length": RERANKER_MAX_LENGTH}
        )
    reranker = CrossEncoderReranker(model=_cross_encoder, top_n=k)
    retriever = _hybrid_retriever(chunks, vector_store, RERANK_CANDIDATES // 2)
    return [list(reranker.compress_documents(retriever.invoke(question), question)) for question in questions]
