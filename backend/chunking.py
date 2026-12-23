"""Semantic and recursive chunking of cleaned document text.

Semantic chunking is run once per embedding model (boundaries differ per model).
Recursive chunking uses punctuation-aware fixed-size splitting.
"""

from langchain_core.documents import Document
from langchain_experimental.text_splitter import SemanticChunker
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.config import OPENROUTER_API_KEY, OPENROUTER_BASE_URL


def chunk_text_semantically(cleaned_text: str, embedding_model: str) -> list[Document]:
    """Split cleaned text into semantically coherent chunks using the given OpenRouter embedding model, returning LangChain Document objects."""
    embeddings = OpenAIEmbeddings(
        model=embedding_model,
        api_key=OPENROUTER_API_KEY,
        base_url=OPENROUTER_BASE_URL,
        # Send raw strings, not tiktoken token arrays: non-OpenAI embedding
        # models on OpenRouter (e.g. baai/bge-m3) reject token input with 422.
        check_embedding_ctx_length=False,
    )
    splitter = SemanticChunker(embeddings)
    return splitter.create_documents([cleaned_text])


def chunk_text_recursively(
    cleaned_text: str, chunk_size: int = 600, chunk_overlap: int = 60
) -> list[Document]:
    """Split cleaned text using RecursiveCharacterTextSplitter with punctuation separators."""
    splitter = RecursiveCharacterTextSplitter(
        separators=[".", "!", "?", "\n\n", "\n", " ", ""],
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.create_documents([cleaned_text])
