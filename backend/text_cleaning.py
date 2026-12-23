"""LLM-based cleanup pass for raw PDF text, run once before any chunking.

Removes OCR noise, page headers/footers, and normalizes whitespace using a
single fixed preprocessing model, before semantic chunking is applied.
"""

from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.config import OPENROUTER_API_KEY, OPENROUTER_BASE_URL, PREPROCESSING_MODEL

_WINDOW_SIZE = 4000
_WINDOW_OVERLAP = 200


def _build_cleanup_prompt(text_window: str) -> str:
    """Build the cleanup instruction prompt for a single text window."""
    return (
        "Clean the following text extracted from a PDF. Remove OCR noise, "
        "repeated page headers/footers, and page numbers, and normalize "
        "whitespace. Keep all meaningful content and do not summarize or "
        "omit information. Return only the cleaned text.\n\n"
        f"Text:\n{text_window}"
    )


def clean_extracted_text(raw_text: str) -> str:
    """Run a single LLM pass over the raw PDF text to remove OCR noise, headers/footers, and normalize whitespace."""
    llm = ChatOpenAI(
        model=PREPROCESSING_MODEL,
        api_key=OPENROUTER_API_KEY,
        base_url=OPENROUTER_BASE_URL,
    )
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=_WINDOW_SIZE, chunk_overlap=_WINDOW_OVERLAP
    )
    windows = splitter.split_text(raw_text)
    cleaned_windows = [
        llm.invoke(_build_cleanup_prompt(window)).content for window in windows
    ]
    return "\n\n".join(cleaned_windows)
