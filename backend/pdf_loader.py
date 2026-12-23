"""PDF text extraction."""

from langchain_community.document_loaders import PyPDFLoader


def extract_text_from_pdf(pdf_path: str) -> str:
    """Load a PDF file and return its concatenated raw text content, one page joined after another."""
    pages = PyPDFLoader(pdf_path).load()
    return "\n\n".join(page.page_content for page in pages)
