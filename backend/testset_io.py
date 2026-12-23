"""Save and load a generated testset + cleaned document text to/from a JSON session file."""

import json
import re
from pathlib import Path

import pandas as pd
from pypdf import PdfReader

TESTSETS_DIR = Path("testsets")


def save_session(testset_df: pd.DataFrame, documents: dict[str, str], name: str) -> str:
    """Persist the testset Q&A pairs and each document's cleaned text (source name -> text) to testsets/<name>.json, returning the file path."""
    TESTSETS_DIR.mkdir(exist_ok=True)
    path = TESTSETS_DIR / f"{name}.json"
    data = {
        "testset": testset_df[["user_input", "reference"]].to_dict(orient="records"),
        "documents": [{"source": source, "text": text} for source, text in documents.items()],
    }
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(path)


def load_session(path: str) -> tuple[pd.DataFrame, dict[str, str]]:
    """Load a previously saved session JSON, returning (testset_df, source name -> cleaned text).

    Older sessions stored one combined "cleaned_text"; it is returned as a single document named after the session file.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if "documents" in data:
        documents = {doc["source"]: doc["text"] for doc in data["documents"]}
    else:
        documents = {Path(path).stem: data["cleaned_text"]}
    return pd.DataFrame(data["testset"]), documents


ANSWER_FIELDS = ("user_input", "response", "retrieved_contexts", "reference")


def load_answers_file(path: str) -> list[dict]:
    """Load answers produced outside this tool: a JSON list of records with user_input, response,
    retrieved_contexts (list of chunk texts) and reference, plus optional "system" and "sources"."""
    records = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(records, list) or not records:
        raise ValueError("The answers file must be a non-empty JSON list of answer records.")
    for i, record in enumerate(records, start=1):
        if not isinstance(record, dict):
            raise ValueError(f"Record {i} is not a JSON object.")
        missing = [field for field in ANSWER_FIELDS if not record.get(field)]
        if missing:
            raise ValueError(f"Record {i} is missing or has empty: {', '.join(missing)}")
        # Allow a single string where a list is expected.
        for field in ("retrieved_contexts", "sources"):
            if isinstance(record.get(field), str):
                record[field] = [record[field]]
    return records


def _pdf_lines(path: str) -> list[tuple[str, bool, int]]:
    """Return the PDF's text lines in order as (text, is_bold, font size), joining fragments that share a baseline."""
    lines: list[tuple[str, bool, int]] = []
    for page in PdfReader(path).pages:
        fragments: list[tuple[float, str, bool, int]] = []

        def visit(text, cm, tm, font, size):
            if text.strip():
                bold = "Bold" in str((font or {}).get("/BaseFont", ""))
                # Baseline y in page space: matplotlib positions each line with the cm matrix.
                fragments.append((round(cm[5] + tm[5] * cm[3], 1), text, bold, round(size * abs(tm[0]))))

        page.extract_text(visitor_text=visit)
        current_y = None
        for y, text, bold, size in fragments:
            if current_y == y:
                prev_text, prev_bold, prev_size = lines[-1]
                lines[-1] = (prev_text + text, prev_bold or bold, max(prev_size, size))
            else:
                lines.append((text, bold, size))
            current_y = y
    return [(text.strip(), bold, size) for text, bold, size in lines]


def load_answers_pdf(path: str) -> list[dict]:
    """Read the answers back from an answers/results PDF of this tool (rag_answers_*.pdf or rag_report_*.pdf).

    Uses the PDF's layout: "Qn: question" in bold 12 pt, "Reference answer: ..." in 9 pt, each pipeline name
    in bold 10 pt followed by its answer (9 pt), an optional "Scores: ..." and a "Sources: ..." line (8 pt).
    Returns records with system, user_input, response, reference and sources; the PDF has no retrieved contexts.
    """
    records: list[dict] = []
    question = reference = None
    current = None  # record being filled, or None while reading the question/reference
    for text, bold, size in _pdf_lines(path):
        if bold and size == 12 and re.match(r"Q\d+: ", text):
            question, reference, current = text.split(": ", 1)[1], "", None
        elif question is None:
            continue  # title, setup and table pages before the first question
        elif bold and size == 12 and current is None and not reference:
            question += " " + text  # wrapped question
        elif bold and size == 10:
            if current is not None and not current["response"]:
                current["system"] += " " + text  # wrapped pipeline name
                continue
            current = {"system": text, "user_input": question, "response": "", "reference": reference, "sources": []}
            records.append(current)
        elif current is None:
            reference = (reference + "\n" + text).strip()
        elif size == 8 and text.startswith("Scores:"):
            continue
        elif size == 8 and text.startswith("Sources:"):
            current["sources"] = [s.strip() for s in text.split(":", 1)[1].split(",") if s.strip()]
        else:
            current["response"] = (current["response"] + "\n" + text).strip()
    for record in records:
        record["reference"] = record["reference"].removeprefix("Reference answer:").strip()
    if not records:
        raise ValueError("No answers found. Use an answers or results PDF exported by this tool.")
    return records
