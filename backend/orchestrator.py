"""Top-level entry point: runs the full PDF -> comparison-table pipeline for one uploaded PDF."""

import html
from typing import Callable, Optional

import pandas as pd

from backend.chunking import chunk_text_recursively, chunk_text_semantically
from backend.config import EMBEDDING_MODELS, EVALUATOR_MODEL, GENERATION_MODELS
from backend.evaluation import aggregate_results, evaluate_pipeline, render_results_as_html
from backend.pdf_loader import extract_text_from_pdf
from backend.pdf_report import build_results_pdf
from backend.rag_pipeline import run_pipeline
from backend.testset_generation import generate_testset
from backend.text_cleaning import clean_extracted_text
from backend.vector_store import build_vector_store, get_retriever

# With default list sizes (2 embedding models x 9 generation models = 18
# pipelines x TESTSET_SIZE questions), expect roughly 18 x TESTSET_SIZE
# generation calls plus a similar number of RAGAs evaluation LLM calls per
# pipeline, plus the one-time cleanup and testset generation calls. Increase
# the model lists in config.py with this cost envelope in mind.

ProgressCallback = Optional[Callable[[float, str], None]]


def _report(progress_callback: ProgressCallback, fraction: float, desc: str) -> None:
    """Invoke the optional progress callback, if one was provided."""
    if progress_callback is not None:
        progress_callback(fraction, desc)


def _append_failures(results_html: str, failures: list[tuple[str, str]]) -> str:
    """Append a list of skipped pipelines and their error messages below the results table."""
    if not failures:
        return results_html
    items = "".join(
        f"<li><b>{html.escape(name)}</b>: {html.escape(error)}</li>" for name, error in failures
    )
    return results_html + f"<h4>Skipped pipelines (error)</h4><ul>{items}</ul>"


def _raise_if_all_failed(failures: list[tuple[str, str]]) -> None:
    """Raise with every pipeline's error when no pipeline produced scores."""
    details = "\n".join(f"{name}: {error}" for name, error in failures)
    raise RuntimeError(f"All pipelines failed:\n{details}")


def generate_testset_for_pdf(
    pdf_path: str, language: str = "English", progress_callback: ProgressCallback = None
) -> tuple[pd.DataFrame, str]:
    """Extract, clean, and generate the synthetic testset (questions + ground truth) for a PDF.

    Also returns the cleaned text so run_comparison can reuse it without redoing extraction/cleaning.
    """
    _report(progress_callback, 0.05, "Extracting PDF text...")
    raw_text = extract_text_from_pdf(pdf_path)

    _report(progress_callback, 0.15, "Cleaning extracted text...")
    cleaned_text = clean_extracted_text(raw_text)

    _report(progress_callback, 0.25, "Generating test questions...")
    testset_df = generate_testset(cleaned_text, language)
    return testset_df, cleaned_text


def run_comparison(
    testset_df: pd.DataFrame,
    cleaned_text: str,
    selected_embedding_models: Optional[list[str]] = None,
    selected_generation_labels: Optional[list[str]] = None,
    language: str = "English",
    evaluator_model: str = EVALUATOR_MODEL,
    progress_callback: ProgressCallback = None,
) -> tuple[str, str]:
    """Run every embedding x generation pipeline against the given testset/cleaned text, evaluate, and return the rendered results HTML and a PDF report path.

    selected_embedding_models / selected_generation_labels restrict which models from
    config.py's catalogs are run; None (or empty) means use the full catalog.
    """
    questions = testset_df["user_input"].tolist()

    embedding_models = selected_embedding_models or EMBEDDING_MODELS
    generation_models = (
        {label: GENERATION_MODELS[label] for label in selected_generation_labels}
        if selected_generation_labels
        else GENERATION_MODELS
    )

    all_scores: dict[tuple[str, str], dict] = {}
    failures: list[tuple[str, str]] = []
    total_pairs = len(embedding_models) * len(generation_models)
    completed_pairs = 0

    for embedding_model in embedding_models:
        _report(progress_callback, 0.3, f"Chunking and embedding with {embedding_model}...")
        try:
            chunks = chunk_text_semantically(cleaned_text, embedding_model)
            vector_store = build_vector_store(chunks, embedding_model)
            retriever = get_retriever(vector_store)
        except Exception as e:
            failures.append((f"{embedding_model} (embedding, all generation models)", str(e)))
            completed_pairs += len(generation_models)
            continue

        for generation_label, generation_config in generation_models.items():
            _report(
                progress_callback,
                0.3 + 0.65 * completed_pairs / total_pairs,
                f"Running and evaluating {embedding_model} / {generation_label}...",
            )
            try:
                pipeline_results = run_pipeline(questions, retriever, generation_config, language)
                scores = evaluate_pipeline(pipeline_results, testset_df, language, evaluator_model)
                all_scores[(embedding_model, generation_label)] = scores
            except Exception as e:
                failures.append((f"{embedding_model} / {generation_label}", str(e)))
            completed_pairs += 1

    if not all_scores:
        _raise_if_all_failed(failures)

    _report(progress_callback, 0.97, "Aggregating results...")
    results_df = aggregate_results(all_scores)
    results_html = _append_failures(render_results_as_html(results_df), failures)
    pdf_path = build_results_pdf(
        results_df,
        failures,
        "RAG Model Comparison Report",
        [
            f"Test questions: {len(questions)} (language: {language})",
            f"Embedding models: {', '.join(embedding_models)}",
            f"Generation models: {', '.join(generation_models)}",
            f"Evaluated with RAGAs, judge model: {evaluator_model}",
        ],
    )

    _report(progress_callback, 1.0, "Done.")
    return results_html, pdf_path


def run_chunking_comparison(
    testset_df: pd.DataFrame,
    cleaned_text: str,
    embedding_model: str,
    chunk_size: int,
    chunk_overlap: int,
    selected_generation_labels: Optional[list[str]] = None,
    language: str = "English",
    evaluator_model: str = EVALUATOR_MODEL,
    progress_callback: ProgressCallback = None,
) -> tuple[str, str]:
    """Run semantic and recursive chunking pipelines against the given testset and return a rendered comparison HTML table and a PDF report path."""
    questions = testset_df["user_input"].tolist()
    generation_models = (
        {label: GENERATION_MODELS[label] for label in selected_generation_labels}
        if selected_generation_labels
        else GENERATION_MODELS
    )

    strategies = {
        "semantic": lambda: chunk_text_semantically(cleaned_text, embedding_model),
        f"recursive ({chunk_size}/{chunk_overlap})": lambda: chunk_text_recursively(
            cleaned_text, chunk_size, chunk_overlap
        ),
    }

    all_scores: dict[tuple[str, str], dict] = {}
    failures: list[tuple[str, str]] = []
    total = len(strategies) * len(generation_models)
    done = 0

    for strategy_name, chunk_fn in strategies.items():
        _report(progress_callback, 0.05 + 0.9 * done / total, f"Chunking with {strategy_name}...")
        try:
            chunks = chunk_fn()
            vector_store = build_vector_store(chunks, embedding_model, collection_suffix=strategy_name)
            retriever = get_retriever(vector_store)
        except Exception as e:
            failures.append((f"{strategy_name} (chunking/embedding, all generation models)", str(e)))
            done += len(generation_models)
            continue

        for gen_label, gen_config in generation_models.items():
            _report(
                progress_callback,
                0.05 + 0.9 * done / total,
                f"Running {strategy_name} / {gen_label}...",
            )
            try:
                pipeline_results = run_pipeline(questions, retriever, gen_config, language)
                scores = evaluate_pipeline(pipeline_results, testset_df, language, evaluator_model)
                all_scores[(strategy_name, gen_label)] = scores
            except Exception as e:
                failures.append((f"{strategy_name} / {gen_label}", str(e)))
            done += 1

    if not all_scores:
        _raise_if_all_failed(failures)

    _report(progress_callback, 0.97, "Aggregating results...")
    results_df = aggregate_results(all_scores, row_key="chunking_strategy")
    result_html = _append_failures(render_results_as_html(results_df), failures)
    pdf_path = build_results_pdf(
        results_df,
        failures,
        "RAG Chunking Strategy Comparison Report",
        [
            f"Test questions: {len(questions)} (language: {language})",
            f"Embedding model: {embedding_model}",
            f"Generation model(s): {', '.join(generation_models)}",
            f"Chunking strategies: {', '.join(strategies)}",
            f"Evaluated with RAGAs, judge model: {evaluator_model}",
        ],
    )
    _report(progress_callback, 1.0, "Done.")
    return result_html, pdf_path
