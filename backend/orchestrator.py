"""Top-level entry point: runs the full PDF -> comparison-table pipeline for one uploaded PDF."""

import html
from pathlib import Path
from typing import Callable, Optional

import pandas as pd

from backend.chunking import chunk_text_recursively, chunk_text_semantically
from backend.config import EMBEDDING_MODELS, EVALUATOR_MODEL, GENERATION_MODELS, TESTSET_SIZE, RERANKER_MODEL, RETRIEVAL_STRATEGIES
from backend.evaluation import aggregate_results, evaluate_pipeline, render_answers_as_html, render_results_as_html
from backend.pdf_loader import extract_text_from_pdf
from backend.pdf_report import build_answers_pdf, build_results_pdf
from backend.rag_pipeline import run_pipeline
from backend.retrieval import retrieve_contexts
from backend.testset_generation import generate_testset
from backend.testset_io import load_answers_file, load_answers_pdf, load_session
from backend.text_cleaning import clean_extracted_text
from backend.vector_store import build_vector_store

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


def generate_testset_for_pdfs(
    pdf_paths: list[str],
    language: str = "English",
    testset_size: int = TESTSET_SIZE,
    progress_callback: ProgressCallback = None,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Extract and clean each PDF, and generate the synthetic testset (questions + ground truth) across all of them.

    Each PDF is extracted and cleaned separately. Also returns the cleaned texts keyed by
    PDF file name, so the answer-generation step can reuse them (and report each chunk's
    source PDF) without redoing extraction/cleaning.
    """
    documents: dict[str, str] = {}
    for i, pdf_path in enumerate(pdf_paths):
        name = Path(pdf_path).name
        _report(progress_callback, 0.25 * i / len(pdf_paths), f"Extracting and cleaning {name} ({i + 1}/{len(pdf_paths)})...")
        documents[name] = clean_extracted_text(extract_text_from_pdf(pdf_path))

    _report(progress_callback, 0.25, f"Generating {testset_size} test questions...")
    testset_df = generate_testset("\n\n".join(documents.values()), language, testset_size)
    return testset_df, documents


def _answers_details(answers: dict[tuple[str, str], list[dict]], testset_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Build per-pipeline DataFrames (user_input, reference, response) from raw pipeline answers, for display before evaluation."""
    reference_by_question = dict(zip(testset_df["user_input"], testset_df["reference"]))
    return {
        f"{first_key} / {gen_label}": pd.DataFrame(
            [
                {
                    "user_input": r["user_input"],
                    "reference": reference_by_question[r["user_input"]],
                    "response": r["response"],
                    "sources": ", ".join(r["sources"]),
                }
                for r in results
            ]
        )
        for (first_key, gen_label), results in answers.items()
    }


def _finish_answers(run: dict, testset_df: pd.DataFrame) -> tuple[dict, str, str]:
    """Raise if no pipeline produced answers; otherwise return (run, answers HTML, answers PDF path)."""
    if not run["answers"]:
        _raise_if_all_failed(run["failures"])
    details = _answers_details(run["answers"], testset_df)
    answers_html = _append_failures(render_answers_as_html(details), run["failures"])
    pdf_path = build_answers_pdf(run["title"] + " - Answers (before evaluation)", run["setup_lines"], run["failures"], details)
    return run, answers_html, pdf_path


def generate_comparison_answers(
    testset_df: pd.DataFrame,
    documents: dict[str, str],
    selected_embedding_models: Optional[list[str]] = None,
    selected_generation_labels: Optional[list[str]] = None,
    language: str = "English",
    selected_retrieval_strategies: Optional[list[str]] = None,
    progress_callback: ProgressCallback = None,
) -> tuple[dict, str, str]:
    """Generate answers for every embedding x retrieval strategy x generation pipeline (no evaluation yet).

    Returns (run state to pass to evaluate_answers, answers HTML, answers PDF path).
    selected_embedding_models / selected_generation_labels / selected_retrieval_strategies
    restrict which entries from config.py's catalogs are run; None (or empty) means all.
    """
    questions = testset_df["user_input"].tolist()

    embedding_models = selected_embedding_models or EMBEDDING_MODELS
    generation_models = (
        {label: GENERATION_MODELS[label] for label in selected_generation_labels}
        if selected_generation_labels
        else GENERATION_MODELS
    )
    retrieval_strategies = selected_retrieval_strategies or RETRIEVAL_STRATEGIES

    answers: dict[tuple[str, str], list[dict]] = {}
    failures: list[tuple[str, str]] = []
    total_pairs = len(embedding_models) * len(retrieval_strategies) * len(generation_models)
    completed_pairs = 0

    for embedding_model in embedding_models:
        _report(progress_callback, 0.05 + 0.9 * completed_pairs / total_pairs, f"Chunking and embedding with {embedding_model}...")
        try:
            chunks = chunk_text_semantically(documents, embedding_model)
            vector_store = build_vector_store(chunks, embedding_model)
        except Exception as e:
            failures.append((f"{embedding_model} (embedding, all generation models)", str(e)))
            completed_pairs += len(retrieval_strategies) * len(generation_models)
            continue

        for strategy in retrieval_strategies:
            retrieval_key = f"{embedding_model} / {strategy}"
            _report(progress_callback, 0.05 + 0.9 * completed_pairs / total_pairs, f"Retrieving with {retrieval_key}...")
            try:
                # Retrieval does not depend on the generation model, so run it once and share it.
                contexts = retrieve_contexts(strategy, questions, chunks, vector_store)
            except Exception as e:
                failures.append((f"{retrieval_key} (retrieval, all generation models)", str(e)))
                completed_pairs += len(generation_models)
                continue

            for generation_label, generation_config in generation_models.items():
                _report(
                    progress_callback,
                    0.05 + 0.9 * completed_pairs / total_pairs,
                    f"Generating answers with {retrieval_key} / {generation_label}...",
                )
                try:
                    answers[(retrieval_key, generation_label)] = run_pipeline(
                        questions, contexts, generation_config, language
                    )
                except Exception as e:
                    failures.append((f"{retrieval_key} / {generation_label}", str(e)))
                completed_pairs += 1

    run = {
        "title": "RAG Model Comparison Report",
        "row_key": "embedding_model",
        "language": language,
        "answers": answers,
        "failures": failures,
        "setup_lines": [
            f"Test questions: {len(questions)} (language: {language})",
            f"Embedding models: {', '.join(embedding_models)}",
            f"Retrieval strategies: {', '.join(retrieval_strategies)} (reranker: {RERANKER_MODEL})",
            f"Generation models: {', '.join(generation_models)}",
        ],
    }
    _report(progress_callback, 1.0, "Answers ready for review.")
    return _finish_answers(run, testset_df)


def generate_chunking_answers(
    testset_df: pd.DataFrame,
    documents: dict[str, str],
    embedding_model: str,
    chunk_size: int,
    chunk_overlap: int,
    selected_generation_labels: Optional[list[str]] = None,
    language: str = "English",
    progress_callback: ProgressCallback = None,
) -> tuple[dict, str, str]:
    """Generate answers for semantic and recursive chunking pipelines (no evaluation yet).

    Returns (run state to pass to evaluate_answers, answers HTML, answers PDF path).
    """
    questions = testset_df["user_input"].tolist()
    generation_models = (
        {label: GENERATION_MODELS[label] for label in selected_generation_labels}
        if selected_generation_labels
        else GENERATION_MODELS
    )

    strategies = {
        "semantic": lambda: chunk_text_semantically(documents, embedding_model),
        f"recursive ({chunk_size}/{chunk_overlap})": lambda: chunk_text_recursively(
            documents, chunk_size, chunk_overlap
        ),
    }

    answers: dict[tuple[str, str], list[dict]] = {}
    failures: list[tuple[str, str]] = []
    total = len(strategies) * len(generation_models)
    done = 0

    for strategy_name, chunk_fn in strategies.items():
        _report(progress_callback, 0.05 + 0.9 * done / total, f"Chunking with {strategy_name}...")
        try:
            chunks = chunk_fn()
            vector_store = build_vector_store(chunks, embedding_model, collection_suffix=strategy_name)
            contexts = retrieve_contexts("vector", questions, chunks, vector_store)
        except Exception as e:
            failures.append((f"{strategy_name} (chunking/embedding, all generation models)", str(e)))
            done += len(generation_models)
            continue

        for gen_label, gen_config in generation_models.items():
            _report(
                progress_callback,
                0.05 + 0.9 * done / total,
                f"Generating answers with {strategy_name} / {gen_label}...",
            )
            try:
                answers[(strategy_name, gen_label)] = run_pipeline(questions, contexts, gen_config, language)
            except Exception as e:
                failures.append((f"{strategy_name} / {gen_label}", str(e)))
            done += 1

    run = {
        "title": "RAG Chunking Strategy Comparison Report",
        "row_key": "chunking_strategy",
        "language": language,
        "answers": answers,
        "failures": failures,
        "setup_lines": [
            f"Test questions: {len(questions)} (language: {language})",
            f"Embedding model: {embedding_model}",
            f"Generation model(s): {', '.join(generation_models)}",
            f"Chunking strategies: {', '.join(strategies)}",
        ],
    }
    _report(progress_callback, 1.0, "Answers ready for review.")
    return _finish_answers(run, testset_df)


def _question_key(question: str) -> str:
    """Compare questions ignoring whitespace, which PDF line wrapping changes."""
    return "".join(question.split())


def prepare_own_answers(
    answers_path: str, language: str = "English", testset_path: Optional[str] = None
) -> tuple[dict, pd.DataFrame, str, str]:
    """Turn an own-answers file into a run for evaluate_answers, one pipeline per "system".

    A .pdf is read with testset_io.load_answers_pdf (no retrieved contexts, so only answer metrics
    are used); anything else with testset_io.load_answers_file. If testset_path (a saved session)
    is given, references are taken from it, matched by question.
    Returns (run, testset_df with the questions and references, answers HTML, answers PDF path).
    """
    is_pdf = Path(answers_path).suffix.lower() == ".pdf"
    records = load_answers_pdf(answers_path) if is_pdf else load_answers_file(answers_path)
    if testset_path:
        session_df, _ = load_session(testset_path)
        reference_by_key = {_question_key(q): ref for q, ref in zip(session_df["user_input"], session_df["reference"])}
        missing = [r["user_input"] for r in records if _question_key(r["user_input"]) not in reference_by_key]
        if missing:
            raise ValueError(f"Question not in the selected testset: {missing[0]}")
        for record in records:
            record["reference"] = reference_by_key[_question_key(record["user_input"])]
    file_name = Path(answers_path).name
    answers: dict[tuple[str, str], list[dict]] = {}
    for record in records:
        result = {"user_input": record["user_input"], "response": record["response"], "sources": record.get("sources", [])}
        if not is_pdf:
            result["retrieved_contexts"] = [str(context) for context in record["retrieved_contexts"]]
        answers.setdefault((file_name, str(record.get("system", "my system"))), []).append(result)
    # One reference per question (the first one given), shared by all systems.
    testset_df = pd.DataFrame(
        [{"user_input": r["user_input"], "reference": r["reference"]} for r in records]
    ).drop_duplicates("user_input")
    run = {
        "title": "Own Answers Evaluation Report",
        "row_key": "answers_file",
        "language": language,
        "answers": answers,
        "answer_only": is_pdf,
        "failures": [],
        "setup_lines": [
            f"Answers file: {file_name}" + (" (no retrieved contexts: answer metrics only)" if is_pdf else ""),
            f"Test questions: {len(testset_df)} (language: {language})",
            f"Systems: {', '.join(system for _, system in answers)}",
        ],
    }
    run, answers_html, answers_pdf = _finish_answers(run, testset_df)
    return run, testset_df, answers_html, answers_pdf


def evaluate_answers(
    run: dict,
    testset_df: pd.DataFrame,
    evaluator_model: str = EVALUATOR_MODEL,
    progress_callback: ProgressCallback = None,
) -> tuple[str, str]:
    """Score previously generated answers (from generate_*_answers) with RAGAs and return the results HTML and a PDF report path."""
    all_scores: dict[tuple[str, str], dict] = {}
    all_details: dict[str, pd.DataFrame] = {}
    failures = list(run["failures"])
    total = len(run["answers"])

    for done, ((first_key, gen_label), pipeline_results) in enumerate(run["answers"].items()):
        _report(progress_callback, 0.05 + 0.9 * done / total, f"Evaluating {first_key} / {gen_label}...")
        try:
            scores, details = evaluate_pipeline(
                pipeline_results, testset_df, run["language"], evaluator_model, run.get("answer_only", False)
            )
            details = details.assign(sources=[", ".join(r["sources"]) for r in pipeline_results])
            all_scores[(first_key, gen_label)] = scores
            all_details[f"{first_key} / {gen_label}"] = details
        except Exception as e:
            failures.append((f"{first_key} / {gen_label} (evaluation)", str(e)))

    if not all_scores:
        _raise_if_all_failed(failures)

    _report(progress_callback, 0.97, "Aggregating results...")
    results_df = aggregate_results(all_scores, row_key=run["row_key"])
    results_html = _append_failures(render_results_as_html(results_df), failures) + render_answers_as_html(all_details)
    pdf_path = build_results_pdf(
        results_df,
        failures,
        run["title"],
        [*run["setup_lines"], f"Evaluated with RAGAs, judge model: {evaluator_model}"],
        all_details,
    )

    _report(progress_callback, 1.0, "Done.")
    return results_html, pdf_path
