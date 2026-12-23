"""RAGAs evaluation of a single pipeline's results, and aggregation across pipelines into a colored comparison table."""

from backend import _ragas_compat  # noqa: F401  (must run before any ragas import)

import asyncio
import html

import pandas as pd
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas import EvaluationDataset, RunConfig, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import Faithfulness, LLMContextPrecisionWithReference, LLMContextRecall, ResponseRelevancy

from backend.config import (
    EVALUATOR_EMBEDDING_MODEL,
    EVALUATOR_MAX_TOKENS,
    EVALUATOR_MAX_WORKERS,
    EVALUATOR_MODEL,
    OPENROUTER_API_KEY,
    OPENROUTER_BASE_URL,
)

_metrics_cache: dict[tuple[str, str], list] = {}


def _get_metrics(language: str = "English", evaluator_model: str = EVALUATOR_MODEL) -> list:
    """Lazily build the RAGAs evaluator LLM/embeddings and metric instances on first use per (language, evaluator model).

    For non-English languages, each metric's prompts are adapted to that language
    (one-time LLM calls, cached for the process lifetime).

    Deferred until first use (rather than built at module import time) so that a
    missing OPENROUTER_API_KEY is reported by config.load_and_validate_config()'s
    clear error message instead of a confusing error from an eagerly-constructed
    OpenAI client.
    """
    cache_key = (language, evaluator_model)
    if cache_key not in _metrics_cache:
        evaluator_llm = LangchainLLMWrapper(
            ChatOpenAI(
                model=evaluator_model,
                api_key=OPENROUTER_API_KEY,
                base_url=OPENROUTER_BASE_URL,
                max_tokens=EVALUATOR_MAX_TOKENS,
            )
        )
        evaluator_embeddings = LangchainEmbeddingsWrapper(
            OpenAIEmbeddings(model=EVALUATOR_EMBEDDING_MODEL, api_key=OPENROUTER_API_KEY, base_url=OPENROUTER_BASE_URL)
        )
        metrics = [
            Faithfulness(llm=evaluator_llm),
            ResponseRelevancy(llm=evaluator_llm, embeddings=evaluator_embeddings),
            LLMContextPrecisionWithReference(llm=evaluator_llm),
            LLMContextRecall(llm=evaluator_llm),
        ]
        if language != "English":
            for metric in metrics:
                metric.set_prompts(**asyncio.run(metric.adapt_prompts(language.lower(), llm=evaluator_llm)))
        _metrics_cache[cache_key] = metrics
    return _metrics_cache[cache_key]


def build_evaluation_dataset(pipeline_results: list[dict], testset_df: pd.DataFrame) -> EvaluationDataset:
    """Merge a pipeline's generated answers/contexts with the shared ground-truth references into a RAGAs EvaluationDataset."""
    reference_by_question = dict(zip(testset_df["user_input"], testset_df["reference"]))
    records = [
        {**result, "reference": reference_by_question[result["user_input"]]}
        for result in pipeline_results
    ]
    return EvaluationDataset.from_list(records)


def evaluate_pipeline(
    pipeline_results: list[dict],
    testset_df: pd.DataFrame,
    language: str = "English",
    evaluator_model: str = EVALUATOR_MODEL,
) -> dict:
    """Run RAGAs evaluate() with faithfulness, answer relevancy, context precision, and context recall for one pipeline, returning a dict of metric_name -> score."""
    eval_dataset = build_evaluation_dataset(pipeline_results, testset_df)
    result = evaluate(
        dataset=eval_dataset,
        metrics=_get_metrics(language, evaluator_model),
        run_config=RunConfig(max_workers=EVALUATOR_MAX_WORKERS),
    )
    scores_df = result.to_pandas()
    metric_columns = [col for col in scores_df.columns if col not in eval_dataset.to_pandas().columns]
    return {metric: scores_df[metric].mean() for metric in metric_columns}


def aggregate_results(
    all_pipeline_scores: dict[tuple[str, str], dict], row_key: str = "embedding_model"
) -> pd.DataFrame:
    """Combine every pipeline's metric scores into a single DataFrame with one row per (row_key, generation_model) pair."""
    rows = []
    for (first_key, generation_model), scores in all_pipeline_scores.items():
        row = {row_key: first_key, "generation_model": generation_model, **scores}
        rows.append(row)
    df = pd.DataFrame(rows)
    df.index = df[row_key] + " / " + df["generation_model"]
    return df.drop(columns=[row_key, "generation_model"])


_METRIC_INFO: dict[str, str] = {
    "faithfulness": (
        "Faithfulness = (supported claims) / (total claims in the answer). "
        "Measures how grounded the answer is in the retrieved context."
    ),
    "answer_relevancy": (
        "Mean cosine similarity between the question and synthetic questions "
        "reverse-generated from the answer. Measures how relevant the answer is to the question."
    ),
    "llm_context_precision_with_reference": (
        "Context Precision = mean precision@k of relevant retrieved chunks "
        "(relevance judged against the reference answer). Measures whether relevant context is ranked higher."
    ),
    "context_recall": (
        "Context Recall = (reference-answer claims supported by retrieved context) / "
        "(total reference-answer claims). Measures whether the context is sufficient to support the reference answer."
    ),
}


def _wrap_column_label(name: str) -> str:
    """Render a snake_case metric column name as a centered two-line HTML header with a hover tooltip showing its formula/description."""
    words = name.replace("_", " ").split()
    if len(words) < 2:
        label = name.replace("_", " ")
    else:
        midpoint = (len(words) + 1) // 2
        label = " ".join(words[:midpoint]) + "<br>" + " ".join(words[midpoint:])
    tooltip = _METRIC_INFO.get(name)
    if tooltip is None:
        return label
    return f'<span title="{html.escape(tooltip)}">{label}</span>'


def render_results_as_html(results_df: pd.DataFrame) -> str:
    """Apply an absolute 0-1 red-to-green background gradient and equal-width, two-line wrapped headers, returning the comparison table as an HTML string."""
    display_df = results_df.rename(columns=_wrap_column_label)
    column_width = f"{100 / (len(display_df.columns) + 1):.4f}%"
    styled = (
        display_df.style.background_gradient(cmap="RdYlGn", vmin=0, vmax=1)
        .format(precision=3)
        .set_table_styles(
            [
                {"selector": "table", "props": [("table-layout", "fixed"), ("width", "100%")]},
                {
                    "selector": "th, td",
                    "props": [
                        ("width", column_width),
                        ("white-space", "normal"),
                        ("word-wrap", "break-word"),
                        ("text-align", "center"),
                    ],
                },
            ]
        )
    )
    return styled.to_html()
