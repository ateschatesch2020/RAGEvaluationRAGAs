"""Export a comparison results table, with a short explanation, as a PDF report."""

import textwrap
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from backend.config import REPORTS_DIR
from backend.evaluation import _METRIC_INFO, format_question_scores

_PAGE_SIZE = (11.69, 8.27)  # A4 landscape, inches
_ROWS_PER_PAGE = 22


def _text_page(pdf: PdfPages, lines: list[tuple[str, float, str]]) -> None:
    """Render (text, fontsize, weight) lines top-down, wrapping long lines and continuing on new pages as needed."""
    fig = plt.figure(figsize=_PAGE_SIZE)
    y = 0.94
    for text, size, weight in lines:
        # Escape "$" so matplotlib does not interpret text between two dollar signs as math.
        for wrapped in textwrap.wrap(text.replace("$", r"\$"), width=int(1250 / size)) or [""]:
            if y < 0.06:
                pdf.savefig(fig)
                plt.close(fig)
                fig = plt.figure(figsize=_PAGE_SIZE)
                y = 0.94
            fig.text(0.06, y, wrapped, fontsize=size, fontweight=weight, va="top")
            y -= size / 420
        y -= 0.008
    pdf.savefig(fig)
    plt.close(fig)


def _answer_pages(pdf: PdfPages, details_by_pipeline: dict[str, pd.DataFrame]) -> None:
    """Render one section per test question: the question, its reference answer, and every pipeline's answer with per-question scores."""
    first_df = next(iter(details_by_pipeline.values()))
    for i, (question, reference) in enumerate(zip(first_df["user_input"], first_df["reference"])):
        lines: list[tuple[str, float, str]] = [
            (f"Q{i + 1}: {question}", 12, "bold"),
            (f"Reference answer: {reference}", 9, "normal"),
        ]
        for name, df in details_by_pipeline.items():
            lines.append((name, 10, "bold"))
            scores = format_question_scores(df.iloc[i])
            if scores:
                lines.append(("Scores: " + ", ".join(scores), 8, "normal"))
            lines.extend((paragraph, 9, "normal") for paragraph in str(df["response"].iloc[i]).splitlines())
            if "sources" in df.columns:
                lines.append((f"Sources: {df['sources'].iloc[i]}", 8, "normal"))
        _text_page(pdf, lines)


def _table_pages(pdf: PdfPages, results_df: pd.DataFrame) -> None:
    """Render the scores as color-coded (red=0, green=1) tables, split across pages."""
    cmap = plt.get_cmap("RdYlGn")
    headers = ["Pipeline"] + ["\n".join(textwrap.wrap(c.replace("_", " "), 18)) for c in results_df.columns]
    for start in range(0, len(results_df), _ROWS_PER_PAGE):
        page_df = results_df.iloc[start : start + _ROWS_PER_PAGE]
        cells = [
            ["\n".join(textwrap.wrap(str(idx), 48))] + [f"{v:.3f}" if pd.notna(v) else "-" for v in row]
            for idx, row in zip(page_df.index, page_df.values)
        ]
        colors = [
            ["white"] + [cmap(float(v)) if pd.notna(v) else "lightgrey" for v in row] for row in page_df.values
        ]
        fig, ax = plt.subplots(figsize=_PAGE_SIZE)
        ax.axis("off")
        ax.set_title("Results (0 = worst, 1 = best)", fontsize=12, fontweight="bold", loc="left")
        n_metrics = len(results_df.columns)
        table = ax.table(
            cellText=cells,
            cellColours=colors,
            colLabels=headers,
            colWidths=[0.4] + [0.6 / n_metrics] * n_metrics,
            loc="upper center",
            cellLoc="center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(7)
        table.scale(1, 1.6)
        for (row, col), cell in table.get_celld().items():
            if row == 0:
                cell.set_height(cell.get_height() * 1.8)
                cell.set_text_props(fontweight="bold")
            elif col == 0:
                cell.set_text_props(ha="left")
        pdf.savefig(fig)
        plt.close(fig)


def build_results_pdf(
    results_df: pd.DataFrame,
    failures: list[tuple[str, str]],
    title: str,
    setup_lines: list[str],
    details_by_pipeline: dict[str, pd.DataFrame],
) -> str:
    """Write a PDF with a short explanation page, the results table, and each question's answers per pipeline, returning its file path."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    now = datetime.now()
    path = REPORTS_DIR / f"rag_report_{now:%Y%m%d_%H%M%S}.pdf"

    mean_scores = results_df.mean(axis=1, skipna=True)
    best = mean_scores.idxmax()

    lines: list[tuple[str, float, str]] = [
        (title, 18, "bold"),
        (f"Generated {now:%Y-%m-%d %H:%M}", 9, "normal"),
        ("Setup", 12, "bold"),
        *[(f"- {line}", 9, "normal") for line in setup_lines],
        ("Summary", 12, "bold"),
        (
            f"Best pipeline by mean score across all metrics: {best} ({mean_scores[best]:.3f}). "
            "All scores range from 0 (worst) to 1 (best); table cells are colored from red to green.",
            9,
            "normal",
        ),
        ("Metrics", 12, "bold"),
        *[(f"- {name}: {_METRIC_INFO.get(name, '')}", 9, "normal") for name in results_df.columns],
    ]
    if failures:
        lines.append(("Skipped pipelines (error)", 12, "bold"))
        lines.extend((f"- {name}: {error[:200]}", 8, "normal") for name, error in failures)

    with PdfPages(path) as pdf:
        _text_page(pdf, lines)
        _table_pages(pdf, results_df)
        _answer_pages(pdf, details_by_pipeline)
    return str(path)


def build_answers_pdf(
    title: str,
    setup_lines: list[str],
    failures: list[tuple[str, str]],
    details_by_pipeline: dict[str, pd.DataFrame],
) -> str:
    """Write a PDF of every pipeline's answers per question (before evaluation), returning its file path."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    now = datetime.now()
    path = REPORTS_DIR / f"rag_answers_{now:%Y%m%d_%H%M%S}.pdf"

    lines: list[tuple[str, float, str]] = [
        (title, 18, "bold"),
        (f"Generated {now:%Y-%m-%d %H:%M}", 9, "normal"),
        ("Setup", 12, "bold"),
        *[(f"- {line}", 9, "normal") for line in setup_lines],
        (
            "These answers have not been evaluated yet. Each following section shows one test question, "
            "its reference answer, and every pipeline's answer.",
            9,
            "normal",
        ),
    ]
    if failures:
        lines.append(("Skipped pipelines (error)", 12, "bold"))
        lines.extend((f"- {name}: {error[:200]}", 8, "normal") for name, error in failures)

    with PdfPages(path) as pdf:
        _text_page(pdf, lines)
        _answer_pages(pdf, details_by_pipeline)
    return str(path)
