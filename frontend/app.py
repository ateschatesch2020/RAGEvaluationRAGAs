"""Gradio UI for the RAG evaluation/comparison tool."""

import shutil
from pathlib import Path

import gradio as gr
import pandas as pd

from backend.config import (
    DEFAULT_EMBEDDING_MODELS,
    DEFAULT_EVALUATOR_MODEL,
    DEFAULT_GENERATION_MODELS,
    DEFAULT_LANGUAGE,
    EMBEDDING_MODELS,
    EVALUATOR_MODEL_PRICES,
    EVALUATOR_MODELS,
    GENERATION_MODELS,
    LANGUAGES,
    RETRIEVAL_STRATEGIES,
    TESTSET_SIZE,
    TESTSET_SIZE_MAX,
    TESTSET_SIZE_MIN,
    UPLOAD_DIR,
    load_and_validate_config,
)
from backend.orchestrator import (
    evaluate_answers,
    generate_chunking_answers,
    generate_comparison_answers,
    generate_testset_for_pdfs,
    prepare_own_answers,
)
from backend.testset_io import load_session, save_session

load_and_validate_config()

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


def _evaluator_label(model: str) -> str:
    """Dropdown label showing the model with its input/output price per 1M tokens, if known."""
    if model not in EVALUATOR_MODEL_PRICES:
        return model
    price_in, price_out = EVALUATOR_MODEL_PRICES[model]
    return f"{model}  (${price_in:.2f} in / ${price_out:.2f} out per 1M tokens)"


EVALUATOR_CHOICES = [(_evaluator_label(m), m) for m in EVALUATOR_MODELS]


def save_uploaded_pdf(file_path: str) -> str:
    destination = UPLOAD_DIR / Path(file_path).name
    shutil.copy(file_path, destination)
    return str(destination)


def add_documents_step(new_files: list[str], uploaded_paths: list[str], selected_paths: list[str]):
    """Copy newly uploaded PDFs into UPLOAD_DIR and add them to the document list (and selection), keeping earlier uploads."""
    uploaded_paths = list(uploaded_paths or [])
    selected_paths = list(selected_paths or [])
    for file_path in new_files or []:
        saved_path = save_uploaded_pdf(file_path)
        if saved_path not in uploaded_paths:
            uploaded_paths.append(saved_path)
        if saved_path not in selected_paths:
            selected_paths.append(saved_path)
    choices = [(Path(path).name, path) for path in uploaded_paths]
    return uploaded_paths, gr.Dropdown(choices=choices, value=selected_paths)


def generate_testset_step(
    file_paths: list[str],
    language: str = "English",
    testset_size: int = TESTSET_SIZE,
    progress: gr.Progress = gr.Progress(),
):
    if not file_paths:
        raise gr.Error("Please add at least one PDF file first.")
    # file_paths are already saved into UPLOAD_DIR by add_documents_step.
    testset_df, documents = generate_testset_for_pdfs(
        file_paths,
        language,
        int(testset_size),
        progress_callback=lambda fraction, desc: progress(fraction, desc=desc),
    )
    session_name = Path(file_paths[0]).stem
    if len(file_paths) > 1:
        session_name += f"_and_{len(file_paths) - 1}_more"
    # Suffix non-English sessions so they don't overwrite the English testset of the same PDF(s).
    if language != "English":
        session_name += f"_{language.lower()}"
    save_path = save_session(testset_df, documents, session_name)
    return (
        testset_df[["user_input", "reference"]],
        documents,
        gr.Button(visible=True),
        gr.Textbox(value=save_path, visible=True),
    )


def load_testset_step(file_path: str):
    if not file_path:
        raise gr.Error("Please select a saved testset file.")
    testset_df, documents = load_session(file_path)
    return testset_df[["user_input", "reference"]], documents, gr.Button(visible=True)


def approve_testset_step(edited_testset_df: pd.DataFrame):
    return edited_testset_df, gr.Button(visible=True)


def generate_answers_step(
    approved_testset_df: pd.DataFrame,
    documents: dict[str, str],
    selected_embedding_models: list[str],
    selected_generation_labels: list[str],
    language: str,
    selected_retrieval_strategies: list[str],
    progress: gr.Progress = gr.Progress(),
):
    if not selected_embedding_models:
        raise gr.Error("Please select at least one embedding model.")
    if not selected_generation_labels:
        raise gr.Error("Please select at least one generation model.")
    if not selected_retrieval_strategies:
        raise gr.Error("Please select at least one retrieval strategy.")
    run, answers_html, answers_pdf = generate_comparison_answers(
        approved_testset_df,
        documents,
        selected_embedding_models=selected_embedding_models,
        selected_generation_labels=selected_generation_labels,
        language=language,
        selected_retrieval_strategies=selected_retrieval_strategies,
        progress_callback=lambda fraction, desc: progress(fraction, desc=desc),
    )
    return run, answers_html, answers_pdf, gr.Button(visible=True), "", None


def generate_chunking_answers_step(
    approved_testset_df: pd.DataFrame,
    documents: dict[str, str],
    embedding_model: str,
    generation_label: str,
    chunk_size: int,
    chunk_overlap: int,
    language: str,
    progress: gr.Progress = gr.Progress(),
):
    if not embedding_model:
        raise gr.Error("Please select an embedding model.")
    if not generation_label:
        raise gr.Error("Please select a generation model.")
    run, answers_html, answers_pdf = generate_chunking_answers(
        approved_testset_df,
        documents,
        embedding_model=embedding_model,
        chunk_size=int(chunk_size),
        chunk_overlap=int(chunk_overlap),
        selected_generation_labels=[generation_label],
        language=language,
        progress_callback=lambda fraction, desc: progress(fraction, desc=desc),
    )
    return run, answers_html, answers_pdf, gr.Button(visible=True), "", None


def evaluate_answers_step(
    run: dict,
    approved_testset_df: pd.DataFrame,
    evaluator_model: str,
    progress: gr.Progress = gr.Progress(),
) -> tuple[str, str]:
    if not run:
        raise gr.Error("Please generate answers first.")
    return evaluate_answers(
        run,
        approved_testset_df,
        evaluator_model=evaluator_model,
        progress_callback=lambda fraction, desc: progress(fraction, desc=desc),
    )


def load_own_answers_step(answers_path: str, testset_path: str, language: str):
    if not answers_path:
        raise gr.Error("Please upload an answers file (.pdf or .json) first.")
    try:
        run, testset_df, answers_html, answers_pdf = prepare_own_answers(answers_path, language, testset_path)
    except (ValueError, KeyError) as e:
        raise gr.Error(f"Invalid answers file: {e}")
    return run, testset_df, answers_html, answers_pdf, gr.Button(visible=True), "", None


def _toggle_load_mode(use_saved: bool):
    return gr.update(visible=not use_saved), gr.update(visible=use_saved)


def _testset_section(tab_id: str):
    """Build the generate/load testset section and return all components needed for wiring."""
    load_checkbox = gr.Checkbox(label="Load from saved testset file", value=False)

    with gr.Column(visible=True) as generate_col:
        file_input = gr.File(label="Upload PDF", file_types=[".pdf"], type="filepath")
        generate_button = gr.Button("Generate Test Questions")
        save_path_display = gr.Textbox(label="Saved to", interactive=False, visible=False)

    with gr.Column(visible=False) as load_col:
        load_file_input = gr.File(
            label="Saved testset (.json)", file_types=[".json"], type="filepath"
        )
        load_button = gr.Button("Load Testset")

    with gr.Accordion("Generated Test Questions", open=True):
        testset_dataframe = gr.Dataframe(headers=["user_input", "reference"], interactive=True)
        approve_button = gr.Button("Approve Test Questions", visible=False)

    cleaned_text_state = gr.State()
    approved_testset_state = gr.State()

    load_checkbox.change(
        fn=_toggle_load_mode,
        inputs=[load_checkbox],
        outputs=[generate_col, load_col],
    )
    generate_button.click(
        fn=generate_testset_step,
        inputs=[file_input],
        outputs=[testset_dataframe, cleaned_text_state, approve_button, save_path_display],
    )
    load_button.click(
        fn=load_testset_step,
        inputs=[load_file_input],
        outputs=[testset_dataframe, cleaned_text_state, approve_button],
    )
    approve_button.click(
        fn=approve_testset_step,
        inputs=[testset_dataframe],
        outputs=[approved_testset_state, gr.State()],  # dummy second output wired below
    )

    return cleaned_text_state, approved_testset_state, approve_button, testset_dataframe


def build_app() -> gr.Blocks:
    with gr.Blocks(title="RAG Model Comparison") as app:
        gr.Markdown("# RAG Evaluation Tool")

        with gr.Tabs():
            with gr.Tab("Model Comparison"):
                gr.Markdown(
                    "Upload one or more PDFs (or load a saved session), then compare RAG performance "
                    "across embedding and generation models, scored with RAGAs."
                )
                embedding_checkboxes = gr.CheckboxGroup(
                    choices=EMBEDDING_MODELS,
                    value=DEFAULT_EMBEDDING_MODELS,
                    label="Embedding models to compare",
                )
                retrieval_checkboxes = gr.CheckboxGroup(
                    choices=RETRIEVAL_STRATEGIES,
                    value=RETRIEVAL_STRATEGIES,
                    label="Retrieval strategies to compare",
                    info="Each strategy passes the same number of chunks to the model. The reranker runs locally (first use downloads ~2.3 GB).",
                )
                generation_checkboxes = gr.CheckboxGroup(
                    choices=list(GENERATION_MODELS.keys()),
                    value=DEFAULT_GENERATION_MODELS,
                    label="Generation models to compare",
                )
                language_radio_1 = gr.Radio(
                    choices=LANGUAGES, value=DEFAULT_LANGUAGE, label="Language (test questions, references, answers)"
                )
                evaluator_dropdown_1 = gr.Dropdown(
                    choices=EVALUATOR_CHOICES,
                    value=DEFAULT_EVALUATOR_MODEL,
                    label="Evaluator (judge) model",
                    info="OpenRouter list prices as of 2026-12-23. Evaluation is input-heavy, so the input price drives cost.",
                )

                load_checkbox_1 = gr.Checkbox(label="Load from saved testset file", value=False)
                with gr.Column(visible=True) as generate_col_1:
                    add_files_button_1 = gr.UploadButton(
                        "Add PDF(s)", file_types=[".pdf"], file_count="multiple"
                    )
                    file_input_1 = gr.Dropdown(
                        choices=[],
                        value=[],
                        multiselect=True,
                        label="Documents",
                        info="Click × to remove a document; removed ones can be re-added from this list.",
                    )
                    uploaded_paths_state_1 = gr.State([])
                    testset_size_slider_1 = gr.Slider(
                        minimum=TESTSET_SIZE_MIN,
                        maximum=TESTSET_SIZE_MAX,
                        step=1,
                        value=TESTSET_SIZE,
                        label="Number of test questions",
                        info="More questions give more reliable scores but cost more (every pipeline answers and is evaluated on each).",
                    )
                    generate_button_1 = gr.Button("Generate Test Questions")
                    save_path_display_1 = gr.Textbox(label="Saved to", interactive=False, visible=False)
                with gr.Column(visible=False) as load_col_1:
                    load_file_input_1 = gr.File(
                        label="Saved testset (.json)", file_types=[".json"], type="filepath"
                    )
                    load_button_1 = gr.Button("Load Testset")
                with gr.Accordion("Generated Test Questions", open=True):
                    testset_dataframe_1 = gr.Dataframe(headers=["user_input", "reference"], interactive=True)
                    approve_button_1 = gr.Button("Approve Test Questions", visible=False)
                run_button_1 = gr.Button("Generate Answers", visible=False)
                answers_html_1 = gr.HTML(label="Answers")
                answers_pdf_1 = gr.File(label="Download answers as PDF (before evaluation)")
                evaluate_button_1 = gr.Button("Approve Answers & Run Evaluation", visible=False, variant="primary")
                results_html_1 = gr.HTML(label="Results")
                results_pdf_1 = gr.File(label="Download results as PDF")
                run_state_1 = gr.State()

                cleaned_text_state_1 = gr.State()
                approved_testset_state_1 = gr.State()

                load_checkbox_1.change(
                    fn=_toggle_load_mode,
                    inputs=[load_checkbox_1],
                    outputs=[generate_col_1, load_col_1],
                )
                add_files_button_1.upload(
                    fn=add_documents_step,
                    inputs=[add_files_button_1, uploaded_paths_state_1, file_input_1],
                    outputs=[uploaded_paths_state_1, file_input_1],
                )
                generate_button_1.click(
                    fn=generate_testset_step,
                    inputs=[file_input_1, language_radio_1, testset_size_slider_1],
                    outputs=[testset_dataframe_1, cleaned_text_state_1, approve_button_1, save_path_display_1],
                )
                load_button_1.click(
                    fn=load_testset_step,
                    inputs=[load_file_input_1],
                    outputs=[testset_dataframe_1, cleaned_text_state_1, approve_button_1],
                )
                approve_button_1.click(
                    fn=approve_testset_step,
                    inputs=[testset_dataframe_1],
                    outputs=[approved_testset_state_1, run_button_1],
                )
                run_button_1.click(
                    fn=generate_answers_step,
                    inputs=[
                        approved_testset_state_1,
                        cleaned_text_state_1,
                        embedding_checkboxes,
                        generation_checkboxes,
                        language_radio_1,
                        retrieval_checkboxes,
                    ],
                    outputs=[run_state_1, answers_html_1, answers_pdf_1, evaluate_button_1, results_html_1, results_pdf_1],
                )
                evaluate_button_1.click(
                    fn=evaluate_answers_step,
                    inputs=[run_state_1, approved_testset_state_1, evaluator_dropdown_1],
                    outputs=[results_html_1, results_pdf_1],
                )

            with gr.Tab("Chunking Strategy Comparison"):
                gr.Markdown(
                    "Compare **semantic chunking** vs **RecursiveCharacterTextSplitter** "
                    "with a single model. Upload one or more PDFs or load a saved session."
                )
                chunking_embedding_dropdown = gr.Dropdown(
                    choices=EMBEDDING_MODELS,
                    value=DEFAULT_EMBEDDING_MODELS[0],
                    label="Embedding model",
                    multiselect=False,
                )
                chunking_generation_dropdown = gr.Dropdown(
                    choices=list(GENERATION_MODELS.keys()),
                    value=list(GENERATION_MODELS.keys())[0],
                    label="Generation model",
                    multiselect=False,
                )
                with gr.Row():
                    chunk_size_slider = gr.Slider(minimum=100, maximum=2000, step=50, value=600, label="Chunk size")
                    chunk_overlap_slider = gr.Slider(minimum=0, maximum=300, step=10, value=60, label="Chunk overlap")
                language_radio_2 = gr.Radio(
                    choices=LANGUAGES, value=DEFAULT_LANGUAGE, label="Language (test questions, references, answers)"
                )
                evaluator_dropdown_2 = gr.Dropdown(
                    choices=EVALUATOR_CHOICES,
                    value=DEFAULT_EVALUATOR_MODEL,
                    label="Evaluator (judge) model",
                    info="OpenRouter list prices as of 2026-12-23. Evaluation is input-heavy, so the input price drives cost.",
                )

                load_checkbox_2 = gr.Checkbox(label="Load from saved testset file", value=False)
                with gr.Column(visible=True) as generate_col_2:
                    add_files_button_2 = gr.UploadButton(
                        "Add PDF(s)", file_types=[".pdf"], file_count="multiple"
                    )
                    file_input_2 = gr.Dropdown(
                        choices=[],
                        value=[],
                        multiselect=True,
                        label="Documents",
                        info="Click × to remove a document; removed ones can be re-added from this list.",
                    )
                    uploaded_paths_state_2 = gr.State([])
                    testset_size_slider_2 = gr.Slider(
                        minimum=TESTSET_SIZE_MIN,
                        maximum=TESTSET_SIZE_MAX,
                        step=1,
                        value=TESTSET_SIZE,
                        label="Number of test questions",
                        info="More questions give more reliable scores but cost more (every pipeline answers and is evaluated on each).",
                    )
                    generate_button_2 = gr.Button("Generate Test Questions")
                    save_path_display_2 = gr.Textbox(label="Saved to", interactive=False, visible=False)
                with gr.Column(visible=False) as load_col_2:
                    load_file_input_2 = gr.File(
                        label="Saved testset (.json)", file_types=[".json"], type="filepath"
                    )
                    load_button_2 = gr.Button("Load Testset")
                with gr.Accordion("Generated Test Questions", open=True):
                    testset_dataframe_2 = gr.Dataframe(headers=["user_input", "reference"], interactive=True)
                    approve_button_2 = gr.Button("Approve Test Questions", visible=False)
                chunking_run_button = gr.Button("Generate Answers", visible=False)
                chunking_answers_html = gr.HTML(label="Answers")
                chunking_answers_pdf = gr.File(label="Download answers as PDF (before evaluation)")
                chunking_evaluate_button = gr.Button(
                    "Approve Answers & Run Evaluation", visible=False, variant="primary"
                )
                chunking_results_html = gr.HTML(label="Results")
                chunking_results_pdf = gr.File(label="Download results as PDF")
                run_state_2 = gr.State()

                cleaned_text_state_2 = gr.State()
                approved_testset_state_2 = gr.State()

                load_checkbox_2.change(
                    fn=_toggle_load_mode,
                    inputs=[load_checkbox_2],
                    outputs=[generate_col_2, load_col_2],
                )
                add_files_button_2.upload(
                    fn=add_documents_step,
                    inputs=[add_files_button_2, uploaded_paths_state_2, file_input_2],
                    outputs=[uploaded_paths_state_2, file_input_2],
                )
                generate_button_2.click(
                    fn=generate_testset_step,
                    inputs=[file_input_2, language_radio_2, testset_size_slider_2],
                    outputs=[testset_dataframe_2, cleaned_text_state_2, approve_button_2, save_path_display_2],
                )
                load_button_2.click(
                    fn=load_testset_step,
                    inputs=[load_file_input_2],
                    outputs=[testset_dataframe_2, cleaned_text_state_2, approve_button_2],
                )
                approve_button_2.click(
                    fn=approve_testset_step,
                    inputs=[testset_dataframe_2],
                    outputs=[approved_testset_state_2, chunking_run_button],
                )
                chunking_run_button.click(
                    fn=generate_chunking_answers_step,
                    inputs=[
                        approved_testset_state_2,
                        cleaned_text_state_2,
                        chunking_embedding_dropdown,
                        chunking_generation_dropdown,
                        chunk_size_slider,
                        chunk_overlap_slider,
                        language_radio_2,
                    ],
                    outputs=[
                        run_state_2,
                        chunking_answers_html,
                        chunking_answers_pdf,
                        chunking_evaluate_button,
                        chunking_results_html,
                        chunking_results_pdf,
                    ],
                )
                chunking_evaluate_button.click(
                    fn=evaluate_answers_step,
                    inputs=[run_state_2, approved_testset_state_2, evaluator_dropdown_2],
                    outputs=[chunking_results_html, chunking_results_pdf],
                )

            with gr.Tab("Evaluate Own Answers"):
                gr.Markdown(
                    "Score existing answers with RAGAs.\n\n"
                    "**PDF:** an answers or results PDF exported by this tool (*Download answers as PDF*). "
                    "A PDF has no retrieved chunks, so only **answer relevancy** and **answer correctness** "
                    "(compared with the reference answer) are scored.\n\n"
                    "**JSON:** answers of your own RAG system, scored with all four metrics. "
                    "Upload a JSON list with one record per answer:\n\n"
                    "```json\n"
                    "[\n"
                    "  {\n"
                    '    "system": "my-rag-v1",\n'
                    '    "user_input": "Question",\n'
                    '    "response": "Answer of your system",\n'
                    '    "retrieved_contexts": ["Chunk 1 passed to the model", "Chunk 2"],\n'
                    '    "reference": "Correct (ground-truth) answer",\n'
                    '    "sources": ["document.pdf"]\n'
                    "  }\n"
                    "]\n"
                    "```\n"
                    "`system` (optional) groups answers into rows of the results table, so several systems "
                    "can be compared in one file. `sources` is optional."
                )
                own_answers_file = gr.File(
                    label="Answers file (.pdf or .json)", file_types=[".pdf", ".json"], type="filepath"
                )
                own_testset_file = gr.File(
                    label="Saved testset (.json, optional)",
                    file_types=[".json"],
                    type="filepath",
                )
                gr.Markdown(
                    "If a testset is given, reference answers are taken from it (matched by question); "
                    "otherwise the reference answers in the answers file are used."
                )
                language_radio_3 = gr.Radio(
                    choices=LANGUAGES, value=DEFAULT_LANGUAGE, label="Language of the answers (used by the evaluator prompts)"
                )
                evaluator_dropdown_3 = gr.Dropdown(
                    choices=EVALUATOR_CHOICES,
                    value=DEFAULT_EVALUATOR_MODEL,
                    label="Evaluator (judge) model",
                    info="OpenRouter list prices as of 2026-12-23. Evaluation is input-heavy, so the input price drives cost.",
                )
                own_load_button = gr.Button("Load Answers")
                own_answers_html = gr.HTML(label="Answers")
                own_answers_pdf = gr.File(label="Download answers as PDF (before evaluation)")
                own_evaluate_button = gr.Button("Approve Answers & Run Evaluation", visible=False, variant="primary")
                own_results_html = gr.HTML(label="Results")
                own_results_pdf = gr.File(label="Download results as PDF")
                run_state_3 = gr.State()
                own_testset_state = gr.State()

                own_load_button.click(
                    fn=load_own_answers_step,
                    inputs=[own_answers_file, own_testset_file, language_radio_3],
                    outputs=[
                        run_state_3,
                        own_testset_state,
                        own_answers_html,
                        own_answers_pdf,
                        own_evaluate_button,
                        own_results_html,
                        own_results_pdf,
                    ],
                )
                own_evaluate_button.click(
                    fn=evaluate_answers_step,
                    inputs=[run_state_3, own_testset_state, evaluator_dropdown_3],
                    outputs=[own_results_html, own_results_pdf],
                )

    return app


if __name__ == "__main__":
    build_app().launch()
