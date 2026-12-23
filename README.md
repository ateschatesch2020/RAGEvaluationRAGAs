# RAG Evaluation/Comparison Tool

Upload one or more PDFs and compare RAG (Retrieval-Augmented Generation) pipelines built from different models on [OpenRouter](https://openrouter.ai/) — frontier vs. open source — on both the **embedding model** (used to build the vector DB) and the **generation model** (used to answer questions from retrieved context). Every `embedding_model x generation_model` combination is scored with [RAGAs](https://github.com/explodinggradients/ragas) and shown as a color-graded results table in a Gradio UI.

## Architecture

```
frontend/app.py            Gradio UI only. Upload PDF -> "Run Comparison" -> colored results table.
                            Calls backend.orchestrator.run_full_comparison() in-process
                            (no separate HTTP/API server).

backend/
  config.py                Single source of truth: loads .env, defines the model lists
                            and constants (EMBEDDING_MODELS, GENERATION_MODELS, etc.).
  pdf_loader.py             PDF -> raw text.
  text_cleaning.py          One LLM cleanup pass (OCR noise, headers/footers, whitespace).
  chunking.py               Semantic chunking, run once per embedding model under comparison
                             (chunk boundaries depend on that model's embedding space).
  vector_store.py           One Chroma collection per embedding model.
  rag_pipeline.py           Retrieval + generation for one (embedding, generation) pair.
  testset_generation.py     RAGAs auto-generates a shared test set (questions + ground
                             truth) from the cleaned PDF text, once per run.
  evaluation.py             ragas.evaluate() per pipeline (faithfulness, answer relevancy,
                             context precision, context recall) + aggregation + HTML styling.
  orchestrator.py           Sequences everything above for one uploaded PDF.
  _ragas_compat.py          Compatibility shim (see "Known issues" below).
```

### Known issues / non-obvious bits

- **`backend/_ragas_compat.py`**: `ragas` unconditionally imports `langchain_community.chat_models.vertexai.ChatVertexAI` at module load time, just to register it in an internal list of supported chat model classes. That submodule was removed from `langchain-community>=0.4` as part of its provider-integration sunset, so `import ragas` would otherwise raise `ModuleNotFoundError`. This project never uses Vertex AI (OpenRouter is accessed only through `langchain_openai.ChatOpenAI`), so the shim registers a harmless placeholder class instead. It's imported at the top of `evaluation.py` and `testset_generation.py`, before any `ragas` import.
- `ragas` is pinned to `0.3.9` in `requirements.txt` because this is the version that was actually verified to work with the rest of the pinned stack (newer `ragas` releases hit the same `langchain_community` issue above).

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and fill in your key:

```
OPENROUTER_API_KEY=your_openrouter_api_key_here
```

## Running it

From the project root:

```bash
python -m frontend.app
```

**Important:** run it as a module (`python -m frontend.app`), not `python frontend/app.py` — the latter breaks the `backend` package import since `frontend/` is not the project root.

Gradio serves at `http://127.0.0.1:7860`.

## Usage

1. Upload one or more PDFs (they are combined into one knowledge base; test questions are generated across all of them).
2. Click **Run Comparison**.
3. Progress updates through: extracting text -> cleaning text -> generating test questions -> (per embedding model) chunking + building vector store -> (per embedding x generation pair) running the pipeline + evaluating -> aggregating results.
4. Read the colored results table: rows are `embedding_model / generation_model` pairs, columns are the four RAGAs metrics, shaded red (low) to green (high).
5. Expand **Generated Test Questions** to see the auto-generated questions and ground-truth answers used for scoring, for transparency.

To score existing answers, use the **Evaluate Own Answers** tab:

- **PDF**: an answers or results PDF exported by this tool. It holds no retrieved chunks, so only `answer_relevancy` and `answer_correctness` are scored. References come from the PDF, or from a saved testset if one is selected (matched by question).
- **JSON**: answers of your own RAG system, scored with all four metrics: a list of records with `user_input`, `response`, `retrieved_contexts` (list of chunk texts) and `reference`, plus optional `system` (one results row per system) and `sources`.

## Configuration

Everything tunable lives in `backend/config.py`:

- `EMBEDDING_MODELS` — list of OpenRouter embedding model ids compared.
- `GENERATION_MODELS` — dict mapping a display label to that model's connection config (`model`, `base_url`, `api_key`), so models from different providers (OpenRouter, a local Ollama server) can be compared side by side.
- `PREPROCESSING_MODEL` — used for the one-time text cleanup pass.
- `EVALUATOR_MODEL` / `EVALUATOR_EMBEDDING_MODEL` — used internally by RAGAs for testset generation and scoring.
- `TESTSET_SIZE` — default number of auto-generated test questions (selectable in the UI between `TESTSET_SIZE_MIN` and `TESTSET_SIZE_MAX`).

**Caveats:**
- OpenRouter's `/embeddings` endpoint supports a much smaller model catalog than its chat-completions endpoint. The open-source entry in `EMBEDDING_MODELS` is a best guess — verify it's actually available on OpenRouter's current embeddings model list before running, and edit the list if not.
- `GENERATION_MODELS` includes `"Mistral (Ollama)"`, which routes to a **local Ollama server** (`http://localhost:11434/v1`) instead of OpenRouter. Ollama must be installed and running, with the model pulled first (`ollama pull mistral`), or that pipeline will fail while the others still work.

## Cost/runtime note

Each run issues one generation call per question per pipeline, plus RAGAs's own judge LLM calls per metric per question, plus the one-time cleanup and testset generation calls. With the default 2 embedding models x 9 generation models, that's 18 pipelines x `TESTSET_SIZE` questions worth of generation + evaluation calls. Keep the model lists small and increase deliberately.
