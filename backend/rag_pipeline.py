"""Generation for a single (retrieval setup, generation_model) pipeline from already-retrieved chunks."""

from langchain_core.documents import Document
from langchain_openai import ChatOpenAI


def answer_question(
    question: str, docs: list[Document], generation_config: dict[str, str], language: str = "English"
) -> dict:
    """Generate an answer from the given retrieved chunks using the given generation model config (model/base_url/api_key), returning a dict with the question, retrieved contexts, and answer."""
    context_text = "\n\n".join(doc.page_content for doc in docs)
    llm = ChatOpenAI(
        model=generation_config["model"],
        api_key=generation_config["api_key"],
        base_url=generation_config["base_url"],
    )
    prompt = (
        f"Context:\n{context_text}\n\n"
        f"Question: {question}\n\n"
        "Answer the question based only on the context above."
    )
    if language != "English":
        prompt += f" Answer in {language}."
    answer = llm.invoke(prompt).content
    return {
        "user_input": question,
        "retrieved_contexts": [doc.page_content for doc in docs],
        "response": answer,
        # Unique source documents of the retrieved chunks, in retrieval order.
        "sources": list(dict.fromkeys(doc.metadata.get("source", "unknown") for doc in docs)),
    }


def run_pipeline(
    questions: list[str], contexts: list[list[Document]], generation_config: dict[str, str], language: str = "English"
) -> list[dict]:
    """Run answer_question for every test question with its retrieved chunks (contexts[i] belongs to questions[i]), returning the list of result records.

    Retrieval is done once per retrieval setup by the caller and shared across generation models.
    """
    return [
        answer_question(question, docs, generation_config, language) for question, docs in zip(questions, contexts)
    ]
