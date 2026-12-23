"""Retrieval + generation for a single (embedding_model, generation_model) pipeline."""

from langchain_core.vectorstores import VectorStoreRetriever
from langchain_openai import ChatOpenAI


def answer_question(
    question: str, retriever: VectorStoreRetriever, generation_config: dict[str, str], language: str = "English"
) -> dict:
    """Retrieve relevant chunks for the question and generate an answer using the given generation model config (model/base_url/api_key), returning a dict with the question, retrieved contexts, and answer."""
    docs = retriever.invoke(question)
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
    }


def run_pipeline(
    questions: list[str], retriever: VectorStoreRetriever, generation_config: dict[str, str], language: str = "English"
) -> list[dict]:
    """Run answer_question for every test question against this pipeline's retriever and generation model config, returning the list of result records."""
    return [answer_question(question, retriever, generation_config, language) for question in questions]
