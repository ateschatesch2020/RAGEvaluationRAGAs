"""Auto-generation of a shared RAGAs test set (questions + ground truth) from the cleaned PDF text.

Runs once per overall comparison run, so every pipeline is evaluated against
the same fixed test set.
"""

from backend import _ragas_compat  # noqa: F401  (must run before any ragas import)

import asyncio

import pandas as pd
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.testset import TestsetGenerator
from ragas.testset.graph import KnowledgeGraph, Node, NodeType
from ragas.testset.synthesizers import default_query_distribution
from ragas.testset.transforms import apply_transforms, default_transforms

from backend.config import (
    EVALUATOR_EMBEDDING_MODEL,
    EVALUATOR_MODEL,
    OPENROUTER_API_KEY,
    OPENROUTER_BASE_URL,
    TESTSET_SIZE,
)


def generate_testset(cleaned_text: str, language: str = "English", testset_size: int = TESTSET_SIZE) -> pd.DataFrame:
    """Generate a synthetic RAGAs test set (questions + ground-truth answers) in the given language from the cleaned document text."""
    generator_llm = LangchainLLMWrapper(
        ChatOpenAI(
            model=EVALUATOR_MODEL,
            api_key=OPENROUTER_API_KEY,
            base_url=OPENROUTER_BASE_URL,
        )
    )
    generator_embeddings = LangchainEmbeddingsWrapper(
        OpenAIEmbeddings(
            model=EVALUATOR_EMBEDDING_MODEL,
            api_key=OPENROUTER_API_KEY,
            base_url=OPENROUTER_BASE_URL,
        )
    )
    generator = TestsetGenerator(llm=generator_llm, embedding_model=generator_embeddings)
    docs = [Document(page_content=cleaned_text)]
    if language == "English":
        dataset = generator.generate_with_langchain_docs(docs, testset_size=testset_size)
        return dataset.to_pandas()

    # Non-English: build the knowledge graph the same way generate_with_langchain_docs
    # does, so the default query distribution can be filtered against it and its
    # synthesizer prompts adapted to the target language before generation.
    kg = KnowledgeGraph(
        nodes=[Node(type=NodeType.DOCUMENT, properties={"page_content": cleaned_text, "document_metadata": {}})]
    )
    apply_transforms(kg, default_transforms(documents=docs, llm=generator_llm, embedding_model=generator_embeddings))
    generator.knowledge_graph = kg
    query_distribution = default_query_distribution(generator_llm, kg)
    for synthesizer, _ in query_distribution:
        synthesizer.set_prompts(**asyncio.run(synthesizer.adapt_prompts(language.lower(), llm=generator_llm)))
    dataset = generator.generate(testset_size=testset_size, query_distribution=query_distribution)
    return dataset.to_pandas()
