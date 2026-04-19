"""Unit tests for graphrag_assistant.providers.base ABCs.

Six tests covering:
  - Cannot instantiate EmbeddingProvider directly (TypeError)
  - Cannot instantiate GenerationProvider directly (TypeError)
  - Cannot instantiate VectorProvider directly (TypeError)
  - Partial subclass (missing methods) raises TypeError at instantiation
  - Complete concrete subclass instantiates without error
  - VectorProvider.search signature has node_ids param with default None
"""
from __future__ import annotations

import inspect

import pytest

from graphrag_assistant.providers.base import (
    EmbeddingProvider,
    GenerationProvider,
    VectorProvider,
)
from graphrag_assistant.schemas import AnswerSchema, RetrievalDebug


def test_embedding_provider_not_instantiable() -> None:
    with pytest.raises(TypeError, match="abstract") as exc_info:
        EmbeddingProvider()  # type: ignore[abstract]
    assert "embed" in str(exc_info.value)


def test_generation_provider_not_instantiable() -> None:
    with pytest.raises(TypeError, match="abstract") as exc_info:
        GenerationProvider()  # type: ignore[abstract]
    assert "generate" in str(exc_info.value)


def test_vector_provider_not_instantiable() -> None:
    with pytest.raises(TypeError, match="abstract") as exc_info:
        VectorProvider()  # type: ignore[abstract]
    assert "search" in str(exc_info.value)


def test_partial_subclass_raises_type_error() -> None:
    class _Partial(EmbeddingProvider):
        pass  # embed is not implemented

    with pytest.raises(TypeError, match="abstract") as exc_info:
        _Partial()  # type: ignore[abstract]
    assert "embed" in str(exc_info.value)


def test_complete_subclass_instantiates() -> None:
    class _Complete(EmbeddingProvider, GenerationProvider, VectorProvider):
        def embed(self, texts: list[str]) -> list[list[float]]:
            return []

        def generate(
            self,
            prompt: str,
            graph_facts: list[dict],
            chunks: list[dict],
        ) -> AnswerSchema:
            return AnswerSchema(
                answer="",
                graph_evidence=[],
                text_citations=[],
                retrieval_debug=RetrievalDebug(
                    graph_query="",
                    entity_matches=[],
                    retrieved_node_ids=[],
                    chunk_ids=[],
                    timings={},
                ),
                mode="plain_rag",
            )

        def search(
            self,
            vector: list[float],
            top_k: int,
            node_ids: list[str] | None = None,
        ) -> list[dict]:
            return []

    instance = _Complete()
    assert isinstance(instance, EmbeddingProvider)
    assert isinstance(instance, GenerationProvider)
    assert isinstance(instance, VectorProvider)

    embeddings = instance.embed(["hello"])
    assert embeddings == []

    answer = instance.generate(prompt="q", graph_facts=[], chunks=[])
    assert answer.answer == ""
    assert answer.mode == "plain_rag"

    results = instance.search(vector=[0.0], top_k=1, node_ids=None)
    assert results == []


def test_vector_provider_search_has_node_ids_param() -> None:
    sig = inspect.signature(VectorProvider.search)
    assert "node_ids" in sig.parameters
    assert sig.parameters["node_ids"].default is None
