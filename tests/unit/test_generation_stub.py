"""Unit tests for TemplateGenerationProvider."""
from __future__ import annotations

import pytest

from graphrag_assistant.providers.base import GenerationProvider
from graphrag_assistant.providers.generation_stub import (
    _FALLBACK_ANSWER,
    _GRAPH_QUERY_STUB,
    TemplateGenerationProvider,
)
from graphrag_assistant.schemas import AnswerSchema, RetrievalDebug

_FACT = {
    "source_id": "company:1",
    "target_id": "company:2",
    "label": "SUPPLIES",
}
_CHUNK = {
    "doc_id": "doc:1",
    "chunk_id": "chunk:1",
    "text": "Acme Corp supplies widgets to Beta Inc under contract C-001.",
}


@pytest.fixture()
def provider() -> TemplateGenerationProvider:
    return TemplateGenerationProvider()


def test_both_populated_returns_valid_schema(provider: TemplateGenerationProvider) -> None:
    result = provider.generate(
        "[mode:graph_rag] Which company supplies widgets?",
        graph_facts=[_FACT],
        chunks=[_CHUNK],
    )
    assert isinstance(result, AnswerSchema)
    assert len(result.graph_evidence) > 0
    assert len(result.text_citations) > 0


def test_empty_graph_facts_returns_valid_schema(
    provider: TemplateGenerationProvider,
) -> None:
    result = provider.generate(
        "[mode:graph_rag] Query",
        graph_facts=[],
        chunks=[_CHUNK],
    )
    assert isinstance(result, AnswerSchema)
    assert result.graph_evidence == []
    assert len(result.text_citations) > 0


def test_empty_graph_facts_has_empty_graph_evidence(
    provider: TemplateGenerationProvider,
) -> None:
    result = provider.generate(
        "[mode:graph_rag] Query",
        graph_facts=[],
        chunks=[_CHUNK],
    )
    assert result.graph_evidence == []


def test_empty_chunks_returns_valid_schema(
    provider: TemplateGenerationProvider,
) -> None:
    result = provider.generate(
        "[mode:graph_rag] Query",
        graph_facts=[_FACT],
        chunks=[],
    )
    assert isinstance(result, AnswerSchema)
    assert result.text_citations == []
    assert len(result.graph_evidence) > 0


def test_empty_chunks_has_empty_text_citations(
    provider: TemplateGenerationProvider,
) -> None:
    result = provider.generate(
        "[mode:graph_rag] Query",
        graph_facts=[_FACT],
        chunks=[],
    )
    assert result.text_citations == []


def test_both_empty_returns_valid_schema(
    provider: TemplateGenerationProvider,
) -> None:
    result = provider.generate(
        "[mode:graph_rag] Query",
        graph_facts=[],
        chunks=[],
    )
    assert isinstance(result, AnswerSchema)
    assert result.graph_evidence == []
    assert result.text_citations == []
    assert isinstance(result.retrieval_debug, RetrievalDebug)
    assert result.retrieval_debug.entity_matches == []
    assert result.retrieval_debug.retrieved_node_ids == []
    assert result.retrieval_debug.chunk_ids == []
    assert isinstance(result.answer, str)
    assert result.answer == _FALLBACK_ANSWER


def test_both_empty_answer_is_non_empty(
    provider: TemplateGenerationProvider,
) -> None:
    result = provider.generate(
        "[mode:graph_rag] Query",
        graph_facts=[],
        chunks=[],
    )
    assert len(result.answer) > 0


def test_mode_plain_rag(provider: TemplateGenerationProvider) -> None:
    result = provider.generate(
        "[mode:plain_rag] Query",
        graph_facts=[],
        chunks=[],
    )
    assert result.mode == "plain_rag"


def test_mode_graph_rag(provider: TemplateGenerationProvider) -> None:
    result = provider.generate(
        "[mode:graph_rag] Query",
        graph_facts=[],
        chunks=[],
    )
    assert result.mode == "graph_rag"


def test_citation_quote_truncated_at_200_chars(
    provider: TemplateGenerationProvider,
) -> None:
    long_text = "x" * 300
    chunk = {"doc_id": "doc:1", "chunk_id": "chunk:1", "text": long_text}
    result = provider.generate(
        "[mode:plain_rag] Query",
        graph_facts=[],
        chunks=[chunk],
    )
    assert len(result.text_citations[0].quote) == 200


def test_isinstance_check(provider: TemplateGenerationProvider) -> None:
    assert isinstance(provider, GenerationProvider)
    assert callable(provider.generate)


def test_retrieval_debug_graph_query_is_plain_string_not_list_repr(
    provider: TemplateGenerationProvider,
) -> None:
    result = provider.generate(
        "[mode:graph_rag] Query",
        graph_facts=[_FACT],
        chunks=[],
    )
    gq = result.retrieval_debug.graph_query
    assert isinstance(gq, str)
    # A Python list repr starts with '['; reject it explicitly.
    assert not gq.startswith("["), f"graph_query looks like a list repr: {gq!r}"


def test_retrieval_debug_graph_query_equals_graph_traversal_constant(
    provider: TemplateGenerationProvider,
) -> None:
    result = provider.generate(
        "[mode:graph_rag] Query",
        graph_facts=[_FACT],
        chunks=[_CHUNK],
    )
    assert result.retrieval_debug.graph_query == _GRAPH_QUERY_STUB
    assert result.retrieval_debug.graph_query == "GRAPH_TRAVERSAL"
