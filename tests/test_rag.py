import pytest
from unittest.mock import MagicMock, patch
from src.models import PageContent, DocumentChunk, SearchResult, Citation, RAGResponse
from src.chunker import chunk_page, chunk_pages
from src.pdf_loader import clean_text
from src.config import Config
from src.rag import RAGPipeline, UNSUPPORTED_MSG


# ---------------------------------------------------------------------------
# Tests: PDF text cleaning
# ---------------------------------------------------------------------------

def test_pdf_text_cleaning_preserves_content():
    """
    Verify clean_text() strips excess whitespace but preserves actual content.
    This covers requirement: 'Normalize unnecessary whitespace'.
    """
    raw = "  Line one   \n\n   Line two  \n   \n Line three \n"
    result = clean_text(raw)
    assert "Line one" in result
    assert "Line two" in result
    assert "Line three" in result
    # Leading/trailing spaces removed from each line
    for line in result.splitlines():
        assert line == line.strip()


def test_pdf_text_cleaning_removes_blank_lines():
    """Verify that completely blank lines are removed."""
    raw = "First\n\n\nSecond"
    result = clean_text(raw)
    lines = result.splitlines()
    assert all(line.strip() for line in lines), "Blank lines should be removed"


# ---------------------------------------------------------------------------
# Tests: Chunking with metadata preservation
# ---------------------------------------------------------------------------

def test_chunk_metadata_preservation():
    """
    Critical: every chunk must carry the exact document filename and 1-based page number.
    Losing metadata would cause citation hallucination.
    """
    page = PageContent(
        document="handbook.pdf",
        page=17,
        text="All full-time employees receive 24 days of annual leave per calendar year.",
    )
    chunks = chunk_page(page, chunk_size=30, chunk_overlap=10)

    assert len(chunks) > 1, "Short chunk_size should produce multiple chunks"
    for chunk in chunks:
        assert chunk.document == "handbook.pdf", "Document name must be preserved"
        assert chunk.page == 17, "Page number must be preserved (1-based)"
        assert chunk.chunk_id is not None and chunk.chunk_id != ""
        assert len(chunk.text) > 0


def test_chunk_page_short_text_single_chunk():
    """Text shorter than chunk_size must produce exactly one chunk."""
    page = PageContent(document="doc.pdf", page=1, text="Short text.")
    chunks = chunk_page(page, chunk_size=600, chunk_overlap=120)
    assert len(chunks) == 1
    assert chunks[0].text == "Short text."
    assert chunks[0].document == "doc.pdf"
    assert chunks[0].page == 1


def test_chunk_page_empty_text_returns_empty():
    """Empty page text should return an empty chunk list — not crash."""
    page = PageContent(document="empty.pdf", page=3, text="")
    chunks = chunk_page(page, chunk_size=600, chunk_overlap=120)
    assert chunks == []


def test_chunk_ids_are_deterministic():
    """
    Same input must always produce the same chunk IDs.
    Deterministic IDs are required for idempotent Qdrant upserts.
    """
    page = PageContent(document="test.pdf", page=2, text="A" * 1500)
    chunks_a = chunk_page(page, chunk_size=600, chunk_overlap=120)
    chunks_b = chunk_page(page, chunk_size=600, chunk_overlap=120)
    assert [c.chunk_id for c in chunks_a] == [c.chunk_id for c in chunks_b]


def test_chunk_pages_multi_page():
    """chunk_pages() must process multiple pages and never mix their metadata."""
    pages = [
        PageContent(document="a.pdf", page=1, text="Content from page 1. " * 30),
        PageContent(document="a.pdf", page=2, text="Content from page 2. " * 30),
    ]
    chunks = chunk_pages(pages)
    page1_chunks = [c for c in chunks if c.page == 1]
    page2_chunks = [c for c in chunks if c.page == 2]
    assert len(page1_chunks) > 0
    assert len(page2_chunks) > 0
    # Metadata must never bleed between pages
    assert all(c.document == "a.pdf" for c in chunks)


# ---------------------------------------------------------------------------
# Tests: Citation formatting
# ---------------------------------------------------------------------------

def test_citation_format_output():
    """Verify citation structure and formatted output matches expected format."""
    citation = Citation(
        document="employee_handbook.pdf",
        page=17,
        retrieved_text="All full-time employees receive 24 days of annual leave...",
    )
    response = RAGResponse(
        answer="Employees are entitled to 24 annual leave days.",
        citations=[citation],
    )

    output = response.format_output()
    assert "Answer:\nEmployees are entitled to 24 annual leave days." in output
    assert "Sources:" in output
    assert "1. Document: employee_handbook.pdf" in output
    assert "Page: 17" in output
    assert 'Retrieved Text:\n   "All full-time employees receive 24 days of annual leave..."' in output


def test_no_citations_output_omits_sources_section():
    """When citations list is empty, the Sources section must not appear."""
    response = RAGResponse(answer=UNSUPPORTED_MSG, citations=[])
    output = response.format_output()
    assert "Sources:" not in output
    assert UNSUPPORTED_MSG in output


# ---------------------------------------------------------------------------
# Tests: RAG pipeline — hallucination protection
# ---------------------------------------------------------------------------

@patch("src.rag.Embedder")
@patch("src.rag.QdrantVectorStore")
@patch("src.rag.OpenRouterClient")
def test_unknown_question_below_threshold_no_llm_call(mock_llm_cls, mock_vs_cls, mock_emb_cls):
    """
    CRITICAL: If every retrieved score is below RAG_SCORE_THRESHOLD,
    the pipeline MUST refuse without calling the LLM.
    Calling the LLM on low-confidence context risks hallucination.
    """
    mock_config = Config(
        QDRANT_URL="https://mock.qdrant.cloud",
        QDRANT_API_KEY="mock_key",
        OPENROUTER_API_KEY="mock_openrouter_key",
        RAG_SCORE_THRESHOLD=0.45,
        RAG_TOP_K=5,
    )

    mock_emb = mock_emb_cls.return_value
    mock_emb.embed_query.return_value = [0.1] * 384

    low_score_chunk = DocumentChunk(
        chunk_id="chk1", document="random.pdf", page=1,
        text="Irrelevant content about outer space.",
    )
    mock_vs = mock_vs_cls.return_value
    mock_vs.search.return_value = [SearchResult(chunk=low_score_chunk, score=0.20)]

    mock_llm = mock_llm_cls.return_value

    pipeline = RAGPipeline(config=mock_config)
    pipeline.vector_store = mock_vs
    pipeline.embedder = mock_emb
    pipeline.llm_client = mock_llm

    result = pipeline.answer_question("What is the leave policy?")

    assert result.answer == UNSUPPORTED_MSG
    assert result.citations == []
    mock_llm.generate_answer.assert_not_called()  # LLM must NOT be invoked


@patch("src.rag.Embedder")
@patch("src.rag.QdrantVectorStore")
@patch("src.rag.OpenRouterClient")
def test_empty_question_returns_refusal(mock_llm_cls, mock_vs_cls, mock_emb_cls):
    """An empty or whitespace-only question must return refusal without any API calls."""
    mock_config = Config(
        QDRANT_URL="https://mock.qdrant.cloud",
        QDRANT_API_KEY="mock_key",
        OPENROUTER_API_KEY="mock_key",
    )
    mock_vs = mock_vs_cls.return_value
    mock_emb = mock_emb_cls.return_value
    mock_llm = mock_llm_cls.return_value

    pipeline = RAGPipeline(config=mock_config)
    pipeline.vector_store = mock_vs
    pipeline.embedder = mock_emb
    pipeline.llm_client = mock_llm

    for bad_input in ("", "   ", "\n\t"):
        result = pipeline.answer_question(bad_input)
        assert result.answer == UNSUPPORTED_MSG
        assert result.citations == []

    mock_emb.embed_query.assert_not_called()
    mock_llm.generate_answer.assert_not_called()


@patch("src.rag.Embedder")
@patch("src.rag.QdrantVectorStore")
@patch("src.rag.OpenRouterClient")
def test_successful_rag_query_with_citations(mock_llm_cls, mock_vs_cls, mock_emb_cls):
    """
    Verify end-to-end RAG: retrieval above threshold calls LLM and
    citation metadata comes from Qdrant payload (not from LLM output).
    """
    mock_config = Config(
        QDRANT_URL="https://mock.qdrant.cloud",
        QDRANT_API_KEY="mock_key",
        OPENROUTER_API_KEY="mock_openrouter_key",
        RAG_SCORE_THRESHOLD=0.45,
        RAG_TOP_K=5,
    )

    mock_emb = mock_emb_cls.return_value
    mock_emb.embed_query.return_value = [0.5] * 384

    relevant_chunk = DocumentChunk(
        chunk_id="chk_leave",
        document="handbook.pdf",
        page=17,
        text="Full-time employees receive 24 days of annual leave.",
    )
    mock_vs = mock_vs_cls.return_value
    mock_vs.search.return_value = [SearchResult(chunk=relevant_chunk, score=0.85)]

    mock_llm = mock_llm_cls.return_value
    mock_llm.generate_answer.return_value = "Full-time employees get 24 days of annual leave."

    pipeline = RAGPipeline(config=mock_config)
    pipeline.vector_store = mock_vs
    pipeline.embedder = mock_emb
    pipeline.llm_client = mock_llm

    result = pipeline.answer_question("How many leave days do employees get?")

    assert "24 days of annual leave" in result.answer
    assert len(result.citations) == 1
    # Citation data comes from Qdrant payload, not LLM
    assert result.citations[0].document == "handbook.pdf"
    assert result.citations[0].page == 17
    assert result.citations[0].retrieved_text == "Full-time employees receive 24 days of annual leave."
    mock_llm.generate_answer.assert_called_once()


@patch("src.rag.Embedder")
@patch("src.rag.QdrantVectorStore")
@patch("src.rag.OpenRouterClient")
def test_llm_refusal_propagated_cleanly(mock_llm_cls, mock_vs_cls, mock_emb_cls):
    """
    If the LLM returns the exact refusal phrase (context wasn't sufficient),
    the pipeline must return the standard refusal with no citations.
    """
    mock_config = Config(
        QDRANT_URL="https://mock.qdrant.cloud",
        QDRANT_API_KEY="mock_key",
        OPENROUTER_API_KEY="mock_key",
        RAG_SCORE_THRESHOLD=0.45,
    )

    mock_emb = mock_emb_cls.return_value
    mock_emb.embed_query.return_value = [0.5] * 384

    borderline_chunk = DocumentChunk(
        chunk_id="chk_b", document="doc.pdf", page=5,
        text="Some tangentially related legal text.",
    )
    mock_vs = mock_vs_cls.return_value
    mock_vs.search.return_value = [SearchResult(chunk=borderline_chunk, score=0.60)]

    mock_llm = mock_llm_cls.return_value
    # LLM decides the context doesn't answer the question and returns the refusal phrase
    mock_llm.generate_answer.return_value = UNSUPPORTED_MSG

    pipeline = RAGPipeline(config=mock_config)
    pipeline.vector_store = mock_vs
    pipeline.embedder = mock_emb
    pipeline.llm_client = mock_llm

    result = pipeline.answer_question("What is the exact salary figure?")

    assert result.answer == UNSUPPORTED_MSG
    assert result.citations == []
