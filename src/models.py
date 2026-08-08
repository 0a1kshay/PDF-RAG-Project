from dataclasses import dataclass, field
from typing import List

@dataclass
class PageContent:
    """Represents text extracted from a single PDF page."""
    document: str
    page: int  # 1-based page index
    text: str

@dataclass
class DocumentChunk:
    """Represents a single chunk of text with document and page metadata."""
    chunk_id: str
    document: str
    page: int  # 1-based page index
    text: str

@dataclass
class SearchResult:
    """Represents a chunk retrieved from Qdrant vector store with similarity score."""
    chunk: DocumentChunk
    score: float

@dataclass
class Citation:
    """Represents a citation source generated from retrieved Qdrant payload."""
    document: str
    page: int
    retrieved_text: str

    def format(self, index: int) -> str:
        """Format citation for display."""
        return (
            f"{index}. Document: {self.document}\n"
            f"   Page: {self.page}\n"
            f"   Retrieved Text:\n"
            f'   "{self.retrieved_text}"'
        )

@dataclass
class RAGResponse:
    """Final answer and citations returned by the RAG system."""
    answer: str
    citations: List[Citation] = field(default_factory=list)

    def format_output(self) -> str:
        """Format final RAG response with citations for CLI display."""
        if not self.citations:
            return f"Answer:\n{self.answer}"
        
        formatted_sources = "\n\n".join(
            citation.format(i + 1) for i, citation in enumerate(self.citations)
        )
        return f"Answer:\n{self.answer}\n\nSources:\n\n{formatted_sources}"
