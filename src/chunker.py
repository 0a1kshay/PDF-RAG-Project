import hashlib
from typing import List
from src.models import PageContent, DocumentChunk


def generate_chunk_id(document: str, page: int, chunk_index: int, text: str) -> str:
    """
    Generate a deterministic, collision-resistant chunk ID.
    Based on document filename, page number, chunk index, and first 80 chars of text.
    Used to create stable UUID5 point IDs in Qdrant, making upserts idempotent.
    """
    hash_input = f"{document}::p{page}::idx{chunk_index}::{text[:80]}"
    return hashlib.md5(hash_input.encode("utf-8")).hexdigest()


def chunk_page(
    page_content: PageContent,
    chunk_size: int = 600,
    chunk_overlap: int = 120,
) -> List[DocumentChunk]:
    """
    Split a single page's text into overlapping chunks while preserving page metadata.

    Strategy:
    - Chunks are approximately chunk_size characters long.
    - chunk_overlap characters of trailing context are included in the next chunk
      so that sentences split across a chunk boundary are still retrievable.
    - Word boundary detection: looks back up to 150 chars from the end of each chunk
      to avoid cutting mid-word.
    - Page boundaries are never crossed; every chunk retains the exact page number.

    Args:
        page_content: Extracted page text with document/page metadata.
        chunk_size: Target chunk size in characters (default 600).
        chunk_overlap: Overlap between consecutive chunks in characters (default 120).

    Returns:
        List of DocumentChunk objects, each with preserved metadata.
    """
    text = page_content.text
    if not text:
        return []

    # Short pages fit in a single chunk — no splitting needed
    if len(text) <= chunk_size:
        chunk_id = generate_chunk_id(page_content.document, page_content.page, 0, text)
        return [
            DocumentChunk(
                chunk_id=chunk_id,
                document=page_content.document,
                page=page_content.page,
                text=text,
            )
        ]

    chunks: List[DocumentChunk] = []
    start = 0
    text_length = len(text)
    chunk_index = 0

    while start < text_length:
        end = start + chunk_size

        if end < text_length:
            # Look back up to 150 chars from the target end to find a word boundary.
            # This range is relative to the absolute position, not chunk_size, avoiding
            # the narrow window bug where rfind could miss clean breaks in dense text.
            lookback_start = max(start + 1, end - 150)
            space_idx = text.rfind(" ", lookback_start, end)
            if space_idx != -1:
                end = space_idx

        chunk_text = text[start:end].strip()

        if chunk_text:
            chunk_id = generate_chunk_id(
                page_content.document, page_content.page, chunk_index, chunk_text
            )
            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    document=page_content.document,
                    page=page_content.page,
                    text=chunk_text,
                )
            )
            chunk_index += 1

        # Advance start with overlap; stop if we've reached the end
        start = end - chunk_overlap if end < text_length else text_length

    return chunks


def chunk_pages(
    pages: List[PageContent],
    chunk_size: int = 600,
    chunk_overlap: int = 120,
) -> List[DocumentChunk]:
    """
    Chunk all pages from all documents while maintaining document/page metadata.
    Page boundaries are never merged — each chunk belongs to exactly one page.
    """
    all_chunks: List[DocumentChunk] = []
    for page in pages:
        all_chunks.extend(chunk_page(page, chunk_size=chunk_size, chunk_overlap=chunk_overlap))
    return all_chunks
