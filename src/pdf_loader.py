import fitz  # PyMuPDF
from pathlib import Path
from typing import List
from src.models import PageContent

def clean_text(text: str) -> str:
    """
    Normalize unnecessary whitespace in extracted text while preserving line structure.
    """
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return "\n".join(lines)

def load_pdf_file(pdf_path: Path) -> List[PageContent]:
    """
    Extract text and metadata page-by-page from a single PDF file.
    Uses 1-based page numbering.
    """
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    filename = pdf_path.name
    page_contents: List[PageContent] = []

    try:
        doc = fitz.open(str(pdf_path))
    except Exception as e:
        raise ValueError(f"Failed to parse PDF '{filename}': {e}") from e

    try:
        for page_idx in range(len(doc)):
            page_num = page_idx + 1  # 1-based page numbering
            try:
                page = doc.load_page(page_idx)
                raw_text = page.get_text()
                cleaned = clean_text(raw_text)

                if cleaned:  # Ignore completely empty pages
                    page_contents.append(
                        PageContent(
                            document=filename,
                            page=page_num,
                            text=cleaned
                        )
                    )
            except Exception as page_err:
                print(f"Warning: Could not extract page {page_num} of '{filename}': {page_err}")
    finally:
        doc.close()

    return page_contents

def load_all_pdfs(data_dir: Path) -> List[PageContent]:
    """
    Find and process all PDF files in data_dir.
    Returns a flat list of PageContent instances.
    """
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory '{data_dir}' does not exist.")

    pdf_files = sorted(list(data_dir.glob("*.pdf")))
    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found in directory '{data_dir}'. "
            "Please download the PDFs and place them inside the 'data/' folder."
        )

    all_pages: List[PageContent] = []
    processed_count = 0

    for pdf_path in pdf_files:
        try:
            pages = load_pdf_file(pdf_path)
            all_pages.extend(pages)
            processed_count += 1
        except Exception as e:
            print(f"Error loading '{pdf_path.name}': {e}")

    if not all_pages:
        raise ValueError("No text could be extracted from the PDF files in 'data/'.")

    return all_pages