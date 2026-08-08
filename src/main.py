import sys
import argparse
from src.config import config
from src.pdf_loader import load_all_pdfs
from src.chunker import chunk_pages
from src.embedder import Embedder
from src.vector_store import QdrantVectorStore
from src.rag import RAGPipeline


def run_ingestion() -> None:
    """
    One-time document ingestion pipeline.

    Steps:
    1. Validate Qdrant credentials
    2. Find and parse all PDFs in data/
    3. Chunk pages (preserving page metadata)
    4. Generate embeddings with sentence-transformers
    5. Create/verify Qdrant collection
    6. Batch upsert vectors and metadata into Qdrant
    """
    print("\n" + "=" * 52)
    print("  PDF RAG — Document Ingestion")
    print("=" * 52)

    config.validate_for_ingestion()

    try:
        # Step 1: Discover and parse PDFs
        pdf_files = sorted(config.DATA_DIR.glob("*.pdf"))
        print(f"\n[1/4] Scanning '{config.DATA_DIR}' for PDFs...")
        print(f"  Found {len(pdf_files)} PDF file(s).")

        pages = load_all_pdfs(config.DATA_DIR)
        print(f"  Extracted {len(pages)} page(s) with valid text.")

        # Step 2: Chunk all pages
        print("\n[2/4] Chunking pages...")
        chunks = chunk_pages(pages, chunk_size=600, chunk_overlap=120)
        print(f"  Created {len(chunks)} chunk(s).")

        # Step 3: Generate embeddings (progress bar shown)
        print(f"\n[3/4] Loading embedding model '{config.EMBEDDING_MODEL_NAME}'...")
        embedder = Embedder(model_name=config.EMBEDDING_MODEL_NAME)
        print(f"  Model loaded. Vector dimension: {embedder.vector_size}.")
        print("  Generating embeddings (this may take a few minutes for large datasets)...")

        texts = [chunk.text for chunk in chunks]
        vectors = embedder.embed_texts(texts, show_progress=True)

        # Step 4: Connect to Qdrant and upsert
        print(f"\n[4/4] Connecting to Qdrant Cloud...")
        vector_store = QdrantVectorStore(config=config)
        vector_store.ensure_collection(vector_size=embedder.vector_size)
        print("  Upserting vectors into Qdrant (batches of 100)...")
        vector_store.upsert_chunks(chunks, vectors, batch_size=100)

        print("\n" + "=" * 52)
        print("  Ingestion completed successfully!")
        print("=" * 52)
        print(f"  PDFs processed : {len(pdf_files)}")
        print(f"  Pages extracted: {len(pages)}")
        print(f"  Chunks indexed : {len(chunks)}")
        print(f"  Vector size    : {embedder.vector_size}")
        print(f"  Collection     : {config.QDRANT_COLLECTION}")
        print("=" * 52 + "\n")

    except Exception as e:
        print(f"\n[ERROR] Ingestion failed: {e}", file=sys.stderr)
        sys.exit(1)


def run_cli() -> None:
    """
    Interactive CLI question-answering mode.

    Loads the RAG pipeline once, then accepts repeated questions
    without re-processing PDFs or re-loading the embedding model
    between questions.
    """
    print("\n" + "=" * 52)
    print("  PDF RAG Assistant")
    print("=" * 52)
    print("  Answers are based ONLY on ingested PDF documents.")
    print("  Type 'exit' or 'quit' to stop.\n")

    try:
        config.validate_for_query()
        rag = RAGPipeline(config=config)
    except Exception as e:
        print(f"[ERROR] Initialization failed: {e}", file=sys.stderr)
        sys.exit(1)

    while True:
        try:
            user_input = input("Question: ").strip()

            if not user_input:
                continue

            if user_input.lower() in {"exit", "quit", "q"}:
                print("Goodbye!")
                break

            print("\nSearching context and generating answer...\n")

            response = rag.answer_question(user_input)

            print(response.format_output())
            print("\n" + "-" * 52 + "\n")

        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"\n[ERROR] {e}\n", file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="PDF RAG Assistant — powered by Qdrant + OpenRouter",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python -m src.main --ingest   # One-time PDF ingestion into Qdrant\n"
            "  python -m src.main            # Interactive Q&A mode"
        ),
    )
    parser.add_argument(
        "--ingest",
        action="store_true",
        help="Ingest all PDF files from data/ into Qdrant Cloud (run once before querying)",
    )

    args = parser.parse_args()

    if args.ingest:
        run_ingestion()
    else:
        run_cli()


if __name__ == "__main__":
    main()
