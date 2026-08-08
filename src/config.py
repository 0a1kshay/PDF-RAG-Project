import os
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Config:
    """
    Application configuration loaded from environment variables.
    All secrets must be provided via a .env file — never hard-coded.
    """

    # Qdrant Cloud credentials
    QDRANT_URL: str = field(default_factory=lambda: os.getenv("QDRANT_URL", ""))
    QDRANT_API_KEY: str = field(default_factory=lambda: os.getenv("QDRANT_API_KEY", ""))
    QDRANT_COLLECTION: str = field(default_factory=lambda: os.getenv("QDRANT_COLLECTION", "pdf_documents"))

    # OpenRouter credentials & model
    OPENROUTER_API_KEY: str = field(default_factory=lambda: os.getenv("OPENROUTER_API_KEY", ""))
    OPENROUTER_MODEL: str = field(default_factory=lambda: os.getenv("OPENROUTER_MODEL", "openrouter/auto"))

    # RAG pipeline tuning — configurable via .env
    RAG_SCORE_THRESHOLD: float = field(default_factory=lambda: float(os.getenv("RAG_SCORE_THRESHOLD", "0.45")))
    RAG_TOP_K: int = field(default_factory=lambda: int(os.getenv("RAG_TOP_K", "5")))

    # Local paths
    DATA_DIR: Path = field(default_factory=lambda: BASE_DIR / "data")

    # Embedding model — must match the model used at ingestion time
    EMBEDDING_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"

    def validate_for_ingestion(self) -> None:
        """Validate configuration required for document ingestion."""
        if not self.QDRANT_URL or not self.QDRANT_API_KEY:
            raise ValueError(
                "Missing Qdrant configuration. "
                "Please set QDRANT_URL and QDRANT_API_KEY in your .env file."
            )

    def validate_for_query(self) -> None:
        """Validate configuration required for query processing."""
        self.validate_for_ingestion()
        if not self.OPENROUTER_API_KEY:
            raise ValueError(
                "Missing OpenRouter API key. "
                "Please set OPENROUTER_API_KEY in your .env file."
            )


# Singleton config instance used across all modules
config = Config()
