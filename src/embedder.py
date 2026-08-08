from typing import List, Optional


class Embedder:
    """
    Embedding generator wrapping sentence-transformers.

    Model: sentence-transformers/all-MiniLM-L6-v2
    Output dimensions: 384 (detected dynamically — never hard-coded)
    Normalization: L2-normalized so cosine similarity == dot product

    The model is loaded lazily on first use to keep import time fast
    and allow tests to mock this class without triggering a download.

    The SAME model instance must be used for both document chunks (ingestion)
    and user queries (retrieval) to guarantee embedding space consistency.
    """

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._model = None  # Lazy-loaded on first call to embed_texts / embed_query

    def _load_model(self):
        """Load the SentenceTransformer model on first use."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
        return self._model

    @property
    def vector_size(self) -> int:
        """Return the embedding output dimension detected from the loaded model."""
        return self._load_model().get_sentence_embedding_dimension()

    def embed_texts(self, texts: List[str], show_progress: bool = False) -> List[List[float]]:
        """
        Generate L2-normalized embeddings for a list of text strings.

        Args:
            texts: List of strings to embed.
            show_progress: Set True during ingestion to display a tqdm progress bar.

        Returns:
            List of float vectors, one per input string.
        """
        if not texts:
            return []
        model = self._load_model()
        embeddings = model.encode(
            texts,
            normalize_embeddings=True,   # L2 normalize — required for correct cosine search
            show_progress_bar=show_progress,
            batch_size=64,               # Efficient batch size for CPU inference
        )
        return embeddings.tolist()

    def embed_query(self, query: str) -> List[float]:
        """
        Generate a single L2-normalized embedding for a user query.
        No progress bar needed for single-string inference.
        """
        model = self._load_model()
        embedding = model.encode(
            query,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return embedding.tolist()
