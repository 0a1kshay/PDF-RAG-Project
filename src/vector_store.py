import uuid
from typing import List
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from src.config import Config
from src.models import DocumentChunk, SearchResult


class QdrantVectorStore:
    """
    Qdrant Cloud vector database wrapper.

    Handles:
    - Collection creation (idempotent)
    - Batch upsert with deterministic UUID point IDs
    - Cosine similarity search with explicit payload retrieval

    Distance metric: COSINE
    Reason: embeddings from all-MiniLM-L6-v2 are L2-normalized before storage.
    Cosine similarity on normalized vectors is mathematically equivalent to dot product
    and is the standard metric for sentence-transformer models.
    """

    def __init__(self, config: Config):
        self.config = config
        self.config.validate_for_ingestion()

        try:
            self.client = QdrantClient(
                url=self.config.QDRANT_URL,
                api_key=self.config.QDRANT_API_KEY,
                timeout=30.0,
            )
        except Exception as e:
            raise RuntimeError(f"Failed to connect to Qdrant Cloud: {e}") from e

    def ensure_collection(self, vector_size: int) -> None:
        """
        Create the Qdrant collection if it does not already exist.
        If the collection is present, skip creation to preserve existing data.
        """
        collection_name = self.config.QDRANT_COLLECTION
        try:
            collections = self.client.get_collections().collections
            exists = any(c.name == collection_name for c in collections)

            if not exists:
                print(f"  Creating collection '{collection_name}' (vector_size={vector_size}, distance=COSINE)...")
                self.client.create_collection(
                    collection_name=collection_name,
                    vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
                )
                print(f"  Collection '{collection_name}' created.")
            else:
                print(f"  Collection '{collection_name}' already exists — skipping creation.")
        except Exception as e:
            raise RuntimeError(
                f"Failed to verify/create Qdrant collection '{collection_name}': {e}"
            ) from e

    @staticmethod
    def _chunk_id_to_uuid(chunk_id: str) -> str:
        """
        Convert a deterministic string chunk ID into a stable UUID5.
        UUID5 is deterministic given the same namespace + name, making
        upserts idempotent — re-ingesting the same chunk overwrites the
        existing point rather than creating a duplicate.
        """
        return str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk_id))

    def upsert_chunks(
        self,
        chunks: List[DocumentChunk],
        vectors: List[List[float]],
        batch_size: int = 100,
    ) -> None:
        """
        Upsert document chunks and their embedding vectors into Qdrant in batches.
        Idempotent: deterministic UUID point IDs prevent duplicate entries on re-run.
        """
        if not chunks or not vectors:
            return

        if len(chunks) != len(vectors):
            raise ValueError(
                f"Chunk/vector count mismatch: {len(chunks)} chunks vs {len(vectors)} vectors."
            )

        collection_name = self.config.QDRANT_COLLECTION
        total = len(chunks)

        # Build all PointStruct objects upfront
        points: List[PointStruct] = []
        for chunk, vector in zip(chunks, vectors):
            point_id = self._chunk_id_to_uuid(chunk.chunk_id)
            payload = {
                "document": chunk.document,
                "page": chunk.page,
                "text": chunk.text,
                "chunk_id": chunk.chunk_id,
            }
            points.append(PointStruct(id=point_id, vector=vector, payload=payload))

        # Batch upsert with per-batch progress reporting
        try:
            for batch_start in range(0, total, batch_size):
                batch = points[batch_start : batch_start + batch_size]
                self.client.upsert(
                    collection_name=collection_name,
                    points=batch,
                )
                batch_end = min(batch_start + batch_size, total)
                print(f"  Upserted {batch_end}/{total} vectors...", end="\r")

            print(f"  Upserted {total}/{total} vectors.        ")  # clear \r line
        except Exception as e:
            raise RuntimeError(f"Failed to upsert vectors to Qdrant: {e}") from e

    def search(self, query_vector: List[float], top_k: int = 5) -> List[SearchResult]:
        """
        Perform cosine similarity search and return top-k results with full payload.

        Uses query_points() (current qdrant-client >= 1.7 API).
        with_payload=True is set explicitly to guarantee citation metadata is always returned.
        """
        collection_name = self.config.QDRANT_COLLECTION
        try:
            response = self.client.query_points(
                collection_name=collection_name,
                query=query_vector,
                limit=top_k,
                with_payload=True,
            )
            hits = response.points

            results: List[SearchResult] = []
            for hit in hits:
                payload = hit.payload or {}
                chunk = DocumentChunk(
                    chunk_id=payload.get("chunk_id", str(hit.id)),
                    document=payload.get("document", "unknown.pdf"),
                    page=int(payload.get("page", 1)),
                    text=payload.get("text", ""),
                )
                results.append(SearchResult(chunk=chunk, score=float(hit.score)))

            return results
        except Exception as e:
            raise RuntimeError(f"Qdrant similarity search failed: {e}") from e
