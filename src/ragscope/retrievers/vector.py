"""Vector search with Qdrant, inside this process. No server needed."""

from qdrant_client import QdrantClient, models

from ragscope.llm import Embedder
from ragscope.registry import register
from ragscope.types import Chunk

COLLECTION = "chunks"


@register("retriever", "vector")
class VectorRetriever:
    def __init__(self, embedder: Embedder):
        self._embedder = embedder
        self._client = QdrantClient(":memory:")

    def index(self, chunks: list[Chunk]) -> None:
        vectors = self._embedder.embed([c.text for c in chunks])
        self._client.create_collection(
            COLLECTION,
            vectors_config=models.VectorParams(size=len(vectors[0]), distance=models.Distance.COSINE),
        )
        self._client.upsert(
            COLLECTION,
            points=[
                models.PointStruct(id=i, vector=vector, payload={"source": chunk.source, "text": chunk.text})
                for i, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True))
            ],
        )

    def search(self, question: str, top_k: int) -> list[Chunk]:
        [vector] = self._embedder.embed([question])
        points = self._client.query_points(COLLECTION, query=vector, limit=top_k).points
        return [Chunk(p.payload["source"], p.payload["text"]) for p in points]
