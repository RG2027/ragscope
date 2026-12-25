"""Vector search with Qdrant, inside this process. No server needed."""

from qdrant_client import QdrantClient, models

from ragscope.llm import Embedder
from ragscope.registry import register
from ragscope.types import Chunk

COLLECTION = "chunks"
SPARE = 50


@register("retriever", "vector")
class VectorRetriever:
    def __init__(self, embedder: Embedder):
        self._embedder = embedder
        self._client = QdrantClient(":memory:")

    def index(self, chunks: list[Chunk]) -> None:
        self._chunks = chunks
        vectors = self._embedder.embed([c.text for c in chunks])
        self._client.create_collection(
            COLLECTION,
            vectors_config=models.VectorParams(size=len(vectors[0]), distance=models.Distance.COSINE),
        )
        self._client.upsert(
            COLLECTION,
            points=[
                models.PointStruct(id=position, vector=vector)
                for position, (_, vector) in enumerate(zip(chunks, vectors, strict=True))
            ],
        )

    def search(self, question: str, top_k: int) -> list[Chunk]:
        [vector] = self._embedder.embed([question])
        # Equal scores come back in a changing order. Some spare results are read as well, so that the
        # limit does not cut between equal chunks before they are sorted.
        points = self._client.query_points(COLLECTION, query=vector, limit=top_k + SPARE).points
        ranked = sorted(points, key=lambda point: (-round(point.score, 6), point.id))
        return [self._chunks[point.id] for point in ranked[:top_k]]
