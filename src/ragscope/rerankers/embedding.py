"""Order by embedding similarity. Useful after BM25; after vector search it changes nothing."""

import math

from ragscope.llm import Embedder
from ragscope.registry import register
from ragscope.rerankers import best
from ragscope.types import Chunk


@register("reranker", "embedding")
class EmbeddingReranker:
    def __init__(self, embedder: Embedder):
        self._embedder = embedder

    def rerank(self, question: str, chunks: list[Chunk], top_k: int) -> list[Chunk]:
        if not chunks:
            return []
        wanted, *vectors = self._embedder.embed([question, *(chunk.text for chunk in chunks)])
        return best(chunks, [_cosine(wanted, vector) for vector in vectors], top_k)


def _cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True)) / (math.hypot(*a) * math.hypot(*b) or 1)
