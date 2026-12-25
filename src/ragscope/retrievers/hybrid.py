"""Vector and BM25 search together, merged with Reciprocal Rank Fusion.

Only the ranks count, because the scores of the two searches are not on the same scale.
"""

from collections import defaultdict

from ragscope.llm import Embedder
from ragscope.registry import register
from ragscope.retrievers.bm25 import Bm25Retriever
from ragscope.retrievers.vector import VectorRetriever
from ragscope.types import Chunk


@register("retriever", "hybrid")
class HybridRetriever:
    """`depth` is how many results each search contributes. A larger `rrf_k` flattens the ranking."""

    def __init__(self, embedder: Embedder, depth: int = 20, rrf_k: int = 60):
        self._searches = [VectorRetriever(embedder), Bm25Retriever(embedder)]
        self._depth, self._rrf_k = depth, rrf_k

    def index(self, chunks: list[Chunk]) -> None:
        for search in self._searches:
            search.index(chunks)

    def search(self, question: str, top_k: int) -> list[Chunk]:
        found = [search.search(question, max(self._depth, top_k)) for search in self._searches]
        scores: dict[Chunk, float] = defaultdict(float)
        for chunks in found:
            for rank, chunk in enumerate(chunks[: self._depth], start=1):
                scores[chunk] += 1 / (self._rrf_k + rank)
        merged = sorted(scores, key=scores.__getitem__, reverse=True)
        # Chunks below `depth` only fill up the end, so a larger top_k never changes the first results.
        rest = [chunk for chunks in found for chunk in chunks[self._depth :]]
        return list(dict.fromkeys([*merged, *rest]))[:top_k]
