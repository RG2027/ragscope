"""Re-rankers put the best of the retrieved chunks first.

Create them with `embedder` plus their own settings, then call
`rerank(question, chunks, top_k) -> list[Chunk]`, best chunk first.
"""

from collections.abc import Iterable

from ragscope.types import Chunk


def best(chunks: list[Chunk], scores: Iterable[float], top_k: int) -> list[Chunk]:
    ranked = sorted(zip(scores, chunks, strict=True), key=lambda pair: pair[0], reverse=True)
    return [chunk for _, chunk in ranked[:top_k]]
