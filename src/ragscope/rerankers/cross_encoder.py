"""A small model that reads the question and a chunk together. Runs on this machine, free of charge.

Needs `pip install "ragscope[local]"`. The model is downloaded on first use.
"""

from ragscope.llm import load_local
from ragscope.registry import register
from ragscope.rerankers import best
from ragscope.types import Chunk


@register("reranker", "cross_encoder")
class CrossEncoderReranker:
    def __init__(self, embedder: object, model: str = "Xenova/ms-marco-MiniLM-L-6-v2"):
        self._model = load_local("fastembed.rerank.cross_encoder", "TextCrossEncoder", model)

    def rerank(self, question: str, chunks: list[Chunk], top_k: int) -> list[Chunk]:
        if not chunks:
            return []
        return best(chunks, self._model.rerank(question, [chunk.text for chunk in chunks]), top_k)
