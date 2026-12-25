"""Cut every N characters, even inside a word. The simplest baseline to compare other chunkers with."""

from ragscope.registry import register
from ragscope.types import Chunk, Document


@register("chunker", "fixed")
class FixedChunker:
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        if not 0 <= chunk_overlap < chunk_size:
            raise ValueError("chunk_overlap must be 0 or more, and smaller than chunk_size")
        self._size, self._step = chunk_size, chunk_size - chunk_overlap

    def split(self, documents: list[Document]) -> list[Chunk]:
        chunks = []
        for document in documents:
            # Stops early enough that the last chunk is not just the overlap of the one before.
            for start in range(0, max(len(document.text) - self._size + self._step, 1), self._step):
                text = document.text[start : start + self._size]
                if text.strip():
                    chunks.append(Chunk(document.source, text))
        return chunks
