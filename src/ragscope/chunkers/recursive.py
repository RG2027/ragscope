"""Split at paragraphs first, then lines, then words, until every chunk fits."""

from langchain_text_splitters import RecursiveCharacterTextSplitter

from ragscope.registry import register
from ragscope.types import Chunk, Document


@register("chunker", "recursive")
class RecursiveChunker:
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        self._splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    def split(self, documents: list[Document]) -> list[Chunk]:
        return [Chunk(d.source, text) for d in documents for text in self._splitter.split_text(d.text)]
