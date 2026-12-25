"""One chunk per Markdown section, starting with its headings, so a chunk explains itself."""

from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from ragscope.registry import register
from ragscope.types import Chunk, Document

LEVELS = [("#", "h1"), ("##", "h2"), ("###", "h3")]


@register("chunker", "markdown")
class MarkdownChunker:
    """Sections longer than `chunk_size` are split again. The size does not count the headings."""

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 100):
        self._sections = MarkdownHeaderTextSplitter(headers_to_split_on=LEVELS)
        self._splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    def split(self, documents: list[Document]) -> list[Chunk]:
        chunks = []
        for document in documents:
            for section in self._sections.split_text(document.text):
                heading = " > ".join(section.metadata[key] for _, key in LEVELS if key in section.metadata)
                for text in self._splitter.split_text(section.page_content):
                    chunks.append(Chunk(document.source, f"{heading}\n{text}" if heading else text))
        return chunks
