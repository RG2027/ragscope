"""The built-in RAG pipeline, and loading of the user's own."""

import importlib
import importlib.util
import re
import sys
from collections.abc import Callable
from pathlib import Path

from ragscope import registry
from ragscope.config import Config
from ragscope.llm import build_embedder, build_llm
from ragscope.tracing import span
from ragscope.types import Document, RAGResult, RagscopeError

Pipeline = Callable[[str], RAGResult]


def build_pipeline(config: Config) -> Pipeline:
    return BuiltInPipeline(config) if config.pipeline.target is None else _own_pipeline(config)


class BuiltInPipeline:
    """Chunk and index the documents once, then retrieve and answer for every question."""

    def __init__(self, config: Config):
        settings = config.pipeline
        self._prompt, self._top_k, self._candidates = settings.prompt, settings.top_k, settings.candidates
        self._llm = build_llm(config.llm)
        chunker = registry.create("chunker", settings.chunker.name, **settings.chunker.params)
        embedder = build_embedder(config.embedding)
        self._retriever = registry.create(
            "retriever", settings.retriever.name, embedder=embedder, **settings.retriever.params
        )
        self._reranker = settings.reranker and registry.create(
            "reranker", settings.reranker.name, embedder=embedder, **settings.reranker.params
        )
        with span("index"):
            self._retriever.index(chunker.split(load_documents(config.resolve(settings.documents))))

    def __call__(self, question: str) -> RAGResult:
        with span("retrieve", kind="retriever"):
            chunks = self._retriever.search(question, self._candidates if self._reranker else self._top_k)
        if self._reranker:
            with span("rerank", kind="reranker"):
                chunks = self._reranker.rerank(question, chunks, self._top_k)
        contexts = [chunk.text for chunk in chunks]
        prompt = fill_prompt(self._prompt, context="\n\n".join(contexts), question=question)
        return RAGResult(answer=self._llm.complete(prompt), contexts=contexts)


def check_plugins(config: Config) -> None:
    """Find typos in plugin names and settings without loading a model or reading a document."""
    settings = config.pipeline
    if settings.target is not None:
        return
    registry.create("chunker", settings.chunker.name, **settings.chunker.params)
    registry.find("retriever", settings.retriever.name, embedder=None, **settings.retriever.params)
    if settings.reranker:
        registry.find("reranker", settings.reranker.name, embedder=None, **settings.reranker.params)


def load_documents(folder: Path) -> list[Document]:
    files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in {".md", ".txt"} and p.is_file())
    documents = [Document(p.relative_to(folder).as_posix(), p.read_text(encoding="utf-8-sig")) for p in files]
    documents = [d for d in documents if d.text.strip()]
    if not documents:
        raise RagscopeError(f"No .md or .txt files with text in {folder}")
    return documents


def fill_prompt(template: str, **values: str) -> str:
    """Fill all placeholders in one pass, so a placeholder inside a document is not replaced."""
    return re.sub(r"\{(context|question)\}", lambda match: values[match[1]], template)


def _own_pipeline(config: Config) -> Pipeline:
    target = config.pipeline.target
    location, _, name = target.rpartition(":")
    if not location or not name.isidentifier():
        raise RagscopeError(
            f"pipeline.target must look like file.py:function or package.module:function: {target}"
        )
    function = getattr(_load_module(config, location), name, None)
    if not callable(function):
        raise RagscopeError(f"{location} has no function '{name}'")

    def pipeline(question: str) -> RAGResult:
        result = function(question)
        if not isinstance(result, RAGResult):
            raise RagscopeError(f"{target} must return a RAGResult, but returned {type(result).__name__}")
        return result

    return pipeline


def _load_module(config: Config, location: str):
    path = config.resolve(location)
    folder = str(path.parent if location.endswith(".py") else config.resolve("."))
    if folder not in sys.path:
        sys.path.insert(0, folder)  # so the user's file can import the files next to it
    if not location.endswith(".py"):
        return importlib.import_module(location)
    if not path.is_file():
        raise RagscopeError(f"Pipeline file not found: {path}")
    spec = importlib.util.spec_from_file_location(f"ragscope_target_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module
