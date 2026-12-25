"""Evaluate, benchmark and trace RAG pipelines."""

from importlib.metadata import version

from ragscope.tracing import span
from ragscope.types import RAGResult

__version__ = version("ragscope")
__all__ = ["RAGResult", "span"]
