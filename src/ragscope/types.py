"""Types shared by every part of ragscope."""

from dataclasses import dataclass

from pydantic import BaseModel


class RagscopeError(Exception):
    """A problem the user can fix. The CLI prints the message without a traceback."""


def install_hint(extra: str) -> str:
    """How to add an optional extra. Not `pip install ragscope`: on PyPI that name is another project."""
    return f'`pip install -e ".[{extra}]"` in the folder of the ragscope repository'


class RAGResult(BaseModel):
    """What a RAG pipeline returns for one question."""

    answer: str
    contexts: list[str]


@dataclass(frozen=True)
class Document:
    source: str
    text: str


@dataclass(frozen=True)
class Chunk:
    source: str
    text: str
