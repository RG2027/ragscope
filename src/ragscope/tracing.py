"""Local tracing: nested spans with latency, tokens and cost.

`span()` works anywhere, also in user code. Without an active trace it records nothing.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from itertools import count
from time import perf_counter

from pydantic import BaseModel, Field, PrivateAttr

from ragscope.types import Chunk

MODEL_CALLS = {"llm", "embedding"}


class Span(BaseModel):
    id: int
    parent_id: int | None
    name: str
    kind: str = "chain"
    start_ms: float = 0
    latency_ms: float | None = None
    model: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None
    error: str | None = None
    found: list[Chunk] | None = None  # of a search, best first; `ragscope diagnose` reads the ranks


class Trace(BaseModel):
    name: str
    started_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    spans: list[Span] = []
    _started: float = PrivateAttr(default_factory=perf_counter)
    _ids: count = PrivateAttr(default_factory=count)  # safe when calls run in parallel

    def totals(self) -> dict[str, float | int | None]:
        return {"latency_ms": self.spans[0].latency_ms, **model_usage(self.spans)}


def model_usage(spans: list[Span]) -> dict[str, float | int | None]:
    """Add up tokens and cost of all model calls.

    A total is None when there are no calls or one of them is unknown, because unknown must not look free.
    A failed call counts only if its usage is known: most providers do not charge for a refused call.
    """
    calls = [s for s in spans if s.kind in MODEL_CALLS]
    totals = {}
    for field in ("input_tokens", "output_tokens", "cost_usd"):
        values = [getattr(s, field) for s in calls if s.error is None or getattr(s, field) is not None]
        totals[field] = None if not values or None in values else sum(values)
    return totals


_active: ContextVar[tuple[Trace, int | None] | None] = ContextVar("ragscope_trace", default=None)


@contextmanager
def trace(name: str) -> Iterator[Trace]:
    current = Trace(name=name)
    token = _active.set((current, None))
    try:
        with span(name):
            yield current
    finally:
        _active.reset(token)


@contextmanager
def span(name: str, kind: str = "chain") -> Iterator[Span]:
    active = _active.get()
    if active is None:
        yield Span(id=0, parent_id=None, name=name, kind=kind)
        return

    current, parent_id = active
    started = perf_counter()
    new = Span(
        id=next(current._ids),
        parent_id=parent_id,
        name=name,
        kind=kind,
        start_ms=round((started - current._started) * 1000, 3),
    )
    current.spans.append(new)
    token = _active.set((current, new.id))
    try:
        yield new
    except Exception as error:
        new.error = f"{type(error).__name__}: {error}"
        raise
    finally:
        new.latency_ms = round((perf_counter() - started) * 1000, 3)
        _active.reset(token)
