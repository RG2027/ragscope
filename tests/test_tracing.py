from datetime import UTC, datetime

import pytest

from ragscope.tracing import span, trace


def test_spans_are_nested_and_timed():
    with trace("question") as t:
        with span("outer"):
            with span("inner", kind="retriever"):
                pass
    root, outer, inner = t.spans
    assert (root.name, outer.name, inner.name) == ("question", "outer", "inner")
    assert root.parent_id is None
    assert outer.parent_id == root.id
    assert inner.parent_id == outer.id
    assert inner.kind == "retriever"
    assert root.latency_ms >= outer.latency_ms >= inner.latency_ms >= 0


def test_totals_add_up_model_calls():
    with trace("question") as t:
        for tokens in (10, 20):
            with span("call", kind="llm") as s:
                s.input_tokens, s.output_tokens, s.cost_usd = tokens, 1, 0.5
    assert t.totals() == {
        "latency_ms": t.spans[0].latency_ms,
        "input_tokens": 30,
        "output_tokens": 2,
        "cost_usd": 1.0,
    }


def test_one_call_with_unknown_cost_makes_the_total_unknown():
    with trace("question") as t:
        with span("paid", kind="llm") as s:
            s.input_tokens, s.output_tokens, s.cost_usd = 10, 1, 0.5
        with span("no price", kind="llm") as s:
            s.input_tokens, s.output_tokens = 10, 1
    assert t.totals()["cost_usd"] is None
    assert t.totals()["input_tokens"] == 20


def test_no_model_calls_means_unknown_not_free():
    with trace("question") as t:
        pass
    assert t.totals()["cost_usd"] is None
    assert t.totals()["input_tokens"] is None


def test_error_is_recorded_and_raised():
    with pytest.raises(ValueError, match="boom"):
        with trace("question") as t:
            with span("step"):
                raise ValueError("boom")
    assert t.spans[1].error == "ValueError: boom"
    assert t.spans[1].latency_ms is not None


def test_span_outside_a_trace_does_nothing():
    with span("alone") as s:
        s.input_tokens = 1
    with trace("later") as t:
        pass
    assert len(t.spans) == 1


def test_failed_call_keeps_its_known_cost_and_does_not_hide_the_others():
    with pytest.raises(ValueError):
        with trace("question") as t:
            with span("embed", kind="embedding") as s:
                s.input_tokens, s.output_tokens, s.cost_usd = 5, 0, 0.1
            with pytest.raises(RuntimeError):
                with span("paid but empty", kind="llm") as s:
                    s.input_tokens, s.output_tokens, s.cost_usd = 10, 0, 0.2
                    raise RuntimeError("empty answer")
            with span("refused", kind="llm"):
                raise ValueError("401")
    assert t.totals()["input_tokens"] == 15
    assert t.totals()["cost_usd"] == pytest.approx(0.3)


def test_trace_knows_when_it_started():
    before = datetime.now(UTC)
    with trace("question") as t:
        pass
    assert before <= t.started_at <= datetime.now(UTC)
