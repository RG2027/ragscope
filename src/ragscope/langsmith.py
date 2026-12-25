"""Copy finished runs to LangSmith. Off unless LANGSMITH_TRACING=true.

The local files are the original and are written first, so a failed upload loses nothing.
"""

import os
from datetime import timedelta
from time import monotonic
from typing import TYPE_CHECKING, Any

from ragscope.tracing import Span, Trace
from ragscope.types import RagscopeError

if TYPE_CHECKING:
    from langsmith import RunTree

    from ragscope.runner import RunRecord

DEFAULT_PROJECT = "ragscope"
UPLOAD_SECONDS = 60
RUN_TYPES = {"llm", "embedding", "retriever"}  # LangSmith shows everything else as a chain


def enabled() -> bool:
    return os.environ.get("LANGSMITH_TRACING", "").strip().lower() == "true"


def check_settings() -> None:
    """Called before the first model call, so a missing key costs nothing."""
    if enabled() and not os.environ.get("LANGSMITH_API_KEY"):
        raise RagscopeError(
            "LANGSMITH_TRACING is true, but LANGSMITH_API_KEY is not set. Put it in .env, see .env.example"
        )


def export(record: "RunRecord", traces: list[Trace], scoring: list[Trace]) -> str:
    """Send all traces and scores. `traces` is the setup and then one trace per question.

    Returns one line about the result. A failed upload is not an error of the run.
    """
    key = os.environ["LANGSMITH_API_KEY"]
    project = os.environ.get("LANGSMITH_PROJECT") or DEFAULT_PROJECT
    try:
        _send(record, traces, scoring, project, key)
    except Exception as error:
        return f"upload failed: {str(error).replace(key, '***')[:300]}"
    return f"{len(traces) + len(scoring)} traces sent to project {project}"


def _send(record: "RunRecord", traces: list[Trace], scoring: list[Trace], project: str, key: str) -> None:
    from langsmith import Client

    errors: list[Exception] = []
    client = Client(os.environ.get("LANGSMITH_ENDPOINT"), api_key=key, tracing_error_callback=errors.append)
    metadata = {
        "ragscope_run": record.id,
        "config": record.config.get("name"),
        "dataset": f"{record.dataset.name} {record.dataset.version}",
        "fake_models": record.uses_fake_models,
    }
    common = {"client": client, "project_name": project, "extra": {"metadata": metadata}}
    try:
        # Creating the project first gives its id, which LangSmith needs to connect a score to a trace.
        project_id = client.create_project(project, upsert=True).id

        for current in (traces[0], *scoring):
            _tree(current, common).post(exclude_child_runs=False)
        for item, current in zip(record.items, traces[1:], strict=True):
            outputs = None if item.error else {"answer": item.answer, "contexts": item.contexts}
            root = _tree(current, common, inputs={"question": item.question}, outputs=outputs)
            root.post(exclude_child_runs=False)
            for name, score in item.scores.items():
                if score.value is not None:
                    client.create_feedback(
                        run_id=root.id,
                        trace_id=root.id,
                        session_id=project_id,
                        start_time=root.start_time,
                        key=name,
                        score=score.value,
                        comment=score.reason,
                    )

        started = monotonic()
        client.flush(timeout=UPLOAD_SECONDS)
        if errors:
            raise errors[0]
        if monotonic() - started >= UPLOAD_SECONDS:
            raise RagscopeError(f"LangSmith did not confirm the upload within {UPLOAD_SECONDS} seconds")
    finally:
        client.close(timeout=0)  # otherwise its connections stay open until the program ends


def _tree(current: Trace, common: dict[str, Any], **content: Any) -> "RunTree":
    """Rebuild one local trace as a LangSmith run with its child runs."""
    from langsmith import RunTree

    runs: dict[int, RunTree] = {}
    for span in current.spans:  # a parent always comes before its children
        start = current.started_at + timedelta(milliseconds=span.start_ms)
        fields = {
            "name": span.name,
            "run_type": span.kind if span.kind in RUN_TYPES else "chain",
            "start_time": start,
            "end_time": start + timedelta(milliseconds=span.latency_ms or 0),
            "error": span.error,
        }
        if span.parent_id is None:
            runs[span.id] = RunTree(**fields, **{"inputs": {}} | content, **common)
        else:
            runs[span.id] = runs[span.parent_id].create_child(**fields)
        _add_usage(runs[span.id], span)
    return runs[current.spans[0].id]


def _add_usage(run: "RunTree", span: Span) -> None:
    if span.model is None:
        return
    run.add_metadata({"ls_model_name": span.model})
    if span.input_tokens is None or span.output_tokens is None:
        return
    usage = {
        "input_tokens": span.input_tokens,
        "output_tokens": span.output_tokens,
        "total_tokens": span.input_tokens + span.output_tokens,
    }
    if span.cost_usd is not None:
        usage["total_cost"] = span.cost_usd
    run.set(usage_metadata=usage)
