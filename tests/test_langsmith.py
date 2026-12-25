import gc
import json
import threading
import time
from email.parser import BytesParser
from email.policy import HTTP
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from ragscope.config import load_config
from ragscope.runner import run
from ragscope.types import RagscopeError

KEY = "langsmith-test-key"
PROJECT_ID = "11111111-1111-4111-8111-111111111111"
CONFIG = """
name: demo
dataset: golden.jsonl
llm: {llm}
embedding: {{provider: fake}}
pipeline: {{documents: docs}}
metrics: [context_recall]
judge: {{llm: {{provider: fake}}, embedding: {{provider: fake}}}}
"""


class LangSmithStub:
    """A local server that understands the multipart upload of the LangSmith client."""

    def __init__(self):
        self.status = 202
        self.upload_status = 202
        self.keys = set()
        self.runs = {}
        self.feedback = []
        self.batch_settings = {
            "use_multipart_endpoint": True,
            "size_limit": 100,
            "size_limit_bytes": 20_971_520,
            "scale_up_nthreads_limit": 16,
            "scale_up_qsize_trigger": 1000,
            "scale_down_nempty_trigger": 4,
        }
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.answer(200, {"version": "0.18.0", "batch_ingest_config": stub.batch_settings})

            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                stub.keys.add(self.headers["x-api-key"])
                if stub.status >= 300:
                    self.answer(stub.status, {"detail": f"bad key {self.headers['x-api-key']}"})
                elif self.path.startswith("/sessions"):
                    session = {"id": PROJECT_ID, "tenant_id": PROJECT_ID, "name": json.loads(body)["name"]}
                    self.answer(
                        200,
                        session | {"start_time": "2026-01-01T00:00:00+00:00", "reference_dataset_id": None},
                    )
                else:
                    if stub.upload_status < 300:
                        stub.read(self.headers["Content-Type"], body)
                    self.answer(stub.upload_status, {"detail": "not accepted"})

            def answer(self, status, content):
                payload = json.dumps(content).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def read(self, content_type, body):
        """Parts are named post.<run id>, post.<run id>.inputs, ... and feedback.<id>."""
        message = BytesParser(policy=HTTP).parsebytes(f"Content-Type: {content_type}\r\n\r\n".encode() + body)
        for part in message.iter_parts():
            kind, _, rest = part.get_param("name", header="content-disposition").partition(".")
            content = json.loads(part.get_payload(decode=True))
            if kind == "feedback":
                self.feedback.append(content)
            else:
                run_id, _, field = rest.partition(".")
                self.runs.setdefault(run_id, {}).update({field: content} if field else content)

    def named(self, name):
        return [r for r in self.runs.values() if r["name"] == name]


@pytest.fixture
def langsmith(monkeypatch):
    from langsmith import utils

    stub = LangSmithStub()
    threading.Thread(target=stub.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", KEY)
    monkeypatch.setenv("LANGSMITH_ENDPOINT", stub.url)
    # The client remembers what it read from the environment, and LangChain remembers its client.
    utils.get_env_var.cache_clear()
    monkeypatch.setattr("langsmith.run_trees._CLIENT", None)
    yield stub
    stub.server.shutdown()
    stub.server.server_close()
    utils.get_env_var.cache_clear()


def config(tmp_path, llm="{provider: fake}"):
    (tmp_path / "docs").mkdir(exist_ok=True)
    (tmp_path / "docs" / "a.md").write_text("Tea is hot.", encoding="utf-8")
    (tmp_path / "golden.jsonl").write_text(
        '{"id": "q1", "question": "Is tea hot?", "reference": "Tea is hot."}', encoding="utf-8"
    )
    (tmp_path / "config.yaml").write_text(CONFIG.format(llm=llm), encoding="utf-8")
    return load_config(tmp_path / "config.yaml")


def test_question_arrives_with_answer_latency_tokens_and_cost(tmp_path, langsmith, openai_stub):
    openai_stub.content = "Tea is hot."
    openai_stub.usage["cost"] = 0.002
    record, _ = run(config(tmp_path, f"{{provider: openai, model: m, base_url: '{openai_stub.url}'}}"))
    [question] = langsmith.named("q1")
    assert question["inputs"] == {"question": "Is tea hot?"}
    assert question["outputs"] == {"answer": "Tea is hot.", "contexts": ["Tea is hot."]}
    assert question["start_time"] < question["end_time"]
    assert question["session_name"] == "ragscope"
    assert question["extra"]["metadata"]["ragscope_run"] == record.id

    [chat] = langsmith.named("chat")
    assert (chat["run_type"], chat["parent_run_id"], chat["trace_id"]) == (
        "llm",
        question["id"],
        question["id"],
    )
    usage = chat["extra"]["metadata"]["usage_metadata"]
    assert (usage["input_tokens"], usage["output_tokens"], usage["total_tokens"]) == (100, 20, 120)
    assert usage["total_cost"] == pytest.approx(0.002)
    assert chat["extra"]["metadata"]["ls_model_name"] == "m"
    assert langsmith.keys == {KEY}


def test_langchain_does_not_send_the_same_call_a_second_time(tmp_path, langsmith, openai_stub):
    """LangChain traces its calls on its own as soon as LANGSMITH_TRACING is true."""
    from langchain_core.tracers.langchain import wait_for_all_tracers

    run(config(tmp_path, f"{{provider: openai, model: m, base_url: '{openai_stub.url}'}}"))
    wait_for_all_tracers()  # LangChain uploads in the background
    assert len(openai_stub.requests) == 1
    assert [r["name"] for r in langsmith.runs.values() if "openai" in r["name"].lower()] == []


def test_scores_arrive_as_feedback_with_their_reason(tmp_path, langsmith):
    record, _ = run(config(tmp_path))
    [feedback] = langsmith.feedback
    score = record.items[0].scores["context_recall"]
    assert (feedback["key"], feedback["score"]) == ("context_recall", score.value)
    assert feedback["comment"] == score.reason
    assert feedback["run_id"] == langsmith.named("q1")[0]["id"]
    assert feedback["session_id"] == PROJECT_ID


def test_every_local_span_is_sent_and_the_result_is_reported(tmp_path, langsmith):
    record, folder = run(config(tmp_path))
    traces = json.loads((folder / "trace.json").read_text(encoding="utf-8"))["traces"]
    assert len(langsmith.runs) == sum(len(t["spans"]) for t in traces)
    assert record.langsmith == "3 traces sent to project ragscope"
    assert json.loads((folder / "run.json").read_text(encoding="utf-8"))["langsmith"] == record.langsmith


def test_project_name_comes_from_the_environment(tmp_path, langsmith, monkeypatch):
    monkeypatch.setenv("LANGSMITH_PROJECT", "my-project")
    run(config(tmp_path))
    assert {r["session_name"] for r in langsmith.runs.values()} == {"my-project"}


def test_content_can_be_hidden_while_the_numbers_are_still_sent(tmp_path, langsmith, monkeypatch):
    monkeypatch.setenv("LANGSMITH_HIDE_INPUTS", "true")
    monkeypatch.setenv("LANGSMITH_HIDE_OUTPUTS", "true")
    run(config(tmp_path))
    [question] = langsmith.named("q1")
    assert not question.get("inputs") and not question.get("outputs")
    assert langsmith.named("chat")[0]["extra"]["metadata"]["usage_metadata"]["input_tokens"] > 0


def test_nothing_is_sent_unless_tracing_is_turned_on(tmp_path, langsmith, monkeypatch):
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    record, folder = run(config(tmp_path))
    assert (langsmith.runs, langsmith.keys, record.langsmith) == ({}, set(), None)
    assert (folder / "trace.json").is_file()


def test_failed_upload_does_not_lose_the_run_or_leak_the_key(tmp_path, langsmith):
    langsmith.status = 401
    record, folder = run(config(tmp_path))
    assert record.langsmith.startswith("upload failed: ")
    assert record.scores["context_recall"].mean == 1.0
    assert KEY not in (folder / "run.json").read_text(encoding="utf-8")


def test_upload_that_is_refused_halfway_is_reported(tmp_path, langsmith):
    langsmith.upload_status = 422
    record, _ = run(config(tmp_path))
    assert record.langsmith.startswith("upload failed: ") and "422" in record.langsmith


def open_sessions():
    from requests import Session

    gc.collect()
    return [o for o in gc.get_objects() if type(o) is Session]


@pytest.mark.parametrize("status", [202, 401])
def test_connections_do_not_pile_up(tmp_path, langsmith, status):
    """The HTTP service runs for days. A client that is not closed keeps its connections until the end."""
    langsmith.status = status
    before = open_sessions()
    run(config(tmp_path))
    deadline = time.monotonic() + 5
    while len(open_sessions()) > len(before) and time.monotonic() < deadline:
        time.sleep(0.05)  # the background thread of the client needs a moment to stop
    assert len(open_sessions()) == len(before)


def test_server_that_never_confirms_does_not_block_the_run(tmp_path, langsmith, monkeypatch):
    """With incomplete settings the background thread of the client dies, and it would wait forever."""
    monkeypatch.setattr("ragscope.langsmith.UPLOAD_SECONDS", 0.3)
    monkeypatch.setattr("threading.excepthook", lambda args: None)
    del langsmith.batch_settings["size_limit"]
    record, _ = run(config(tmp_path))
    assert "did not confirm" in record.langsmith


def test_missing_key_is_reported_before_any_model_call(tmp_path, langsmith, openai_stub, monkeypatch):
    monkeypatch.delenv("LANGSMITH_API_KEY")
    with pytest.raises(RagscopeError, match="LANGSMITH_API_KEY"):
        run(config(tmp_path, f"{{provider: openai, model: m, base_url: '{openai_stub.url}'}}"))
    assert openai_stub.requests == []
