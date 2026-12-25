import json

from ragscope.config import load_config
from ragscope.runner import run

GOLDEN = "\n".join(
    [
        '{"dataset": "demo-set", "version": "2.0.0"}',
        '{"id": "q1", "question": "Fine?", "reference": "Yes."}',
        '{"id": "q2", "question": "Crash?", "reference": "Yes."}',
        '{"id": "q3", "question": "Größe?", "reference": "Groß."}',
    ]
)
PIPELINE = """
from ragscope import RAGResult, span

def answer(question):
    if question == "Crash?":
        raise ValueError("pipeline broke")
    with span("model", kind="llm") as s:
        s.input_tokens, s.output_tokens, s.cost_usd = 10, 2, 0.25
    return RAGResult(answer=question, contexts=["c"])
"""


def make_config(tmp_path):
    (tmp_path / "golden.jsonl").write_text(GOLDEN, encoding="utf-8")
    (tmp_path / "mine.py").write_text(PIPELINE, encoding="utf-8")
    text = 'name: demo\ndataset: golden.jsonl\npipeline: {target: "mine.py:answer"}\n'
    (tmp_path / "config.yaml").write_text(text, encoding="utf-8")
    return load_config(tmp_path / "config.yaml")


def test_one_failing_question_does_not_stop_the_run(tmp_path):
    record, _ = run(make_config(tmp_path))
    assert [(i.id, i.answer, i.error) for i in record.items] == [
        ("q1", "Fine?", None),
        ("q2", None, "ValueError: pipeline broke"),
        ("q3", "Größe?", None),
    ]
    assert (record.totals.questions, record.totals.failed) == (3, 1)


def test_totals_and_dataset_are_recorded(tmp_path):
    record, _ = run(make_config(tmp_path))
    assert (record.dataset.name, record.dataset.version, record.dataset.questions) == ("demo-set", "2.0.0", 3)
    assert len(record.dataset.sha256) == 64
    assert record.items[0].input_tokens == 10
    assert (record.totals.input_tokens, record.totals.output_tokens, record.totals.cost_usd) == (20, 4, 0.5)
    assert record.totals.latency_p95_ms >= record.totals.latency_p50_ms > 0


def test_run_and_trace_are_saved_as_readable_json(tmp_path):
    record, folder = run(make_config(tmp_path))
    assert folder.parent == tmp_path / "runs"
    saved = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    assert saved["id"] == folder.name == record.id
    assert "Größe?" in (folder / "run.json").read_text(encoding="utf-8")
    traces = json.loads((folder / "trace.json").read_text(encoding="utf-8"))["traces"]
    assert [t["name"] for t in traces] == ["setup", "q1", "q2", "q3"]
    assert traces[2]["spans"][0]["error"] == "ValueError: pipeline broke"


def test_two_runs_in_the_same_second_do_not_overwrite_each_other(tmp_path):
    config = make_config(tmp_path)
    folders = {run(config)[1] for _ in range(3)}
    assert len(folders) == 3


def test_run_remembers_which_documents_it_used(tmp_path):
    assert run(make_config(tmp_path))[0].documents_sha256 is None  # only the user's pipeline knows them
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "a.md").write_text("Tea is hot.", encoding="utf-8")
    (tmp_path / "config.yaml").write_text(
        "name: demo\ndataset: golden.jsonl\nllm: {provider: fake}\nembedding: {provider: fake}\n"
        "pipeline: {documents: docs}\n",
        encoding="utf-8",
    )
    first = run(load_config(tmp_path / "config.yaml"))[0].documents_sha256
    assert first == run(load_config(tmp_path / "config.yaml"))[0].documents_sha256
    (tmp_path / "docs" / "a.md").write_text("Tea is cold.", encoding="utf-8")
    assert first != run(load_config(tmp_path / "config.yaml"))[0].documents_sha256
