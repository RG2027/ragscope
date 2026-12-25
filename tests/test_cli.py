import json
import shutil
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from ragscope.cli import app
from ragscope.dataset import load_dataset

QUICKSTART = Path(__file__).parents[1] / "examples" / "quickstart"


def invoke(*args):
    return CliRunner().invoke(app, [str(a) for a in args])


@pytest.fixture
def quickstart(tmp_path):
    return shutil.copytree(QUICKSTART, tmp_path / "quickstart", ignore=shutil.ignore_patterns("runs"))


def test_quickstart_runs_offline(quickstart):
    result = invoke("run", quickstart / "config.yaml")
    assert result.exit_code == 0, result.output
    assert "12 ok, 0 failed" in result.output
    assert "fake models" in result.output
    [run_file] = quickstart.glob("runs/*/run.json")
    saved = json.loads(run_file.read_text(encoding="utf-8"))
    assert saved["uses_fake_models"] is True
    assert all(len(item["contexts"]) == 4 for item in saved["items"])


def test_custom_pipeline_example_runs_and_does_not_claim_a_cost(quickstart):
    result = invoke("run", quickstart / "custom_pipeline.yaml")
    assert result.exit_code == 0, result.output
    assert "unknown" in result.output
    assert "fake models" not in result.output


def test_failed_questions_give_exit_code_1(quickstart):
    (quickstart / "pipeline.py").write_text("def answer(q): raise ValueError('broken')", encoding="utf-8")
    result = invoke("run", quickstart / "custom_pipeline.yaml")
    assert result.exit_code == 1
    assert "0 ok, 12 failed" in result.output
    assert "ValueError: broken" in result.output


def test_config_problem_gives_exit_code_2_without_a_traceback(tmp_path):
    result = invoke("run", tmp_path / "nope.yaml")
    assert result.exit_code == 2
    assert "not found" in result.output
    assert "Traceback" not in result.output


def test_key_is_read_from_the_env_file_in_the_working_folder(quickstart, openai_stub, monkeypatch, tmp_path):
    monkeypatch.delenv("OPENAI_API_KEY")
    (tmp_path / ".env").write_text("OPENAI_API_KEY=from-env-file\n", encoding="utf-8")
    config = quickstart / "config.yaml"
    text = config.read_text(encoding="utf-8")
    text = text.replace(
        "llm:\n  provider: fake", f"llm: {{provider: openai, model: m, base_url: '{openai_stub.url}'}}"
    )
    text += "\njudge: {llm: {provider: fake}, embedding: {provider: fake}}\n"
    config.write_text(text, encoding="utf-8")
    assert invoke("run", config).exit_code == 0
    assert openai_stub.requests[0]["auth"] == "Bearer from-env-file"
    assert "from-env-file" not in next(quickstart.glob("runs/*/run.json")).read_text(encoding="utf-8")


def test_version():
    assert "0.1.0" in invoke("--version").output


def test_golden_sources_exist():
    for item in load_dataset(QUICKSTART / "golden.jsonl").items:
        assert item.sources, item.id
        for source in item.sources:
            assert (QUICKSTART / "docs" / source).is_file(), f"{item.id}: {source}"


def edit_config(folder, old, new):
    path = folder / "config.yaml"
    text = path.read_text(encoding="utf-8")
    assert old in text
    path.write_text(text.replace(old, new), encoding="utf-8")


def test_run_prints_scores_and_writes_both_reports(quickstart):
    result = invoke("run", quickstart / "config.yaml")
    assert "faithfulness" in result.output
    [folder] = quickstart.glob("runs/*")
    assert {p.name for p in folder.iterdir()} == {"run.json", "trace.json", "report.md", "report.html"}


def test_quickstart_passes_its_own_gate(quickstart):
    assert invoke("run", quickstart / "config.yaml").exit_code == 0
    result = invoke("gate", quickstart / "config.yaml")
    assert result.exit_code == 0, result.output
    assert "Gate passed" in result.output


def test_gate_fails_after_a_change_that_makes_retrieval_worse(quickstart):
    edit_config(quickstart, "top_k: 4", "top_k: 1")
    edit_config(quickstart, "chunk_size: 500, chunk_overlap: 50", "chunk_size: 60, chunk_overlap: 0")
    assert invoke("run", quickstart / "config.yaml").exit_code == 0
    result = invoke("gate", quickstart / "config.yaml")
    assert result.exit_code == 1, result.output
    assert "context_recall" in result.output and "Gate failed" in result.output


def test_new_baseline_makes_the_gate_pass_again(quickstart):
    edit_config(quickstart, "top_k: 4", "top_k: 1")
    edit_config(quickstart, "chunk_size: 500, chunk_overlap: 50", "chunk_size: 60, chunk_overlap: 0")
    text = (quickstart / "config.yaml").read_text(encoding="utf-8")
    (quickstart / "config.yaml").write_text(
        text.partition("  thresholds:")[0] + "  baseline: baseline.json\n", encoding="utf-8"
    )
    invoke("run", quickstart / "config.yaml")
    assert invoke("gate", quickstart / "config.yaml").exit_code == 1
    assert invoke("baseline", quickstart / "config.yaml").exit_code == 0
    assert invoke("gate", quickstart / "config.yaml").exit_code == 0


def test_gate_does_not_judge_a_changed_config_by_an_old_run(quickstart):
    invoke("run", quickstart / "config.yaml")
    edit_config(quickstart, "top_k: 4", "top_k: 3")
    result = invoke("gate", quickstart / "config.yaml")
    assert result.exit_code == 2
    assert "ragscope run" in result.output


def test_gate_uses_the_newest_run_of_this_config(quickstart):
    invoke("run", quickstart / "config.yaml")
    invoke("run", quickstart / "custom_pipeline.yaml")
    assert "-quickstart" in invoke("gate", quickstart / "config.yaml").output


@pytest.mark.parametrize("command", ["gate", "baseline"])
def test_gate_and_baseline_without_a_run_give_exit_code_2(quickstart, command):
    result = invoke(command, quickstart / "config.yaml")
    assert result.exit_code == 2
    assert "ragscope run" in result.output


def test_missing_baseline_file_is_not_a_pass(quickstart):
    (quickstart / "baseline.json").unlink()
    invoke("run", quickstart / "config.yaml")
    result = invoke("gate", quickstart / "config.yaml")
    assert result.exit_code == 2
    assert "ragscope baseline" in result.output


def test_run_with_failures_cannot_become_the_baseline(quickstart):
    text = (quickstart / "config.yaml").read_text(encoding="utf-8")
    head, tail = text.split("pipeline:\n", 1)
    models = "llm:\n  provider: fake\nembedding:\n  provider: fake\n"
    config = (
        head.replace(models, "")
        + "pipeline: {target: 'pipeline.py:answer'}\n"
        + tail[tail.index("metrics:") : tail.index("\n# Used by `ragscope generate`")]
    )
    config += "\njudge: {llm: {provider: fake}, embedding: {provider: fake}}\n"
    (quickstart / "config.yaml").write_text(config, encoding="utf-8")
    (quickstart / "pipeline.py").write_text("def answer(q): raise ValueError('broken')", encoding="utf-8")
    assert invoke("run", quickstart / "config.yaml").exit_code == 1
    before = (quickstart / "baseline.json").read_bytes()
    assert invoke("baseline", quickstart / "config.yaml").exit_code == 2
    assert (quickstart / "baseline.json").read_bytes() == before


def test_report_compares_two_runs(quickstart, tmp_path):
    invoke("run", quickstart / "config.yaml")
    edit_config(quickstart, "name: quickstart", "name: other")
    invoke("run", quickstart / "config.yaml")
    result = invoke("report", *sorted(quickstart.glob("runs/*")), "--output", tmp_path / "out" / "compare")
    assert result.exit_code == 0, result.output
    html = (tmp_path / "out" / "compare.html").read_text(encoding="utf-8")
    markdown = (tmp_path / "out" / "compare.md").read_text(encoding="utf-8")
    assert all("quickstart" in text and "other" in text for text in (html, markdown))


def test_report_of_a_missing_run_gives_exit_code_2(tmp_path):
    assert invoke("report", tmp_path).exit_code == 2


def test_benchmark_example_prints_a_table_with_every_variant(quickstart):
    result = invoke("benchmark", quickstart / "benchmark.yaml")
    assert result.exit_code == 0, result.output
    for variant in ("base", "small-chunks", "markdown-chunks", "bm25", "hybrid", "reranked"):
        assert variant in result.output
    assert "fake models" in result.output
    assert len(list(quickstart.glob("runs/*/comparison.html"))) == 1


def test_benchmark_with_a_broken_variant_gives_exit_code_1(quickstart):
    path = quickstart / "benchmark.yaml"
    text = path.read_text(encoding="utf-8").partition("  variants:")[0]
    path.write_text(text + "  variants:\n    paid: {llm: {provider: openai, model: x}}\n", encoding="utf-8")
    result = invoke("benchmark", path)
    assert result.exit_code == 1
    assert "paid" in result.output and "OPENAI_API_KEY" in result.output


def test_benchmark_without_variants_gives_exit_code_2(quickstart):
    assert invoke("benchmark", quickstart / "config.yaml").exit_code == 2


def test_generate_writes_questions_and_asks_for_a_review(quickstart):
    result = invoke("generate", quickstart / "config.yaml")
    assert result.exit_code == 0, result.output
    assert "Read every question" in result.output
    assert "fake models" in result.output
    assert len(load_dataset(quickstart / "runs" / "synthetic.jsonl").items) == 10
    again = invoke("generate", quickstart / "config.yaml")
    assert again.exit_code == 2 and "--force" in again.output
    assert invoke("generate", quickstart / "config.yaml", "--force").exit_code == 0


def test_generate_with_too_few_questions_gives_exit_code_1(quickstart, openai_stub):
    (quickstart / "tea").mkdir()
    (quickstart / "tea" / "tea.md").write_text("Tea is hot.", encoding="utf-8")
    path = quickstart / "config.yaml"
    text = path.read_text(encoding="utf-8").partition("\ngenerate:")[0]
    text += "\ngenerate:\n  documents: tea\n  questions: 2\n"
    text += f"  llm: {{provider: openai, model: m, base_url: '{openai_stub.url}'}}\n"
    path.write_text(text, encoding="utf-8")
    good = {"question": "Is tea hot?", "reference": "Yes.", "quote": "Tea is hot."}
    invented = {"question": "Is tea blue?", "reference": "Yes.", "quote": "Tea is blue."}
    openai_stub.content = json.dumps({"questions": [good, invented]})
    result = invoke("generate", path)
    assert result.exit_code == 1, result.output
    assert "1 of 2" in result.output and "Is tea blue?" in result.output


def test_other_generate_settings_do_not_make_a_run_outdated(quickstart):
    path = quickstart / "config.yaml"
    assert invoke("run", path).exit_code == 0
    text = path.read_text(encoding="utf-8")
    assert "questions: 10" in text
    path.write_text(text.replace("questions: 10", "questions: 3"), encoding="utf-8")
    assert invoke("gate", path).exit_code == 0


@pytest.fixture
def served(monkeypatch):
    import uvicorn

    calls = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **settings: calls.append({"app": app, **settings}))
    return calls


def status_from_another_address(call):
    from fastapi.testclient import TestClient

    return TestClient(call["app"], base_url="http://192.168.0.5").get("/configs").status_code


def test_serve_listens_only_on_this_computer_by_default(quickstart, served):
    result = invoke("serve", quickstart)
    assert result.exit_code == 0, result.output
    assert (served[0]["host"], served[0]["port"]) == ("127.0.0.1", 8000)
    assert "no login" not in result.output
    assert status_from_another_address(served[0]) == 400


def test_serve_warns_when_others_can_reach_it(quickstart, served):
    result = invoke("serve", quickstart, "--host", "0.0.0.0", "--port", "9000")
    assert (served[0]["host"], served[0]["port"]) == ("0.0.0.0", 9000)
    assert "no login" in result.output
    assert status_from_another_address(served[0]) == 200


def test_serve_explains_problems(tmp_path, served, monkeypatch):
    empty = invoke("serve", tmp_path)
    assert empty.exit_code == 2 and "No config" in empty.output
    monkeypatch.setitem(sys.modules, "fastapi", None)
    monkeypatch.delitem(sys.modules, "ragscope.api", raising=False)
    missing = invoke("serve", tmp_path)
    assert missing.exit_code == 2 and 'pip install -e ".[api]"' in missing.output
    assert served == []


def test_result_of_the_langsmith_upload_is_shown(quickstart, monkeypatch):
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "test-key")
    monkeypatch.setattr("ragscope.langsmith.export", lambda *args: "upload failed: no network")
    result = invoke("run", quickstart / "config.yaml")
    assert result.exit_code == 0
    assert "upload failed: no network" in result.output
