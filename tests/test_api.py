import json
import threading
import time

import pytest
from fastapi.testclient import TestClient

from ragscope import api
from ragscope.benchmark import run_benchmark
from ragscope.config import load_config
from ragscope.diagnose import diagnose
from ragscope.runner import run

CONFIG = """
name: demo
dataset: golden.jsonl
llm: {provider: fake}
embedding: {provider: fake}
pipeline: {documents: docs}
metrics: [context_recall]
benchmark: {variants: {bm25: {pipeline: {retriever: bm25}}}}
"""


@pytest.fixture
def project(tmp_path):
    folder = tmp_path / "project"
    (folder / "docs").mkdir(parents=True)
    (folder / "docs" / "a.md").write_text("Tea is hot.", encoding="utf-8")
    (folder / "golden.jsonl").write_text(
        '{"id": "q1", "question": "Is tea hot?", "reference": "Tea is hot."}', encoding="utf-8"
    )
    (folder / "config.yaml").write_text(CONFIG, encoding="utf-8")
    return folder


@pytest.fixture
def client(project):
    with TestClient(api.create_app(project), base_url="http://localhost") as client:
        yield client


def finished(client, job):
    for _ in range(3000):  # the first run loads RAGAS, which takes some seconds
        job = client.get(f"/jobs/{job['id']}").json()
        if job["status"] in ("done", "failed"):
            return job
        time.sleep(0.01)
    raise AssertionError(f"Job did not finish: {job}")


def test_run_can_be_started_followed_and_read(client):
    response = client.post("/runs", json={"config": "config.yaml"})
    assert response.status_code == 202
    job = finished(client, response.json())
    assert (job["status"], job["config"], job["error"]) == ("done", "config.yaml", None)

    record = client.get(f"/runs/{job['run_id']}").json()
    assert record["items"][0]["scores"]["context_recall"]["value"] == 1.0
    page = client.get(f"/runs/{job['run_id']}/report")
    assert page.headers["content-type"].startswith("text/html") and "Is tea hot?" in page.text
    text = client.get(f"/runs/{job['run_id']}/report", params={"format": "md"})
    assert text.headers["content-type"].startswith("text/markdown") and text.text.startswith("# ragscope")


def test_run_that_cannot_start_is_a_failed_job_with_the_reason(client, project):
    (project / "golden.jsonl").unlink()
    job = finished(client, client.post("/runs", json={"config": "config.yaml"}).json())
    assert job["status"] == "failed" and "Dataset not found" in job["error"]
    assert job["run_id"] is None


def test_crash_in_the_users_code_is_a_failed_job(client, project):
    (project / "mine.py").write_text("raise RuntimeError('import broke')", encoding="utf-8")
    (project / "own.yaml").write_text(
        "name: own\ndataset: golden.jsonl\npipeline: {target: 'mine.py:answer'}\n", encoding="utf-8"
    )
    job = finished(client, client.post("/runs", json={"config": "own.yaml"}).json())
    assert (job["status"], job["error"]) == ("failed", "RuntimeError: import broke")


def test_only_one_run_at_a_time(client, monkeypatch):
    release, started = threading.Event(), threading.Event()

    def slow_run(config):
        started.set()
        release.wait(10)
        return run(config)

    monkeypatch.setattr(api, "run", slow_run)
    first, second = (client.post("/runs", json={"config": "config.yaml"}).json() for _ in range(2))
    assert started.wait(5)
    try:
        assert client.get(f"/jobs/{first['id']}").json()["status"] == "running"
        assert client.get(f"/jobs/{second['id']}").json()["status"] == "queued"
    finally:
        release.set()
    assert {finished(client, job)["status"] for job in (first, second)} == {"done"}
    assert len(client.get("/runs").json()) == 2


def test_configs_are_listed_with_their_problems(client, project):
    (project / "broken.yml").write_text("name: broken\n", encoding="utf-8")
    broken, good = client.get("/configs").json()
    assert (good["file"], good["name"], good["problem"]) == ("config.yaml", "demo", None)
    assert broken["file"] == "broken.yml" and "dataset" in broken["problem"]


@pytest.mark.parametrize("name", ["nope.yaml", "../secret.yaml", "docs/a.md", "golden.jsonl"])
def test_only_configs_of_the_folder_can_be_started(client, project, name):
    (project.parent / "secret.yaml").write_text(CONFIG, encoding="utf-8")
    response = client.post("/runs", json={"config": name})
    assert response.status_code == 404
    assert "config.yaml" in response.json()["detail"]


def test_saved_runs_and_benchmarks_are_listed_newest_first(client, project):
    settings = load_config(project / "config.yaml")
    single, _ = run(settings)
    benchmark = run_benchmark(settings)
    listed = client.get("/runs").json()
    assert {r["id"] for r in listed} == {single.id, *(r.id for r in benchmark.runs)}
    assert [r["created_at"] for r in listed] == sorted((r["created_at"] for r in listed), reverse=True)
    assert listed[-1]["scores"] == {"context_recall": 1.0}
    variant = benchmark.runs[1].id
    assert "/" in variant
    assert client.get(f"/runs/{variant}").json()["id"] == variant
    assert "bm25" in client.get(f"/runs/{variant}/report").text


def test_runs_can_be_compared(client, project):
    ids = [r.id for r in run_benchmark(load_config(project / "config.yaml")).runs]
    page = client.get("/compare", params={"run": ids})
    assert page.status_code == 200
    assert "Settings that differ" in page.text and "bm25" in page.text
    assert client.get("/compare").status_code == 422


@pytest.mark.parametrize("path", ["/runs/nope", "/runs/nope/report", "/jobs/nope", "/compare?run=nope"])
def test_unknown_run_or_job_is_not_found(client, path):
    assert client.get(path).status_code == 404


def test_run_files_outside_the_output_folder_cannot_be_read(client, project):
    record, folder = run(load_config(project / "config.yaml"))
    (project.parent / "run.json").write_text((folder / "run.json").read_text("utf-8"), encoding="utf-8")
    for path in ("/runs/%2e%2e%2f%2e%2e", "/runs/..%2F..%2Frun.json", "/runs/..%2F..%2F..%2Freport"):
        assert client.get(path).status_code == 404


def test_other_websites_cannot_start_a_run(client):
    """A web page may send plain text to localhost, or point its own name at this machine."""
    body = json.dumps({"config": "config.yaml"})
    assert client.post("/runs", content=body, headers={"Content-Type": "text/plain"}).status_code == 422
    assert (
        client.post("/runs", json={"config": "config.yaml"}, headers={"Host": "evil.test"}).status_code == 400
    )
    assert client.get("/runs").json() == []


def test_report_of_a_run_shows_its_saved_diagnosis(client, project):
    _, folder = run(load_config(project / "config.yaml"))
    for path in (f"/runs/{folder.name}/report", f"/compare?run={folder.name}"):
        assert "Diagnosis" not in client.get(path).text
    result = diagnose(folder, weak_below=1)
    (folder / "diagnosis.json").write_text(result.model_dump_json(), encoding="utf-8")
    for path in (f"/runs/{folder.name}/report", f"/compare?run={folder.name}"):
        assert "Diagnosis" in client.get(path).text
        assert "Diagnosis" in client.get(f"{path}{'&' if '?' in path else '?'}format=md").text
    assert "Diagnosis" not in client.get(f"/compare?run={folder.name}&run={folder.name}").text
