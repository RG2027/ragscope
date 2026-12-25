"""A small HTTP service to start runs and read reports.

There is no login and no database. It runs only the configs of one folder, one run at a time, and reads the
results from the files that every run writes. The list of jobs lives in memory.
"""

from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.responses import RedirectResponse
from pydantic import BaseModel
from starlette.middleware.trustedhost import TrustedHostMiddleware

import ragscope
from ragscope.config import load_config
from ragscope.diagnose import load_diagnosis
from ragscope.report import render_html, render_markdown, write_reports
from ragscope.runner import RunRecord, load_run, run
from ragscope.types import RagscopeError

LOCAL_HOSTS = ["localhost", "127.0.0.1"]
Format = Literal["html", "md"]


class ConfigInfo(BaseModel):
    file: str
    name: str | None = None
    problem: str | None = None  # why this config cannot be used


class StartRun(BaseModel):
    config: str  # a file name from GET /configs


class Job(BaseModel):
    id: str
    config: str
    status: Literal["queued", "running", "done", "failed"] = "queued"
    created_at: datetime
    run_id: str | None = None
    error: str | None = None


class RunInfo(BaseModel):
    id: str
    created_at: datetime
    config: str | None
    dataset: str
    judge: str | None
    uses_fake_models: bool
    questions: int
    failed: int
    cost_usd: float | None
    scores: dict[str, float | None]


def config_files(folder: Path) -> dict[str, Path]:
    return {p.name: p for p in sorted(folder.iterdir()) if p.suffix in {".yaml", ".yml"} and p.is_file()}


def create_app(folder: Path, allowed_hosts: list[str] = LOCAL_HOSTS) -> FastAPI:
    jobs: dict[str, Job] = {}
    # One worker: parallel runs would distort each other's latency and make it easy to spend a lot at once.
    worker = ThreadPoolExecutor(max_workers=1)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        worker.shutdown(cancel_futures=True)

    app = FastAPI(title="ragscope", version=ragscope.__version__, lifespan=lifespan)
    # Stops websites that point their own name at this machine. FastAPI itself refuses their form posts.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=allowed_hosts)

    def work(job: Job, path: Path) -> None:
        job.status = "running"
        try:
            record, saved_to = run(load_config(path))
            write_reports([record], saved_to / "report")
        except Exception as error:  # the service must survive problems in configs and pipelines
            job.error = str(error) if isinstance(error, RagscopeError) else f"{type(error).__name__}: {error}"
            job.status = "failed"
        else:
            job.run_id, job.status = record.id, "done"

    def run_files() -> dict[str, Path]:
        """Every saved run by its id. Ids from a request are only looked up here, never used as a path."""
        files = {}
        for path in config_files(folder).values():
            try:
                config = load_config(path)
            except RagscopeError:
                continue
            output = config.resolve(config.output_dir)
            for pattern in ("*/run.json", "*/*/run.json"):  # the second one finds benchmark variants
                files |= {file.parent.relative_to(output).as_posix(): file for file in output.glob(pattern)}
        return files

    def find(run_ids: list[str]) -> list[RunRecord]:
        files = run_files()
        if missing := [run_id for run_id in run_ids if run_id not in files]:
            raise HTTPException(404, f"There is no run {', '.join(missing)}")
        return [load_run(files[run_id]) for run_id in run_ids]

    def report(run_ids: list[str], format: Format) -> Response:
        records = find(run_ids)
        diagnosis = load_diagnosis(run_files()[run_ids[0]]) if len(run_ids) == 1 else None
        if format == "md":
            return Response(render_markdown(records, diagnosis), media_type="text/markdown")
        return Response(render_html(records, diagnosis), media_type="text/html")

    @app.get("/", include_in_schema=False)
    def home() -> RedirectResponse:
        return RedirectResponse("/docs")

    @app.get("/configs")
    def list_configs() -> list[ConfigInfo]:
        """The configs that can be started."""
        found = []
        for name, path in config_files(folder).items():
            try:
                found.append(ConfigInfo(file=name, name=load_config(path).name))
            except RagscopeError as error:
                found.append(ConfigInfo(file=name, problem=str(error)))
        return found

    @app.post("/runs", status_code=202)
    def start_run(request: StartRun) -> Job:
        """Start a run with the models of the config, which can cost money. Follow it with GET /jobs/{id}."""
        files = config_files(folder)
        if request.config not in files:
            raise HTTPException(404, f"There is no config {request.config}. Available: {', '.join(files)}")
        job = Job(id=uuid4().hex, config=request.config, created_at=datetime.now(UTC))
        jobs[job.id] = job
        worker.submit(work, job, files[request.config])
        return job

    @app.get("/jobs")
    def list_jobs() -> list[Job]:
        """All jobs since the service was started, newest first."""
        return list(jobs.values())[::-1]

    @app.get("/jobs/{job_id}")
    def read_job(job_id: str) -> Job:
        if job_id not in jobs:
            raise HTTPException(404, f"There is no job {job_id}")
        return jobs[job_id]

    @app.get("/runs")
    def list_runs() -> list[RunInfo]:
        """All saved runs, newest first, also those from the command line and from benchmarks."""
        records = [load_run(file) for file in run_files().values()]
        return [_info(r) for r in sorted(records, key=lambda r: r.created_at, reverse=True)]

    @app.get("/compare")
    def compare(run: Annotated[list[str], Query(min_length=1)], format: Format = "html") -> Response:
        """One report about several runs: /compare?run=<id>&run=<id>. The first one is the reference."""
        return report(run, format)

    @app.get("/runs/{run_id:path}/report")
    def read_report(run_id: str, format: Format = "html") -> Response:
        return report([run_id], format)

    @app.get("/runs/{run_id:path}")
    def read_run(run_id: str) -> RunRecord:
        """Everything about one run: answers, contexts, scores with reasons, tokens and cost."""
        return find([run_id])[0]

    return app


def _info(record: RunRecord) -> RunInfo:
    return RunInfo(
        id=record.id,
        created_at=record.created_at,
        config=record.config.get("name"),
        dataset=f"{record.dataset.name} {record.dataset.version}",
        judge=record.judge,
        uses_fake_models=record.uses_fake_models,
        questions=record.totals.questions,
        failed=record.totals.failed,
        cost_usd=record.totals.cost_usd,
        scores={name: summary.mean for name, summary in record.scores.items()},
    )
