"""The `ragscope` command.

Exit codes: 0 success, 1 a question failed or the gate failed, 2 the command could not do its job.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated

import typer
from dotenv import find_dotenv, load_dotenv

import ragscope
from ragscope.benchmark import BenchmarkResult, run_benchmark
from ragscope.config import Config, load_config
from ragscope.gate import Baseline, check, load_baseline
from ragscope.generate import generate
from ragscope.report import write_reports
from ragscope.runner import RunRecord, latest_run, load_run, run
from ragscope.types import RagscopeError

app = typer.Typer(no_args_is_help=True, add_completion=False, pretty_exceptions_show_locals=False)

ConfigArgument = Annotated[Path, typer.Argument(help="Path to the YAML config.")]
RunOption = Annotated[
    Path | None, typer.Option("--run", help="Folder of a saved run. Default: the newest run of this config.")
]


@contextmanager
def _clear_errors() -> Iterator[None]:
    """Problems the user can fix are shown as one message, without a traceback."""
    try:
        yield
    except RagscopeError as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(2) from None


def _show_version(wanted: bool) -> None:
    if wanted:
        typer.echo(f"ragscope {ragscope.__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool, typer.Option("--version", callback=_show_version, is_eager=True, help="Show the version.")
    ] = False,
) -> None:
    """Evaluate, benchmark and trace RAG pipelines."""


@app.command("run")
def run_command(config: ConfigArgument) -> None:
    """Answer every question of the dataset, score the answers and write a report.

    Exit code: 0 done, 1 some questions or scores failed, 2 the run could not start.
    """
    load_dotenv(find_dotenv(usecwd=True))
    with _clear_errors():
        record, folder = run(load_config(config))
        write_reports([record], folder / "report")
    _print_summary(record, folder)
    if record.totals.failed or any(s.failed for s in record.scores.values()):
        raise typer.Exit(1)


@app.command("benchmark")
def benchmark_command(config: ConfigArgument) -> None:
    """Run the config and all its variants, then compare them side by side.

    Exit code: 0 done, 1 some variants, questions or scores failed, 2 the benchmark could not start.
    """
    load_dotenv(find_dotenv(usecwd=True))
    with _clear_errors():
        result = run_benchmark(load_config(config), progress=typer.echo)
    _print_benchmark(result)
    failed = any(r.totals.failed or any(s.failed for s in r.scores.values()) for r in result.runs)
    if result.errors or failed:
        raise typer.Exit(1)


@app.command("report")
def report_command(
    runs: Annotated[
        list[Path], typer.Argument(help="Folders of saved runs. The first one is the reference.")
    ],
    output: Annotated[
        Path, typer.Option("--output", "-o", help="Name of the report, without file ending.")
    ] = Path("comparison"),
) -> None:
    """Compare saved runs in one HTML and one Markdown report."""
    with _clear_errors():
        files = write_reports([load_run(path) for path in runs], output)
    for file in files:
        typer.echo(f"Saved {file}")


@app.command("generate")
def generate_command(
    config: ConfigArgument,
    force: Annotated[bool, typer.Option("--force", help="Replace the output file if it exists.")] = False,
) -> None:
    """Write test questions from your own documents. Read them before you use them.

    Exit code: 0 done, 1 fewer questions than asked for, 2 no questions were written.
    """
    load_dotenv(find_dotenv(usecwd=True))
    with _clear_errors():
        settings = load_config(config)
        result = generate(settings, force, progress=typer.echo)
    usage = result.usage
    for error in result.errors:
        typer.echo(f"Failed: {error}")
    for reason in result.rejected:
        typer.echo(f"Left out: {reason}")
    typer.echo(f"Tokens: {_known(usage.input_tokens, '{:,}')} in, {_known(usage.output_tokens, '{:,}')} out")
    typer.echo(f"Cost: {_known(usage.cost_usd, '${:.4f}')}")
    typer.echo(f"Saved {len(result.items)} of {result.wanted} questions to {result.path}")
    if settings.generate.llm.provider == "fake":
        typer.echo("Note: fake models wrote these questions. They only show the format.")
    typer.echo("Read every question, fix or delete the bad ones, then replace the version `draft`.")
    if len(result.items) < result.wanted:
        raise typer.Exit(1)


@app.command("gate")
def gate_command(config: ConfigArgument, run: RunOption = None) -> None:
    """Check a run against the thresholds and the baseline, for example in CI.

    Exit code: 0 passed, 1 failed, 2 could not be checked.
    """
    with _clear_errors():
        settings, record = _load(config, run)
        if settings.gate is None:
            raise RagscopeError(f"{config} has no `gate:` section")
        path = settings.gate.baseline
        baseline = load_baseline(settings.resolve(path)) if path else None
        findings = check(record, settings.gate, baseline)

    typer.echo(f"Gate for run {record.id}")
    for finding in findings:
        typer.echo(f"{'PASS' if finding.passed else 'FAIL'}  {finding.text}")
    problems = sum(not finding.passed for finding in findings)
    if record.uses_fake_models:
        typer.echo("Note: this run used fake models, so the result says nothing about quality.")
    if problems:
        typer.echo(f"Gate failed, problems: {problems}")
        raise typer.Exit(1)
    typer.echo("Gate passed")


@app.command("baseline")
def baseline_command(config: ConfigArgument, run: RunOption = None) -> None:
    """Save the scores of a run as the new baseline. Commit the file, so CI can use it."""
    with _clear_errors():
        settings, record = _load(config, run)
        if settings.gate is None or settings.gate.baseline is None:
            raise RagscopeError(f"{config} has no `gate.baseline`, so there is no place to save it")
        path = settings.resolve(settings.gate.baseline)
        path.write_text(Baseline.from_run(record).model_dump_json(indent=2) + "\n", encoding="utf-8")
    typer.echo(f"Saved the scores of {record.id} to {path}")


@app.command("serve")
def serve_command(
    folder: Annotated[Path, typer.Argument(help="Folder with the YAML configs that may be started.")],
    host: Annotated[str, typer.Option(help="Address to listen on.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Port to listen on.")] = 8000,
) -> None:
    """Start the HTTP service: start runs and read reports. Its pages are described at /docs."""
    load_dotenv(find_dotenv(usecwd=True))
    with _clear_errors():
        try:
            import uvicorn

            from ragscope.api import LOCAL_HOSTS, config_files, create_app
        except ImportError:
            raise RagscopeError('The service needs an extra package: pip install "ragscope[api]"') from None
        if not folder.is_dir() or not config_files(folder):
            raise RagscopeError(f"No config (.yaml or .yml) in {folder}")
    local = host in LOCAL_HOSTS
    if not local:
        typer.echo("Warning: there is no login. Everyone who can reach this address can start paid runs.")
    typer.echo(f"Open http://{host}:{port}/docs")
    uvicorn.run(create_app(folder, LOCAL_HOSTS if local else ["*"]), host=host, port=port)


def _load(config: Path, run: Path | None) -> tuple[Config, RunRecord]:
    settings = load_config(config)
    return settings, load_run(run) if run else latest_run(settings)


def _print_benchmark(result: BenchmarkResult) -> None:
    metrics = list(result.runs[0].scores) if result.runs else []
    table = [["", *metrics, "p50 ms", "cost", "judge cost"]]
    for record in result.runs:
        means = [record.scores[name].mean for name in metrics]
        judge_cost = record.scoring.cost_usd if record.scoring else None
        table.append(
            [
                record.config["name"],
                *("not scored" if mean is None else f"{mean:.3f}" for mean in means),
                f"{record.totals.latency_p50_ms:,.1f}",
                *("unknown" if c is None else f"${c:.4f}" for c in (record.totals.cost_usd, judge_cost)),
            ]
        )
    widths = [max(len(row[column]) for row in table) for column in range(len(table[0]))]
    typer.echo("")
    for name, *cells in table:
        numbers = "  ".join(cell.rjust(width) for cell, width in zip(cells, widths[1:], strict=True))
        typer.echo(f"{name:<{widths[0]}}  {numbers}")
    typer.echo("")
    for record in result.runs:
        problems = record.totals.failed + sum(s.failed for s in record.scores.values())
        if problems:
            typer.echo(f"{record.config['name']}: {problems} questions or scores failed, see its report")
    for name, error in result.errors.items():
        typer.echo(f"{name} did not run: {error}")
    for text in dict.fromkeys(record.langsmith for record in result.runs if record.langsmith):
        typer.echo(f"LangSmith: {text}")
    typer.echo(f"Saved to {result.folder}")
    if any(record.uses_fake_models for record in result.runs):
        typer.echo("Note: this benchmark used fake models. Do not use these numbers to choose a setup.")


def _known(value: float | None, text: str) -> str:
    return "unknown" if value is None else text.format(value)


def _print_summary(record: RunRecord, folder: Path) -> None:
    totals, dataset = record.totals, record.dataset
    lines = [
        ("Run", record.id),
        ("Dataset", f"{dataset.name} {dataset.version}"),
        ("Questions", f"{totals.questions - totals.failed} ok, {totals.failed} failed"),
        ("Latency", f"p50 {totals.latency_p50_ms:,.1f} ms, p95 {totals.latency_p95_ms:,.1f} ms"),
        ("Tokens", f"{_known(totals.input_tokens, '{:,}')} in, {_known(totals.output_tokens, '{:,}')} out"),
        ("Cost", _known(totals.cost_usd, "${:.4f}")),
    ]
    if record.scoring:
        lines.append(("Judge cost", _known(record.scoring.cost_usd, "${:.4f}")))
    for name, summary in record.scores.items():
        text = "not scored" if summary.mean is None else f"{summary.mean:.3f}"
        lines.append((name, f"{text}  ({summary.scored} scored, {summary.failed} failed)"))
    if record.langsmith:
        lines.append(("LangSmith", record.langsmith))
    lines += [("Saved to", folder), ("Report", folder / "report.html")]
    width = max(len(label) for label, _ in lines)
    for label, value in lines:
        typer.echo(f"{label:<{width}}  {value}")

    for item in record.items:
        if item.error:
            typer.echo(f"Failed: {item.id}: {item.error}")
        for name, score in item.scores.items():
            if score.error:
                typer.echo(f"Not scored: {item.id}, {name}: {score.error}")
    if record.uses_fake_models:
        typer.echo(
            "Note: this run used fake models. It shows that the setup works, not how good the answers are."
        )
