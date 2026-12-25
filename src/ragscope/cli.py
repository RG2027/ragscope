"""The `ragscope` command.

Exit codes: 0 success, 1 a question failed or the gate failed, 2 the command could not do its job.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated

import typer
import yaml
from dotenv import find_dotenv, load_dotenv

import ragscope
from ragscope.benchmark import BenchmarkResult, run_benchmark
from ragscope.config import Config, load_config
from ragscope.diagnose import TITLES, WEAK_BELOW, DiagnosisResult, Trial, diagnose, load_diagnosis
from ragscope.gate import Baseline, check, load_baseline
from ragscope.generate import generate
from ragscope.prove import MAX_COST, MAX_VARIANTS, Plan, PlannedRun, make_plan, prove
from ragscope.report import trial_lines, write_reports
from ragscope.runner import RunRecord, latest_run, load_run, run
from ragscope.suggest import suggest, variants
from ragscope.types import RagscopeError, install_hint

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
        diagnosis = load_diagnosis(runs[0]) if len(runs) == 1 else None
        files = write_reports([load_run(path) for path in runs], output, diagnosis)
    for file in files:
        typer.echo(f"Saved {file}")


@app.command("diagnose")
def diagnose_command(
    run: Annotated[Path, typer.Argument(help="Folder of a saved run.")],
    config: Annotated[
        Path | None, typer.Option(help="Config of the run, if the run was moved to another place.")
    ] = None,
    weak_below: Annotated[
        float, typer.Option(min=0, max=1, help="A question is weak when one of its scores is lower.")
    ] = WEAK_BELOW,
    check: Annotated[
        bool, typer.Option(help="Repeat the search with every change that can be checked for free.")
    ] = True,
    try_changes: Annotated[
        bool,
        typer.Option("--try", help="Run the suggestions and compare. Shows the cost and asks first."),
    ] = False,
    max_cost: Annotated[
        float, typer.Option(min=0, help="With --try: do not start a run that would go over this many USD.")
    ] = MAX_COST,
    max_variants: Annotated[
        int, typer.Option(min=1, help="With --try: how many suggestions to run.")
    ] = MAX_VARIANTS,
    yes: Annotated[bool, typer.Option("--yes", help="With --try: start without a question.")] = False,
) -> None:
    """Say why the weak questions of a run are weak, and what to try.

    This is free and calls no paid model. Only --try does, after it has shown the cost and got a yes.

    Exit code: 0 done, 1 some runs of --try failed or were not started, 2 the run could not be diagnosed.
    """
    with _clear_errors():
        result = diagnose(run, config, weak_below)
        result.groups = suggest(result, check, progress=typer.echo)
        folder = run if run.is_dir() else run.parent
        if earlier := load_diagnosis(folder):
            result.trial = earlier.trial  # its runs can have cost money, so it must not get lost
        _save_diagnosis(result, folder)
        changes = _save_variants(result, folder / "suggestions.yaml")
    _print_diagnosis(result)
    _print_suggestions(result)
    typer.echo(f"Saved {folder / 'diagnosis.json'}")
    typer.echo(f"Saved {folder / 'report.html'}, now with a section about the diagnosis")
    if result.trial:
        typer.echo(f"The result of the last --try ({result.trial.runs}) is still in this file")
    if changes:
        typer.echo(f"Saved {changes}")
    if try_changes:
        _try(result, folder, max_cost, max_variants, yes)
    elif changes:
        typer.echo("To test these changes, add --try. It shows the cost and asks before it starts.")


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
            raise RagscopeError(f"The service needs an extra package. Run {install_hint('api')}") from None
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


def _print_diagnosis(result: DiagnosisResult) -> None:
    typer.echo(f"Run {result.run_id}")
    for note in result.notes:
        typer.echo(f"Note: {note}")
    if not result.weak:
        typer.echo(
            f"No weak questions: no score of the {result.questions} questions is below {result.weak_below}"
        )
        return
    verb = "is" if len(result.weak) == 1 else "are"
    typer.echo(
        f"{len(result.weak)} of {result.questions} questions {verb} weak: a score below {result.weak_below}, "
        "or no answer\n"
    )
    for cause, count in result.causes.items():
        typer.echo(f"{count:>4}  {TITLES[cause]}")
    for found in result.weak:
        typer.echo(f"\n{found.id}  {found.question}")
        sure = "sure" if found.certain else "likely"
        lines = [("Cause", TITLES[found.cause] + ("" if found.cause == "unclear" else f" ({sure})"))]
        lines.append(("Why", found.reason))
        for text, source, state in found.needed_text():
            lines.append(("Fact", f"{f'{source}: ' if source else ''}{' '.join(text.split())} [{state}]"))
        for name, score in found.scores.items():
            lines.append(("Score", f"{name} {score.value:.2f}: {' '.join(score.reasons[0].split())}"))
        for label, text in lines:
            typer.echo(f"  {label:<6} {text}")
    typer.echo("")


def _try(result: DiagnosisResult, folder: Path, max_cost: float, max_variants: int, yes: bool) -> None:
    load_dotenv(find_dotenv(usecwd=True))
    with _clear_errors():
        plan = make_plan(result, max_cost, max_variants)
        _print_plan(plan)
        if not plan.runs:
            return
        if yes and plan.cost_usd is None:
            raise RagscopeError("--yes is not enough, because the cost is unknown. Start without it")
        if not yes and not _confirm(f"Start these runs, {_about(plan.cost_usd)}?"):
            typer.echo("Nothing was started.")
            return
        result.trial = prove(result, plan, progress=typer.echo)
        _save_diagnosis(result, folder)
    _print_trial(result.trial)
    if result.trial.errors or result.trial.not_run:
        raise typer.Exit(1)


def _confirm(question: str) -> bool:
    try:
        return typer.confirm(question)
    except typer.Abort:  # there is nobody to answer, for example in CI
        typer.echo("")
        return False


def _print_plan(plan: Plan) -> None:
    typer.echo("\nPlan for --try" if plan.runs else "\nThere is nothing to try.")
    if plan.runs and plan.base_again:
        typer.echo(f"  The saved run cannot be the reference, because {plan.base_again}. It runs again.")
    elif plan.runs:
        typer.echo("  The saved run is the reference, so it is not run again.")
    for number, planned in enumerate(plan.runs, start=1):
        typer.echo(f"  {number}. {planned.name}: {planned.change}")
        typer.echo(f"     {_work([planned])}, {_about(planned.cost_usd)}")
    for reason in dict.fromkeys(plan.left_out.values()):
        names = [name for name, other in plan.left_out.items() if other == reason]
        typer.echo(f"  Not tried, because {reason}: {', '.join(names)}")
    if not plan.runs:
        return
    for note in plan.notes:
        typer.echo(f"  Note: {note}")
    runs = "1 run" if len(plan.runs) == 1 else f"{len(plan.runs)} runs"
    typer.echo(f"  Together: {runs}, {_work(plan.runs)}, {_about(plan.cost_usd)}")
    if plan.cost_usd is None:
        typer.echo("  The saved run does not know its cost, so the cost limit may not work.")
        typer.echo("  To change that, set `price` for the models in the config.")
    elif plan.cost_usd:
        typer.echo(f"  Cost limit: ${plan.max_cost:.2f}, checked before every run")


def _work(runs: list[PlannedRun]) -> str:
    answers, calls = sum(run.answers for run in runs), sum(run.judge_calls for run in runs)
    return f"{answers:,} answers, up to {calls:,} judge calls"


def _about(cost: float | None) -> str:
    return "cost unknown" if cost is None else f"about ${cost:.2f}" if cost else "free"


def _print_trial(trial: Trial) -> None:
    typer.echo(f"\nResult, compared with {trial.base}: {trial.base_weak} of {trial.questions} questions weak")
    for variant in trial.variants:
        typer.echo(f"\n  {variant.name}: {variant.change}")
        for label, text in trial_lines(variant):
            typer.echo(f"    {label:<10} {text}")
    for name, error in trial.errors.items():
        typer.echo(f"\n  {name} failed: {error}")
    for name, reason in trial.not_run.items():
        typer.echo(f"\n  {name} was not started: {reason}")
    typer.echo("")
    for line in trial.verdict():
        typer.echo(line)
    for warning in trial.warnings:
        typer.echo(f"Careful: {warning}")
    without = ", without the failed runs" if trial.errors else ""
    typer.echo(f"Spent: {_known(trial.cost_usd, '${:.4f}')}{without}")
    if trial.variants:
        typer.echo(f"Saved {trial.folder / 'comparison.html'}")


def _save_diagnosis(result: DiagnosisResult, folder: Path) -> None:
    text = result.model_dump_json(indent=2) + "\n"
    (folder / "diagnosis.json").write_text(text, encoding="utf-8")
    write_reports([load_run(folder)], folder / "report", result)


def _save_variants(result: DiagnosisResult, file: Path) -> Path | None:
    file.unlink(missing_ok=True)  # an older one would not fit to this diagnosis
    if not (changes := variants(result.groups)):
        return None
    title = f"# Changes to test for run {result.run_id}, written by `ragscope diagnose`\n"
    section = {"benchmark": {"variants": changes}}
    text = yaml.safe_dump(section, sort_keys=False, allow_unicode=True, width=100)
    file.write_text(title + text, encoding="utf-8")
    return file


def _print_suggestions(result: DiagnosisResult) -> None:
    if not result.groups:
        return
    typer.echo("What to try. These are suggestions to test, not facts.")
    for group in result.groups:
        typer.echo(f"\n{TITLES[group.cause]} ({', '.join(group.questions)})")
        if group.advice:
            typer.echo(f"  {group.advice}")
        for number, suggestion in enumerate(group.suggestions, start=1):
            typer.echo(f"  {number}. {suggestion.change}")
            typer.echo(f"     Why    {suggestion.why}")
            typer.echo(f"     Check  {suggestion.check_text(len(group.questions))}")
        if group.left_out:
            typer.echo(f"  Left out, because the search gets no better: {'; '.join(group.left_out)}")
    if any(suggestion.check for group in result.groups for suggestion in group.suggestions):
        typer.echo("\nThe check repeats only the search. It does not know if the answers get better.")
    typer.echo("")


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
