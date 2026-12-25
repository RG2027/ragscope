"""Build the saved run of a planted example, without a key and without cost.

The search is real. The answers and the verdicts of the judge come from `replies.jsonl`, where they were
written by hand, because a fault such as an invented claim has to be planted on purpose.

    python examples/faults/record.py search examples/faults/library   # what the search finds
    python examples/faults/record.py save examples/faults/library     # write run/run.json and run/trace.json
"""

import json
import shutil
import sys
import tempfile
from pathlib import Path

from ragscope.config import load_config
from ragscope.metrics import Check, Score
from ragscope.runner import RunRecord, TraceFile, _summary, run


def search(folder: Path) -> tuple[RunRecord, TraceFile]:
    """Answer the questions with a fake model. Only the search results are of interest."""
    config = load_config(folder / "config.yaml")
    with tempfile.TemporaryDirectory() as temporary:
        record, saved = run(config, Path(temporary) / folder.name / "run")
        traces = TraceFile.model_validate_json((saved / "trace.json").read_text(encoding="utf-8"))
    names = {"setup", *(item.id for item in record.items)}
    traces.traces = [t for t in traces.traces if t.name in names]  # without the calls of the fake judge
    return record, traces


def score(reply: dict) -> dict[str, Score]:
    """The same formulas as RAGAS, on written verdicts. Every verdict is [passed, subject, reason]."""
    scores = {}
    for name in ("faithfulness", "context_precision", "context_recall"):
        checks = [Check(passed=p, subject=s, reason=r) for p, s, r in reply[name]]
        passed = [check.passed for check in checks]
        value = sum(passed) / len(passed) if passed else None
        if name == "context_precision":  # the average precision: useful contexts should come first
            hits = [sum(passed[:n]) / n for n, useful in enumerate(passed, start=1) if useful]
            value = sum(hits) / len(hits) if hits else 0
        scores[name] = Score(value=value, reason=f"{sum(passed)} of {len(passed)} passed.", checks=checks)
    relevancy, reason = reply["answer_relevancy"]
    evasive = relevancy == 0
    scores["answer_relevancy"] = Score(
        value=relevancy, reason=reason, checks=[Check(passed=not evasive, subject=reason)]
    )
    level, reason = reply["correctness"]
    text = f"Level {level}: {reason}"
    scores["correctness"] = Score(
        value=level / 2, reason=text, checks=[Check(passed=level == 2, subject="correctness", reason=text)]
    )
    return scores


def save(folder: Path) -> None:
    lines = (folder / "replies.jsonl").read_text(encoding="utf-8").splitlines()
    replies = {reply["id"]: reply for reply in map(json.loads, filter(None, lines))}
    record, traces = search(folder)
    for item in record.items:
        reply = replies.pop(item.id)
        if error := reply.get("error"):  # a question on which the pipeline crashed
            item.answer, item.contexts, item.scores, item.error = None, [], {}, error
            continue
        item.answer, item.scores = reply["answer"], score(reply)
        if len(reply["context_precision"]) != len(item.contexts):
            raise SystemExit(f"{item.id}: one context_precision verdict per context is needed")
    if replies:
        raise SystemExit(f"Not in the golden dataset: {', '.join(replies)}")
    names = next(item.scores for item in record.items if item.scores)
    record.scores = {name: _summary([i.scores[name] for i in record.items if i.scores]) for name in names}
    record.judge, record.scoring = "verdicts written by hand", None
    record.totals.failed = sum(item.error is not None for item in record.items)
    shutil.rmtree(folder / "run", ignore_errors=True)
    (folder / "run").mkdir()
    for name, content in (("run.json", record), ("trace.json", traces)):
        text = content.model_dump_json(indent=2) + "\n"
        (folder / "run" / name).write_text(text, encoding="utf-8", newline="\n")
    print(f"Saved {folder / 'run'}")


def show(folder: Path) -> None:
    record, traces = search(folder)
    ranks = {t.name: s.found for t in traces.traces for s in t.spans if s.name == "retrieve"}
    for item in record.items:
        print(f"\n=== {item.id}: {item.question}")
        for rank, chunk in enumerate(ranks[item.id], start=1):
            used = "sent to the model" if chunk.text in item.contexts else ""
            print(f"{rank:>3}  {chunk.source:<24} {' '.join(chunk.text.split())[:90]:<90}  {used}")


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("search", "save"):
        raise SystemExit(__doc__)
    {"search": show, "save": save}[sys.argv[1]](Path(sys.argv[2]))
