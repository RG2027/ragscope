"""The planted faults in examples/faults: the published numbers must be the real ones."""

import runpy
from pathlib import Path

import pytest

from ragscope.runner import load_run

FAULTS = Path(__file__).parent.parent / "examples" / "faults"


@pytest.mark.parametrize("name", ["library", "heldout"])
def test_published_numbers_are_the_measured_ones(name, capsys):
    script = runpy.run_path(str(FAULTS / "measure.py"))
    script["show"](script["measure"](FAULTS / name))
    summary = capsys.readouterr().out.split("\n\n")[1].split("\n  wrong")[0]
    assert "Right cause" in summary
    assert summary in (FAULTS / "README.md").read_text(encoding="utf-8")


def test_saved_run_still_matches_the_search():
    """`library` uses BM25, so its search can be repeated everywhere. The held-out set needs a model."""
    fresh, _ = runpy.run_path(str(FAULTS / "record.py"))["search"](FAULTS / "library")
    saved = load_run(FAULTS / "library" / "run")
    assert fresh.documents_sha256 == saved.documents_sha256
    answered = [(old, new) for old, new in zip(saved.items, fresh.items, strict=True) if not old.error]
    assert len(answered) == 31
    assert all(old.contexts == new.contexts for old, new in answered)
