import json

import pytest

from ragscope.dataset import load_dataset
from ragscope.types import RagscopeError

HEADER = '{"dataset": "demo", "version": "1.2.0"}'
Q1 = '{"id": "q1", "question": "Why?", "reference": "Because."}'
Q2 = '{"id": "q2", "question": "How?", "reference": "Slowly.", "sources": ["a.md"]}'


def write(tmp_path, *lines, newline="\n", encoding="utf-8"):
    path = tmp_path / "golden.jsonl"
    path.write_bytes(newline.join(lines).encode(encoding))
    return path


def test_loads_items_and_version(tmp_path):
    dataset = load_dataset(write(tmp_path, HEADER, Q1, "", Q2))
    assert (dataset.name, dataset.version) == ("demo", "1.2.0")
    assert [item.id for item in dataset.items] == ["q1", "q2"]
    assert dataset.items[1].sources == ["a.md"]


def test_header_is_optional(tmp_path):
    dataset = load_dataset(write(tmp_path, Q1))
    assert (dataset.name, dataset.version) == ("golden", "unversioned")


def test_hash_ignores_line_endings_and_byte_order_mark(tmp_path):
    unix = load_dataset(write(tmp_path, HEADER, Q1, Q2)).sha256
    windows = load_dataset(write(tmp_path, HEADER, Q1, Q2, newline="\r\n", encoding="utf-8-sig")).sha256
    assert unix == windows


def test_hash_changes_when_a_question_changes(tmp_path):
    before = load_dataset(write(tmp_path, Q1)).sha256
    after = load_dataset(write(tmp_path, Q1.replace("Why?", "Why not?"))).sha256
    assert before != after


@pytest.mark.parametrize(
    ("lines", "message"),
    [
        ([Q1, "{not json"], "line 2"),
        ([Q1, '{"id": "q3", "question": "Why?"}'], "line 2.*reference"),
        ([Q1, '{"id": "q3", "question": "  ", "reference": "x"}'], "line 2.*question"),
        ([Q1, Q1], "line 2.*q1"),
        ([Q1, "[1, 2]"], "line 2"),
        ([HEADER], "no questions"),
    ],
    ids=["bad json", "missing field", "blank question", "duplicate id", "not an object", "empty"],
)
def test_bad_dataset_names_the_problem(tmp_path, lines, message):
    with pytest.raises(RagscopeError, match=message):
        load_dataset(write(tmp_path, *lines))


def test_missing_file_is_a_clear_error(tmp_path):
    with pytest.raises(RagscopeError, match="not found"):
        load_dataset(tmp_path / "nope.jsonl")


def test_evidence_is_only_for_the_reader_and_does_not_change_the_hash(tmp_path):
    row = {"id": "q1", "question": "Is tea hot?", "reference": "Yes."}
    hashes = set()
    for extra in ({}, {"evidence": "Tea is hot."}):
        path = tmp_path / "golden.jsonl"
        path.write_text(json.dumps(row | extra), encoding="utf-8")
        hashes.add(load_dataset(path).sha256)
    assert len(hashes) == 1


def test_a_question_can_have_no_quote_one_or_several(tmp_path):
    row = {"question": "Is tea hot?", "reference": "Yes."}
    rows = [
        row | {"id": "a"},
        row | {"id": "b", "evidence": "Hot."},
        row | {"id": "c", "evidence": ["x", "y"]},
    ]
    dataset = load_dataset(write(tmp_path, *(json.dumps(r) for r in rows)))
    assert [item.quotes for item in dataset.items] == [[], ["Hot."], ["x", "y"]]
