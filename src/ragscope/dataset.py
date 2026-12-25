"""Load a golden dataset: one JSON object per line, with an optional header line for the version."""

import hashlib
import json
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from ragscope.types import RagscopeError

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class GoldenItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: Text
    question: Text
    reference: Text
    sources: list[str] = Field(default_factory=list)
    # The sentence that proves the reference, copied from the document, or several of them. It helps people
    # who review the dataset, and `ragscope diagnose` uses it to follow the fact through the pipeline.
    evidence: str | list[str] | None = None

    @property
    def quotes(self) -> list[str]:
        return [self.evidence] if isinstance(self.evidence, str) else self.evidence or []


class Dataset(BaseModel):
    name: str
    version: str
    sha256: str
    items: list[GoldenItem]


def load_dataset(path: str | Path) -> Dataset:
    path = Path(path)
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except FileNotFoundError:
        raise RagscopeError(f"Dataset not found: {path}") from None

    name, version = path.stem, "unversioned"
    items: dict[str, GoldenItem] = {}
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        where = f"{path}, line {number}"
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise RagscopeError(f"{where}: not valid JSON ({error.msg})") from None
        if not isinstance(row, dict):
            raise RagscopeError(f"{where}: expected a JSON object")
        if not items and "dataset" in row:
            name, version = str(row["dataset"]), str(row.get("version", version))
            continue
        try:
            item = GoldenItem.model_validate(row)
        except ValidationError as error:
            first = error.errors()[0]
            raise RagscopeError(f"{where}: {'.'.join(map(str, first['loc']))}: {first['msg']}") from None
        if item.id in items:
            raise RagscopeError(f"{where}: id '{item.id}' is used twice")
        items[item.id] = item

    if not items:
        raise RagscopeError(f"{path} has no questions")
    return Dataset(name=name, version=version, sha256=_hash(items), items=list(items.values()))


def _hash(items: dict[str, GoldenItem]) -> str:
    """Hash the parsed content, so line endings do not change it between Windows and Linux."""
    content = json.dumps([item.model_dump(exclude={"evidence"}) for item in items.values()], sort_keys=True)
    return hashlib.sha256(content.encode()).hexdigest()
