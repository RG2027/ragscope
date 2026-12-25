"""Compare what `ragscope diagnose` says with the faults that were planted.

python examples/faults/measure.py examples/faults/library
"""

import json
import sys
from pathlib import Path

from ragscope.diagnose import diagnose


def measure(folder: Path) -> list[tuple[str, str, str, bool]]:
    """(id, planted, found, certain) for every question. `ok` means that nothing is wrong."""
    lines = (folder / "labels.jsonl").read_text(encoding="utf-8").splitlines()
    planted = {label["id"]: label["cause"] for label in map(json.loads, filter(None, lines))}
    found = {diagnosis.id: diagnosis for diagnosis in diagnose(folder / "run").weak}
    return [
        (id, cause, found[id].cause.value if id in found else "ok", id in found and found[id].certain)
        for id, cause in planted.items()
    ]


def show(rows: list[tuple[str, str, str, bool]]) -> None:
    print(f"{'planted':<26}right")
    for cause in dict.fromkeys(planted for _, planted, _, _ in rows):
        group = [found for _, planted, found, _ in rows if planted == cause]
        print(f"{cause:<26}{group.count(cause)} of {len(group)}")
    faults = [(planted, found) for _, planted, found, _ in rows if planted != "ok"]
    healthy = [found for _, planted, found, _ in rows if planted == "ok"]
    certain = [(planted, found) for _, planted, found, sure in rows if sure]
    print(f"\nRight cause: {sum(p == f for p, f in faults)} of {len(faults)} faults")
    print(f"False alarms: {sum(found != 'ok' for found in healthy)} of {len(healthy)} healthy questions")
    print(f"When it says `sure`: {sum(p == f for p, f in certain)} of {len(certain)} right")
    for id, planted, found, sure in rows:
        if planted != found:
            print(f"  wrong: {id}: planted {planted}, found {found}{' (sure)' if sure else ''}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    show(measure(Path(sys.argv[1])))
