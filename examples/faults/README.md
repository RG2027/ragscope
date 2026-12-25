# Planted faults

Two sets of questions with faults that were planted on purpose. They show what `ragscope diagnose` does and
measure how often it is right. Both work without a key and without cost:

```bash
ragscope diagnose examples/faults/library/run
python examples/faults/measure.py examples/faults/library
```

The first command also writes `report.html` in the folder of the run, with a section about the diagnosis. `--try`
works here, too, but only shows how it works: it asks a fake model, which cannot use a better search.

| Folder | Questions | Written by | Search |
|---|---|---|---|
| `library` | 24 faults, 8 healthy | the author of the rules, before the rules | BM25 |
| `heldout` | 25 faults, 7 healthy | a separate AI agent that never saw the rules | local embedding model |

The search in both runs is real. The answers and the verdicts of the judge were written by hand, because an
invented claim has to be planted. `labels.jsonl` names the planted cause and says why.

## How often it is right

The number to trust is the **first** run on `heldout`: the right cause for **20 of 25** faults, and a false
alarm for **3 of 7** healthy questions.

One mistake in that run was a real bug: a model that said "I do not know" was accused of inventing something.
It was fixed, so the numbers of today are a little better, but `heldout` is no longer unseen:

```text
Right cause: 21 of 25 faults
False alarms: 3 of 7 healthy questions
When it says `sure`: 9 of 10 right
```

On `library` the result is better, because the same author wrote the questions and the rules:

```text
Right cause: 23 of 24 faults
False alarms: 0 of 8 healthy questions
When it says `sure`: 11 of 11 right
```

## What it gets wrong

- **Right answers with one low score** (`q04`, `q05`, `q31`). The label says that nothing is wrong. The tool
  explains the low score anyway. These are the three false alarms.
- **A fact in a big chunk that the search misses** (`q08`). Is the chunk or the search to blame? The tool says
  the chunk, the label says the search.
- **A fact in a chunk just below the size that counts as big** (`q11`), which is 2,000 characters.
- **No quote and few shared words** (`q16`). The tool says `unclear`. An `evidence` quote in the golden dataset
  solves this.
- **A question with two right answers** (`q18`), and **a reference that is an opinion** (`q24` in `library`).

With 3 to 5 questions per cause, these numbers are a rough guide and not a benchmark. No real model wrote these
answers, so a real run can behave differently.
