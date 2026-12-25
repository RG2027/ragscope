# Good first issues

Small tasks that are really missing today. Each one touches few files and needs no API key, except where noted. Read [CONTRIBUTING.md](../CONTRIBUTING.md) first, and open or comment on an issue before you start, so two people do not do the same work.

## 1. Metric: words shared with the reference

**Why:** All built-in metrics ask a judge model. A metric that only compares words is free, gives the same result every time, and shows when the judge is far off.

**What:** A metric `token_f1` that compares the words of the answer with the words of the reference: precision, recall, and their harmonic mean as the score.

**Where:** A new file in `src/ragscope/metrics/`, and a test. Follow [How to add a metric](../CONTRIBUTING.md#how-to-add-a-metric).

**Done when:** The same words give 1, no shared words give 0, repeated words count only as often as they appear in both, and an empty answer gives 0 with a reason.

## 2. Chunker: whole sentences

**Why:** `recursive` splits at paragraphs, lines and then words, and `fixed` splits anywhere. Both can cut a sentence in half, so a context may miss the part that matters.

**What:** A chunker `sentence` that puts as many whole sentences into a chunk as fit into `chunk_size`.

**Where:** A new file in `src/ragscope/chunkers/`, and tests in `tests/test_plugins.py`.

**Done when:** No chunk ends in the middle of a sentence, except when one sentence alone is longer than `chunk_size`. No text gets lost. `examples/quickstart/benchmark.yaml` runs with it.

## 3. Command: list the plugins

**Why:** Today you see the available names only in the README, or in the error message after a typo.

**What:** `ragscope plugins` prints every chunker, retriever, re-ranker and metric with the first line of its description.

**Where:** `src/ragscope/cli.py`, and a test in `tests/test_cli.py`. `registry.available(kind)` already returns the names. Some plugins describe themselves on the class, others at the top of their file.

**Done when:** A new plugin file appears in the list without a change to the command.

## 4. Read HTML documents

**Why:** The built-in pipeline reads only `.md` and `.txt` files, but much documentation exists as HTML.

**What:** Also read `.html` files, without tags, scripts and styles. The `html.parser` module of Python is enough, so no new dependency is needed.

**Where:** `load_documents` in `src/ragscope/pipeline.py`, and tests in `tests/test_pipeline.py`.

**Done when:** Text from headings, paragraphs and lists arrives with spaces between the blocks, and the content of `<script>` and `<style>` does not.

## 5. Example for a local Ollama server

**Why:** Ollama offers an OpenAI-compatible address, so ragscope should work with it for free. Nobody has tried it yet.

**What:** An example config, `examples/quickstart/ollama.yaml`, for the answers, the embeddings and the judge.

**Where:** Start from `examples/quickstart/real.yaml` and change `base_url` and the models. Needs a computer that can run a small model.

**Done when:** `ragscope run` finishes with it, and the comments in the file name the models to download. If something fails, a bug report with the error is just as useful.

## 6. Test on macOS

**Why:** CI covers Linux and Windows. Nobody has checked macOS.

**What:** Add `macos-latest` with Python 3.12 to the tests.

**Where:** The `matrix` in `.github/workflows/ci.yml`.

**Done when:** The new job passes, or the problems it finds are fixed or reported.
