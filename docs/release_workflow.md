# Release Workflow

Last updated: 2027-01-01

The current public release is `tasks46_20261119`: 25 models on 46 tasks, dated
November 19, 2026. Its results are published on the
[benchmark page](https://www.hannohilbig.com/llm-benchmark/).

## Current Release

- Data: [`output/sidecar/release_20261119_tasks46/`](../output/sidecar/release_20261119_tasks46)
- Tasks: [`tasks_ext_v2_20261114/`](../tasks_ext_v2_20261114)
- Release build:
  [`build_ext_release.py`](../experiments/task_ext_20261114/build_ext_release.py)
- Page config:
  [`benchmark_page_tasks46.yaml`](../experiments/benchmark_page_tasks46.yaml),
  selected with the `BENCHMARK_PAGE_CONFIG` environment variable
- Page build: [`docs/update_benchmark_page.md`](update_benchmark_page.md)

The release build reads item-level predictions that are not in the repository,
so it does not run on a fresh clone.

## First Release (Earlier)

The rest of this file is the workflow for the first release, which covered 34
tasks (33 since `halterman_ccc_protest` was held out on 2026-09-18). The PDF
report is the authoritative account of that release; the checked-in CSVs,
figures, tables, prompts, and manifests support it.

## First-Release Files

The files of the first release live directly under `output/`:

- [`output/predictions.csv`](../output/predictions.csv)
- [`output/summary.csv`](../output/summary.csv)
- [`output/predictions_batched.csv`](../output/predictions_batched.csv)
- [`output/summary_batched.csv`](../output/summary_batched.csv)
- [`output/summary_batched_local_b10.csv`](../output/summary_batched_local_b10.csv)
- [`output/report_pdf.pdf`](../output/report_pdf.pdf)

Its task and model definitions live in:

- [`tasks/`](../tasks)
- [`models/`](../models)

The generated task inventory is [`docs/task_inventory.md`](task_inventory.md).
Regenerate it whenever task manifests change:

```bash
python3 code/task_inventory.py --write
python3 code/task_inventory.py --check
```

## Development Runs

Intermediate or exploratory outputs should not overwrite the public release
files until the comparison set is complete enough to interpret. Keep such files
in ignored working directories such as `output/sidecar/`, `output/openai_batch/`,
or `output/anthropic_batch/`, then promote only after the intended task-model
grid is complete and checked.

Before launching a long local, remote, or API run, register it in the run ledger.
The append-only ledger lives at `output/run_registry.jsonl`, and the readable
snapshot is `docs/run_status.md`. Both files are ignored because they can
contain local paths, process ids, API batch ids, and cost notes.

Typical registration:

```bash
python3 code/run_registry.py start \
  --run-id local-example-20260518 \
  --runner benchmark.py \
  --host local \
  --task-scope tasks \
  --model-scope example-model \
  --output output/sidecar/example_predictions.csv \
  --log logs/example_20260518.log

python3 code/run_registry.py render-status
```

Use `finish` for terminal states and `update --run-status tabled` for completed
runs that should not enter the public benchmark, for example because invalid
output rates are too high.

## Promotion Rule

Promote a run into the public release files only when all of the following hold:

- the intended task-model grid is complete or the missing cells are explicitly
  out of scope;
- row counts match the task inventory;
- summaries rebuild cleanly;
- report figures and tables rebuild cleanly;
- the PDF renders; and
- public docs describe the new task and model counts.

## Release Checklist

Before posting or pushing a public release:

```bash
python3 code/task_inventory.py --check
python3 code/build_coverage_matrix.py
python3 -m unittest discover -s tests
Rscript code/build_report_assets.R
quarto render output/report_pdf.qmd --to pdf
```

Then check:

- [`README.md`](../README.md)
- [`docs/schema.md`](schema.md)
- [`docs/reproduce.md`](reproduce.md)
- [`docs/prompts_provenance.md`](prompts_provenance.md)
- [`docs/post_release_changes.md`](post_release_changes.md)

Statements about the first release should use the same task count, model count,
main F1 terminology, and batching terminology as the PDF report. Statements about
the current release should match `output/sidecar/release_20261119_tasks46/`.

## arXiv Checklist

Use the PDF report as the authoritative manuscript. Before uploading to arXiv:

1. Render the PDF and keep the generated LaTeX source.

```bash
quarto render output/report_pdf.qmd --to pdf
```

2. Build the minimal source bundle.

```bash
python3 code/build_arxiv_bundle.py
```

3. Compile the bundle from a clean directory before upload. The tarball is
   written to `output/arxiv/polsci-open-bench-arxiv-source.tar.gz`, with a file
   manifest at `output/arxiv/manifest.txt`.

Recommended arXiv categories:

- Primary: `cs.CL` (Computation and Language)
- Secondary: `cs.LG` if a machine-learning audience is useful

The source bundle contains the Quarto-generated `main.tex` and the referenced
figure files only. References are embedded in the generated LaTeX by Pandoc, so
the arXiv bundle does not need `references.bib` to compile.
