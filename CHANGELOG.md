# Changelog

Notable changes to the benchmark: task set, gold labels, prompts, metrics, and
anything that moves published numbers. Entries are newest first.

Two conventions hold throughout:

- **Published results are not rewritten in place.** When a task definition
  changes, the v1 manifest, prompt and predictions stay as they were and the
  corrected version ships alongside under `tasks_v2/` and `prompts_v2/`. When a
  metric changes, the previous output is preserved next to the new one and a flag
  reproduces it exactly.
- **A change that moves a published number says so, with the number.**

## 2026-11-19 Release `tasks46_20261119`: 25 models on 46 tasks

This is the current release. Its numbers are new and do not replace earlier
ones: the tasks, texts and many of the models differ from the November 6
release (43 models on 33 tasks), so the two are not directly comparable. Data:
`output/sidecar/release_20261119_tasks46/`.

- Models. 13 open-weight and 12 API models. Gemini 4 Argon has the highest mean
  F1 (0.703); the best open-weight model is Gemma 4 31B (W4A16) at 0.694.
- Tasks. 46 tasks from `tasks_ext_v2_20261114/`. 24 of them are corrected (v2)
  versions of tasks in `tasks/`; the other 22 are new to the benchmark. The ten
  tasks in `tasks/` that are not in this release are
  `agoraspeech_criticism_agenda`, `brandt_political_relevance`,
  `burnham_polnli_entailment`, `burnham_polnli_event_entailment`,
  `chae_semeval_stance`, `gilardi_relevance`, `halterman_ccc_protest` (held out
  since 2026-09-18), `haunss_papea_claims`, `haunss_papea_fgz_forms` and
  `osnabruegge_cross_domain_topic`. The folder also holds
  `lemens_gallego_tweet_position`, a numeric-score task that has no F1 and is
  not in the release; its three-class version is.
- Texts. 4,298 per model: 100 per task, 50 for the six tasks with the longest
  texts, and 99 for `bestvater_wm_stance` and `twitcivility_impoliteness`, which
  each lost one text that OpenRouter's moderation flagged for the Anthropic
  models.
- Scoring. Mean F1 with equal weight per task. Macro F1 leaves out classes with
  no gold item in the sample, and ASSASSINATION in `halterman_keith_bfrs` (see
  the next entry). Malformed answers and failed requests count as incorrect.
- **Intervals corrected the same day.** The item-resampling intervals first
  committed were too low on tasks with rare classes, because a class counted as
  zero whenever a bootstrap draw left out all of its gold items. They were
  rebuilt; means, ranks and task-resampling intervals did not change.
- Checks on this release: `docs/contamination_timing_check.md` and
  `docs/subgroup_analysis.md`.

## 2026-11-14 Task set and scoring decisions for the next release

These took effect in release `tasks46_20261119` (entry above). The text below is
as decided on 2026-11-14.

No published number changes: the frozen panels keep their task set and metric.

- `brandt_political_relevance` will be left out. Its gold label
  is the BBC News "politics" section, not coded political relevance.
- `burnham_polnli_event_entailment` will be left out. All its pairs are already in
  `burnham_polnli_entailment`, so that subtask was counted twice.
- `halterman_keith_bfrs` v2 leaves ASSASSINATION out of the headline macro
  average (new manifest field `headline_exclude_labels`). The class stays an
  answer option and its items stay in the sample; its per-class F1 is still
  reported. Gold codes domestic and honour killings as ASSASSINATION, while the
  codebook's OTHER example is one.
- Both stay in `tasks/` unchanged, because the frozen panels load them; the
  next release's task list leaves them out. Fixes for 25 tasks are in `tasks_v2/`; see
  `docs/task_quality_audit_20261114.md` and `docs/prompts_provenance.md`.

## 2026-11-06 Release `refresh_20261106`: 43 models on 33 tasks

An earlier release; the current one is `tasks46_20261119` (entry above). Data:
`output/sidecar/refresh_20261106_release_33/`.

- Adds 12 models to the September panel: 11 API models and one open-weight model,
  MiMo V2.6 Flash, which ran on more than one GPU. The release covers 22 API and
  21 open-weight models.
- The 33 tasks and the 3,300 texts per model are those of the September panel.
  The mean F1 of each of its 31 models is unchanged.
- Claude Opus 5 stays first (0.714). The best of the added models is Claude Opus
  5.5 (0.702).

## 2026-10-19 Corrected claims, chance baselines, constrained-decoding data

No score changes. Several sentences in the README, report and page compared
groups in a way that favoured one side or left out a setting; they now report
the fair comparison next to the old one.

- Supervised baseline. The README and report compared E5 at 2,000 labels
  (0.672) with the best local model chosen separately for each task (0.697).
  The best single local model on the same 30 tasks, Gemma 4 31B, reaches 0.679,
  and both numbers are now reported. Zero-shot still wins.
- Open against API, September panel. "The best open model matches or beats the
  best API model on 14 of 33 tasks" takes the best of 19 open models against the
  best of 11 API models on every task. The README now reports one fixed pair,
  Llama 3.1 70B against Claude Opus 5: 9 of 33 tasks, with Opus ahead by 0.040
  F1 on average. The page caption gives both counts, and the complexity caption
  states the low-complexity gap it computes (open ahead by 0.01) instead of the
  untested wording "scores as high as". The README sentence calling the 0.013
  gap "the same gap as in the main release" is removed; the two releases differ
  in models, items and scoring.
- Cost. The page caption keeps the 220x ratio at standard prices and adds the
  ratio at batch prices, about 110x, since Anthropic offers a batch discount and
  Jev does not.
- Settings. The README and page now state that Jev 1.13 receives the prompt
  inside its provider's choice format, that most API models ran at their
  provider's default temperature (DeepSeek at 0.1, open models at 0), and that
  each model coded each text once. The page explains what Jev 1.13 is and names
  the release ID in the citation line.
- Constrained-decoding experiment. The item-level predictions (labels and
  parse errors only) are now in `output/sidecar/schema_parity_20260918/`, and
  `code/build_schema_parity.py` recomputes the reported result from them:
  -0.0014 F1 for constrained decoding, interval [-0.0029, 0.0000], better in 53
  of 136 checkpoint-task cells. The README states that these were vLLM
  checkpoints, not the Ollama models of the main release.
- Chance baselines. `code/build_chance_baselines.py` writes
  `output/chance_baselines.csv`: always predicting the most common label
  averages 0.154 F1 over the 33 tasks, guessing at the gold label rates 0.253,
  against 0.713 for the best model per task. On `bestvater_wm_stance` 85% of
  items are positive, so always answering yes (0.918) beats every model (best
  0.905).
- `CITATION.cff` added. `LICENSE` no longer points to the nonexistent
  `candidates.yaml` and limits the MIT license to the code.

## 2026-10-19 Stricter output parsing, safer runner defaults

None of these changes moves a published number: predictions are parsed when a
model is called, and the checked-in predictions files are not reparsed. They
apply to new runs.

- Parsing (`code/benchmark.py`, `code/batch_benchmark.py`). Once an answer
  decodes to a JSON object, the label must be in that object. A missing key is
  now a parse error rather than a 0 for binary and multi-label tasks, and an
  unknown categorical value is a parse error rather than a substring match
  against the raw text. Before, `{"criticism_or_agenda": "unclear"}` was read
  as `criticism` because the key name contains that label. Label values and
  keys match case-insensitively. The fallback for non-JSON answers matches
  whole words and prefers the longer of two nested labels ("Not Support" over
  "Support").
- Batched runs. A response with more or fewer objects than items is recorded as
  unusable for the whole batch, because answers are matched to items by
  position and one skipped item would shift every later answer.
- Ollama context window. Calls set `num_ctx` to 32,768, the default Ollama
  0.19.0 chose on the 32 GB machine used for the main release. Checked on that
  setup: the longest prompt plus item is about 3,600 tokens and was read in
  full, so the main release was not affected by truncation.
- Runner defaults. Both runners refuse to overwrite the checked-in
  `output/predictions.csv` or `output/predictions_batched.csv` without
  `--overwrite-release`. With `--merge-into` and no `--output`, the run's own
  rows now go to `output/tmp/` instead of first overwriting the file being
  merged into. `benchmark.py --dry-run` lists tasks, items, models and the
  number of calls without calling any model.
- Tests. Tests that need untracked per-request outputs under `output/sidecar/`
  are skipped on a fresh clone with the missing path named
  (`tests/local_data.py`).
- Page. Staging removes the 1.3 MB embedded release data that only the local
  verifier reads, and the family-figure caption no longer mentions the removed
  task selector.

## 2026-09-22 Benchmark page published

- The page is live at <https://www.hannohilbig.com/llm-benchmark/>, linked from
  the Data section of the homepage and in the sitemap. It reports the 33-task,
  31-model release; the figures and text come from
  `code/render_refresh_paper_figures.R` and `code/build_refresh_preview.py`.
- Figures are redrawn in the CLARA house style, models as rows with 95% task
  intervals, and a new figure plots mean F1 against cost per 1,000 texts for the
  API models. The speed figure covers 13 open-weight models in two panels, one
  per group of runs that share texts and settings on the same GPU model.
- API-versus-open comparisons now use all 19 open models that run on one GPU,
  not the six featured ones. On that basis an open model matches or beats the
  best API model on 14 of 33 tasks, the same figure the README reports.
- The page carries a release date, a collapsed list of the 33 tasks, a citation,
  a contamination caveat and links to the code and release data. Long tables,
  the task selector and the paired-comparison widget are gone.
- Text edits and cuts were approved item by item in
  `docs/llm_benchmark_page_text_proposals.md`, which records what was applied.

## 2026-09-21 September panel published with all 31 models on 33 tasks

- The September panel now covers 11 API models and 20 open-weight checkpoints on
  the 33 active tasks, 3,300 frozen items per model
  (`output/sidecar/refresh_20260910_release_33/`). The earlier homepage preview
  used 34 tasks and the previous metric and had no Gemini. The nine original API
  means reproduce the previous 33-task release exactly.
- Open-weight means on the 33-task panel are 0.031 to 0.038 F1 higher than on the
  34-task preview, because the held-out task and the metric correction move every
  model. The best open models are Qwen3.8 Flash-Next (0.675, two GPUs) and Llama
  3.1 70B FP8 (0.675, one GPU), 0.039 F1 below Claude Opus 5.
- **Gemini numbers move.** The Gemini run's own summary dropped malformed rows;
  every other panel model counts them as incorrect. Under the common rule
  gemini-3.8-flash is 0.687, not 0.692 (36 malformed responses on the 33 tasks),
  and gemini-3.1-flash-lite 0.681, not 0.682. No README claim changes.
- The page is published at <https://www.hannohilbig.com/llm-benchmark/>. Its API
  cost table uses the same standard-rate, evidence-labelled costs as the README.
- The refresh track is frozen at `3c7ad07` and the model roster is closed: no
  further runs of MiniMax M3, GLM-5.3, GLM-5.3-Flash or Kimi K3, and GPT-OSS 120B
  stays excluded.

## 2026-09-21 API panel extended to Gemini, plus cost, latency and GEPA

- Added `gemini-3.8-flash` and `gemini-3.1-flash-lite` to the September API
  panel on the frozen 33-task, 100-item sample, through the same request builder
  the OpenAI and DeepSeek runs used. Gemini thinks by default and those tokens
  are billed while counting against `max_tokens`; left on, they truncated 10.4%
  of responses mid-JSON. The scored run sets `reasoning_effort: "none"`, which is
  the configuration the rest of the panel ran under.
- Measured per-request latency for all 11 API models with one sequential,
  unbatched sample of 99 stratified items each. The panel itself cannot supply
  this, because its original models went through batch endpoints.
- Put every cost figure on one basis: standard, non-batch, sequential rates.
  Anthropic's estimate had been priced at batch rates, which made it look about
  half as expensive as a like-for-like comparison supports. Cost evidence is now
  labelled per model, from provider billing records down to token estimates.
- Ran GEPA prompt optimisation on Jev over 30 tasks, optimising on rows the
  benchmark never sampled and scoring on the untouched frozen items. Held-out
  gain is +0.011 F1 with a paired interval containing zero, against +0.048 on the
  rows used to select the prompts.

## 2026-09-19

### Added

- **Supervised baselines as a function of training-set size.** The paper
  previously conceded in its limitations that supervised classifiers "may be
  cheaper and more reliable" without testing it. `code/build_supervised_baseline.py`
  now measures the crossover: how many hand-coded labels a classifier needs before
  it matches zero-shot LLM coding.

  Design. Each task's unsampled remainder is labelled training data and the test
  set is the exact 500 items every LLM was scored on, rendered through the same
  `task_registry` template, scored through `code/scoring.py` with the same
  support-only rule and pinned label set. The supervised and LLM columns are
  therefore on one metric over one test set. Two classifiers, both logistic
  regression on identical training draws: TF-IDF features, and frozen
  `intfloat/multilingual-e5-large` embeddings. Six of the tasks are not English,
  which rules out English-only encoders. Training sizes 50 to 2,000 with five draws
  each, over the 30 tasks with a remainder.

  | Hand-coded labels | TF-IDF | E5 embeddings |
  |---:|---:|---:|
  | 50 | 0.327 | 0.447 |
  | 250 | 0.435 | 0.595 |
  | 1,000 | 0.519 | 0.660 |
  | 2,000 | 0.549 | 0.672 |

  Zero-shot reference on the same 30 tasks: 0.697 best local, 0.711 best API.

  So zero-shot coding still wins at 2,000 labels per task. The embedding
  classifier matches or beats the best local model on 10 of 30 tasks at that size
  and on 13 of 30 at some size, with a median crossover near 1,000 labels;
  bag-of-words manages four tasks at any size. Representation dominates the
  classifier: E5 adds 0.14 mean F1 at every training size over the same logistic
  regression, and on the Japanese task TF-IDF reaches 0.098 against 0.736, because
  word-level features cannot segment Japanese.

  The classifier wins where the label follows a corpus-specific convention
  (Japanese policy areas, cross-domain topics, Spanish request topics, GTD attack
  types) and loses on semantic judgment (entailment, stance, incivility). Three of
  the tasks it wins were flagged in the source-fidelity audit for exactly that
  property.

  Reported in `output/report_pdf_v2.qmd` section 3.7 with
  `output/figures/fig-supervised-curve.png`; per-task crossovers in
  `output/supervised_crossover.csv`.

- **Training pool capped at 3,000 rows per task** (`POOL_CAP`). The original design
  embedded all 246,532 frame rows and evaluated a full-remainder point. That point
  answered a question nobody asks, since no one hand-codes 36,838 examples, and it
  was the expensive one: it required a 505 MB embedding cache on a disk with
  118 MB free, and TF-IDF bigram fits over 36,838 documents inside a grid search
  dominated the runtime. Capping cuts the cache to 192 MB, and has the side benefit
  that both classifiers now train on identical draws, so the two curves differ only
  by representation. The cost is that no supervised ceiling at full data is
  reported, which the report states rather than implies.

### Changed

- **`output/report_pdf.qmd` and the PDF are now the revised report.** The 33-task
  set, the corrected metric, the constrained-decoding experiment and the supervised
  baseline are all in the canonical report rather than a parallel v2 file. The
  previous version remains in git history. New prose was revised against
  `hanno-voice`, `clarity-reviewer` and `avoid-ai-writing`: a bootstrap interval
  whose sign convention was unreadable now states its direction in words, a
  paragraph carrying five decimals was split into claim and detail, two rhetorical
  contrasts were replaced with plain statements, and a reference to tasks "flagged
  earlier in this paper or its companion audit" now names which tasks and why.

### Known issues

- Multilingual-E5 truncates at 512 tokens while the LLM sees the whole item, so the
  embedding classifier is understated on long-document tasks. The TF-IDF line has
  no such limit and does not overtake it, which bounds the concern without removing
  it.
- A fine-tuned encoder is untested and would likely sit above the frozen-embedding
  curve. These results locate the crossover for a cheap supervised pipeline, not a
  ceiling for supervised methods.
- `yan_bernhard_offensive` has open-weight Hive results only. It needs the four
  commercial API models (paid inference, needs a cost estimate and approval) and
  the remaining open-weight checkpoints before it can join the 33-task headline
  panel. Until then it is an extension, reported separately.
- `output/embeddings/` is gitignored and regenerable; rebuilding it takes roughly
  an hour on an Apple Silicon GPU.

## 2026-09-18

### Changed

- **`halterman_ccc_protest` is excluded from the benchmark**, pending the source
  pairing file. It remains in `tasks/` with `status: excluded`, so the manifest,
  prompt, data and past predictions are all intact and the decision is reversible
  by deleting that key.

  CCC's `type` field is a free-text, semicolon-separated descriptor, not a
  mutually exclusive category. In the public release (Harvard Dataverse
  `doi:10.7910/DVN/6OPP7H`, 72,181 events) 6.8 percent of events carry several
  types at once, and among the 2,883 whose type includes "march", 1,546
  (54 percent) list `protest` or `rally` first. Collapsing to the first listed
  type therefore labels a march as PROTEST about half the time, which is both
  what the gold does and what contradicts the codebook printed in the task's own
  prompt. The task cannot be rebuilt from public data: CCC ships terse curator
  notes, not the news-story prose the benchmark uses, and the pairing of events
  to articles is Halterman and Keith's own unpublished work.

  Effect on the headline: local models match or exceed the best API model on
  **9 of 33** tasks rather than 10 of 34, and the mean best-API-minus-best-local
  gap moves from +0.0112 to +0.0130. Model ordering is unchanged. CCC was one of
  the tasks local models won, so excluding it slightly favours the API side.

- **Macro F1 no longer counts labels with zero gold support as zeros.** The
  categorical metric averaged over every label declared in a manifest; a label
  absent from the sample can only score 0, so it entered the mean as one.
  `code/scoring.py` is now the single implementation for every summary and
  analysis script.

  Three tasks change, the other 30 are identical:

  | Task | Before | After | Cause |
  |---|---|---|---|
  | `mellon_bes_mii_2024` | 0.505 | 0.721 | 15 of 50 declared labels have no gold support |
  | `cap_crs_policy_topic` | 0.669 | 0.702 | 1 of 21 |
  | `haunss_papea_claims` | 0.396 | 0.426 | 2 of 28 |

  All ten model means rise by roughly 0.009 and the ordering is unchanged,
  because the correction removed a penalty that applied to every model equally.
  `python3 code/build_summary.py --legacy-all-labels` reproduces the published
  numbers exactly; they are also kept at
  `output/summary_legacy_all_labels.csv` and
  `output/summary_batched_legacy_all_labels.csv`.

  `code/build_frontier_2026.py`, `code/summarize_hive_bakeoff.py` and the frozen
  18-task frontier panel calibration stay pinned to the legacy metric on purpose,
  so existing frontier and refresh panels keep reproducing. Recalibrating that
  panel is a deliberate analysis decision and has not been made.

- **Report prose and PDF rebuilt** against the corrected metric. They are NOT yet
  updated for the CCC exclusion: `output/report_pdf.pdf` still describes 34 tasks
  and "10 of 34", because that is a substantive claim change rather than a
  rounding update and needs sign-off. The CSV summaries, figures and appendix
  tables in `output/` do reflect the 33-task set, so the PDF and the rest of
  `output/` currently disagree. README carries a note to that effect.

### Added

- **New task `yan_bernhard_offensive`, in `tasks_ext/` rather than `tasks/`.**
  Replies to political canvassing text messages, labelled offensive or not.
  Source: Yan and Bernhard (2024), Harvard Dataverse `doi:10.7910/DVN/UYKE7T`.
  3,376 texts after cleaning (2.0 percent dropped: one text whose duplicates
  disagreed on gold, plus deduplication).

  Gold is the majority of three crowd rating slots. Those slots are not three
  named coders -- each text was rated by three Prolific respondents, ten texts
  per respondent -- which is why slot 3 agrees poorly with the other two
  (Cohen's kappa 0.27-0.33, against 0.73 between slots 1 and 2). Raters saw a
  five-point ordinal scale and the binary is the authors' own collapse of it;
  the exact cut point is not recoverable from the released file, so the benchmark
  treats the authors' binary as the direct source label. Unanimity across the
  three slots is 0.809 and should be reported alongside model scores.

  Sampled at 1,000 items rather than the usual 500: the positive class is
  6.6 percent of the frame, so a 500-item draw yields only about 33 offensive
  replies, which makes positive-class F1 unstable. The realised sample has 59
  positives in 1,000 items.

  It lives in `tasks_ext/` because adding a manifest to `tasks/` raises the
  all-manifests count to 35 and breaks every frozen panel pinning
  `expected_tasks: 34`. It is scored on the four Hive checkpoints only and
  carries no local-vs-API comparison: the six published Ollama models cannot be
  run (mac2 has no ollama service and no pulled models) and the API models cost
  money. It does not enter the 33-task headline.

  This does not replace `halterman_ccc_protest`. CCC was protest-form
  classification and the event-coding family already holds six tasks; no
  candidate in the expansion list measures what it measured.

- **Candidate list verified.** `docs/task_expansion_candidates.csv` had stale
  access flags. Of seven candidates with DOIs, one is ingestible
  (`yan_bernhard`), one is real but only 100 rows
  (`haunss_papea_full_article_claims`), and four fail outright:
  `where_do_parties_talk_about_what` (corpus text column 100 percent NA across
  41,497 rows), `policlim_climate_manifestos` (no text column; Manifesto Project
  terms restrict redistribution), `ziegler_manipulation_checks` (no data files at
  all), `radford_2021_automated_dictionary_generation` (word2vec embeddings, not
  a labelled corpus). `hobbs_green_open_ended_attitudes` is unverified; its
  archive is a single 12.8 GB capsule and was not downloaded. Three rows that
  read as unimplemented were corrected to `implemented`.

- **`tasks_v2/` and `prompts_v2/`** hold corrected definitions for five tasks.
  v1 is untouched, so published results stay reproducible. Four are item-paired
  with v1; `brandt_gtd_attack_type` is not, because it drops rows.

  | v2 task | Fix |
  |---|---|
  | `brandt_gtd_attack_type` | Drops the `Unknown` class. GTD assigns it when the source report did not specify the method, which the model cannot see: 47 of 500 items, 3.2 percent accuracy across all ten models. |
  | `cap_crs_policy_topic` | Reads the prebuilt `text` column so the 190 of 500 items with no summary stop rendering an empty `Summary:` heading. Topic 5 renamed to `Labor`. Codebook definitions added. |
  | `cap_party_platform_policy_topic` | Topic 5 renamed to `Labor`. Codebook definitions added. |
  | `halterman_keith_bfrs` | Removes the source header telling the model to write the bare label "with no other text", which contradicted the prompt's own JSON-output block. |
  | `halterman_keith_cmp` | Same header removal. |

- **Two manifest mechanisms.** `ground_truth.exclude_labels` drops gold classes
  that record coder uncertainty rather than a property of the text.
  `ground_truth.label_map` renames gold values at load time, so a label name can
  be corrected without regenerating a cleaned CSV from a source archive. CAP
  major topic 5 carried its pre-split name "Labor and Immigration" alongside a
  separate "Immigration" topic, giving the model two buckets for one thing.

- **`status: excluded`** in a task manifest holds a task out of the benchmark
  without deleting anything. Loading returns every manifest by default and the
  current release view opts in with `active_only=True`, rather than the reverse.
  That choice is deliberate: 27 files load tasks and most of them are frozen
  panels whose scope is fixed by a config or a published artifact. Making the
  exclusion the default broke 19 tests with errors like `frozen scope mismatch:
  observed 33 tasks/15925 items, expected 34/16425` and `category taxonomy must
  partition exactly 34 tasks`. The permissive default keeps those panels
  resolving to the task set they were built on. The cost is that a new consumer
  which forgets `active_only=True` will silently include a held-out task.

- **Constrained-decoding experiment.** `code/hive_vllm_benchmark.py` accepts
  `generation.structured_outputs: none`, and
  `experiments/schema_parity_20260918_{guided,plain}.yaml` are byte-identical
  apart from that key. The published run gave API models server-side JSON-schema
  enforcement and local Ollama models none, so the local-versus-API gap confounds
  model quality with harness parity. The two arms vary only constrained decoding,
  with model, GPU, prompt, items and seed fixed. Run 18 to 20 September 2026;
  see the 2026-10-19 entry for the results and data.

- **`osnabruegge_cross_domain_topic` human ceiling.** The replication capsule
  carries three independent validation coders on 250 rows. They match the
  published label only 61.6 / 65.2 / 65.2 percent of the time and agree with each
  other on 54.8 percent (Cohen's kappa 0.57-0.65). The archive has no speech,
  debate, date or speaker column, so the coders saw exactly what the model is
  shown. Model accuracy of 0.453 on this task should be read against a ceiling
  near 0.65, not against 1.0. The coder columns are now carried into
  `data/osnabruegge_cross_domain_topic.csv` and the build script records its
  source URL.

### Fixed

- **The frozen frontier panel read a mutable artifact.**
  `experiments/frontier_checkpoints_2026.yaml` pointed three API checkpoints
  (`claude_sonnet_4_6_api`, `gpt_5_5_api`, `deepseek_v4_pro_api`) at
  `output/summary.csv` with `result_status: full34_confirmed`. Rebuilding that
  file at 33 tasks broke their declared coverage. They now read
  `output/summary_legacy_all_labels.csv`, the preserved 34-task legacy-metric
  artifact they were built on, matching the `support_only=False` pin already in
  `code/build_frontier_2026.py`. The underlying fragility remains: a frozen panel
  should hold its own copy of its evidence rather than depend on a live release
  file, as the Hive checkpoints do.

- `output/summary.csv` was missing `gpu_hours_per_1000` for
  `qwen3.5:35b-a3b-q4_K_M` across all 34 tasks, although its manifest sets
  `compute_class: local`. The published file predated the manifest.

### Known issues

- **Duplicate items.** Several tasks sample the same text many times over:
  `mellon_bes_mii_2024` 56 percent of 500 items ("Open-ended response: Covid"
  appears 74 times), `haunss_papea_fgz_forms` 50 percent (single German words),
  `bestvater_kavanaugh_stance` 31 percent. Effective unique items are 222 and 249
  rather than 500. The paired bootstrap resamples by item, so repeated texts count
  as independent draws and the published confidence intervals are narrower than
  the effective sample supports. Documented, deliberately not yet fixed.
- `data/gilardi_relevance.csv` rows 242 and 1588 hold identical text with
  `gt_relevant` 1 and 0, against the entry rule in `TODO.md`.
- **Codebook depth is not comparable across tasks.** Prompt body length per label
  ranges from 24 characters (`haunss_papea_claims`, 28 labels) to 1,130
  (`halterman_keith_bfrs`, 12 labels). `plover_cameo_event` and
  `haunss_papea_claims` still give a bare list with no definitions; writing them
  requires the PLOVER and PAPEA codebooks, which are not in the repo.
- The CAP definitions added to the v2 prompts were written from the CAP
  major-topic scheme rather than transcribed from a downloaded copy of the master
  codebook, and should be checked against it before the v2 run is treated as
  final.
- Eleven tasks have no `code/build_*_task.py`, so their cleaned CSVs cannot be
  regenerated and their import cannot be verified.
- 175 `item_id` values are reused across different tasks, so any join over
  predictions must key on `(task, item_id)`.
- **The refresh configs pin `benchmark_commit: 3c7ad07`,** so
  `tests/test_refresh_backfills.py::test_actual_refresh_harmony_run_and_resume`
  fails against any newer HEAD with `benchmark checkout is ..., but the frozen
  config requires ...`. This is the pin working as designed: the refresh panels
  genuinely cannot be reproduced from current HEAD now that the task set and the
  metric have changed. Silencing it would defeat its purpose. It needs a decision
  -- re-pin the configs to a new commit and rebuild those panels, or declare the
  refresh track frozen against `3c7ad07`.

## 2026-06-13

- Added Qwen3.5 35B-A3B as a sixth local model, serial and 10-item batched across
  all 34 tasks, bringing the benchmark to ten models. Qwen3 30B-A3B is retained as
  a prior-generation reference. The batch parser was extended to accept
  newline-delimited JSON, which Qwen3.5 emits for batched prompts.

## 2026-06-06

- Email addresses embedded in dataset text were replaced with `[EMAIL]` across
  nine corpora. The published predictions predate this and were generated on the
  pre-redaction text, so the released corpora differ from the exact scored inputs
  for a small number of items. Predictions were not regenerated.

## 2026-05-20

- Report assets rebuilt. The two CAP task manifests had their `source:` citation
  strings corrected; data, labels and prompts were unchanged, so no rerun was
  required.

## 2026-05-18

- First public release: 34 tasks, 10 models (6 local Ollama, 4 commercial API),
  340 task-model pairs, 164,250 serial classifications.
