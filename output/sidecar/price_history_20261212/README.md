# Price of a fixed quality level, July 2024 to October 2026 (2026-12-12)

For each date, this takes the API models that were already available and finds the cheapest one
whose mean F1 on the 46 tasks of release tasks46 reaches a threshold. It covers 34 models: the 12
API models of the release and 22 older models run on the same 4,298 texts on 2026-12-12. Cost is
dollars per 1,000 texts at today's standard (non-batch) prices.

**Finding.** The quality of the August 2024 flagship now costs about one thirtieth of what it did.
GPT-4o (August 2024) has a mean F1 of 0.673 at $2.33 per 1,000 texts; GPT-6 Luna (September 2026)
has 0.671 at $0.07. Quality at the top moved little over the same period: the best model went from
0.673 to 0.703 (Gemini 4 Argon).

| Mean F1 of at least | First model to reach it | Cheapest by October 2026 | Decline |
|---|---|---|---|
| 0.65 | GPT-4o, Aug 2024, $2.33 | DeepSeek V4.1 Flash, $0.04 | 56-fold (6.3-fold per year) |
| 0.67 | GPT-4o, Aug 2024, $2.33 | GPT-6 Luna, $0.07 | 33-fold (5.1-fold per year) |
| 0.68 | GPT-4.1, Apr 2025, $2.06 | GLM-5.3, $0.56 | 3.7-fold (2.6-fold per year) |

Under $0.30 per 1,000 texts, the best available mean F1 rose from 0.632 (GPT-4o mini, July 2024)
to 0.667 (DeepSeek V3, March 2025) and 0.673 (GLM-4.6, September 2025), and has not risen since.
For the main page this means the price decline is large for the quality level of 2024 and small
for the top of the ranking.

**Limits.**
- The lines are upper bounds on the price at each past date. Only models that OpenRouter still
  serves could be run. Gemini 1.5 Flash, Gemini 2.0 Flash, Gemini 2.5 Flash and all Claude 3 models
  are no longer listed. If one of them reached 0.65, the first step would be earlier or lower. The
  small models of 2024 and early 2025 that were run all fall short of 0.65: GPT-4o mini 0.632,
  Llama 3.3 70B 0.632, Qwen 2.5 72B 0.624, DeepSeek V3 (December 2024) 0.620, Mistral Small 3 0.610.
- The "any price" series in the lower panel is a lower bound between 2024 and mid-2026: older
  flagship models other than GPT-4o, GPT-4.1 and GPT-5 were not run.
- Prices are what the runs cost in November and December 2026, not the prices at each model's
  release. For the open-weight models (DeepSeek, GLM, Llama, Qwen, Mistral) this is the price of
  the third-party host used, at 4- or 8-bit quantization; GLM-4.6 ran on DeepInfra's discounted
  flex tier, the only host that accepted the strict answer format.
- Billed cost includes prompt-cache discounts where the host applies them. Gemini 3 Flash ran
  through a batch endpoint; its standard cost is twice the billed amount.
- GPT-5 ran with minimal reasoning, GPT-5.4 mini and nano, Claude Haiku 4.5 and the newer DeepSeek
  models with reasoning off. Higher reasoning settings would cost more and may score higher.
- GPT-5, GPT-5 mini, GPT-5 nano and GPT-4.1 nano are served only by Azure on OpenRouter. Azure's
  content filter refused 30 of 4,298 texts (0.7%) for each; these count as wrong.
- Dates are the day each model id was listed on OpenRouter (`created` in
  `https://openrouter.ai/api/v1/models`, read 2026-12-12), not checked against announcements.
- No uncertainty intervals. Differences of 0.01 in mean F1 between neighbouring models decide
  which model clears a threshold; GPT-5 (0.6729), GLM-4.6 (0.6728) and GPT-4o (0.6725) clear 0.67
  by less than 0.003.

**Checks added 2026-12-18.**
- Paired item-bootstrap differences against GPT-4o (`pairs_vs_gpt4o.csv`): the models on the
  GPT-4o-level price line (`gpt4o_level_price.csv`: at most 0.01 below GPT-4o; DeepSeek V3 March
  2025, GLM-4.6, GPT-6 Luna) all have intervals that include zero. Only Gemini 4 Argon, Claude Opus
  5.5 and GLM-5.3 are above GPT-4o with an interval that excludes zero.
- Launch list prices (`launch_prices.csv`): GPT-4o, GPT-4.1 and GPT-5 cost about the same at their
  launch list price as in the run. GLM-4.6 cost $0.62 per 1,000 texts at Z.ai's launch price against
  $0.20 on the host used. The DeepSeek launch price is from an aggregator only and is unverified.
- Gemini 2.0 Flash and 1.5 Flash cannot be run: neither OpenRouter nor Google's API lists them
  (checked 2026-12-18). Google's API still serves Gemini 2.5 Flash and 2.5 Pro; not run.
- Drafts for a subpage and an X thread are in `post_review/` (page text and thread both 100% human
  on Pangram, 2026-12-18). Nothing is published.

**Six more models, 2026-12-18 (28 run models in total).** Added because they were cheap enough
to move the price line: Gemma 4 31B, Gemma 3 27B, Qwen3 235B, GPT-OSS 120B, Gemma 4 26B, GLM-5.3 Flash.
- GLM-5.3 Flash (August 2026) has a mean F1 of 0.703 at $0.05 per 1,000 texts. It is now the last
  step of the 0.67, 0.68 and GPT-4o-level lines: $2.33 to $0.05, 45-fold. It is above GPT-4o with an
  interval that excludes zero (+0.030, 0.005 to 0.051).
- It ran on the cheapest listed host (Wafer, 4-bit) with low reasoning, which this host does not
  let me switch off. At its maker's price it would cost about $0.18; the cheapest model at GPT-4o's
  level is then GPT-6 Luna at $0.07 (33-fold).
- Gemma 4 31B scores 0.688 at $0.20 (0.694 in the release, run on Hive with a different 4-bit
  version). Gemma 4 26B scores 0.653 at $0.02 and Qwen3 235B 0.651 at $0.10; both enter the 0.65
  line only. GPT-OSS 120B (0.626) and Gemma 3 27B (0.606) are below GPT-4o.
- The earlier sentence that nothing under $0.30 beat GLM-4.6 after September 2025 no longer holds.
- The earlier sections of this README give the 22-model numbers; `summary.csv`, `frontier.csv`,
  `gpt4o_level_price.csv` and the figures are current.
- Decision 2026-12-18 (Hanno): use GPT-6 Luna as the endpoint, given the low price of GLM-5.3
  Flash on its host. The price lines now leave out the two models run on the cheapest listed host
  (GLM-5.3 Flash on Wafer, Gemma 4 26B on Chutes); `DISCOUNT_HOST` in `code/analyze_price_history.py`.
  Both stay in `models_all.csv` and `scores.csv`. Headline: $2.33 to $0.07, 97% or 33-fold.
- No subpage; the output is a two-post X thread (`post_review/x_post.txt`, Pangram 100% human).
- The OpenRouter balance ran out mid-run; the runs resumed after a top-up, no answers were lost.
- Total billed: $47.82 of the $50 cap.

**Cost.** $45.70 billed through OpenRouter for the 22 models, pilot included (cap $50).

**Files.** `scores.csv` (22 older models: mean F1, failures, tokens, billed cost, host),
`models_all.csv` (34 models with date, mean F1, standard cost), `frontier.csv`, `summary.csv`,
`best_quality.csv`, `fig-price-history.pdf` / `.png`; one folder per model with the raw calls and
predictions. Built by `code/price_history_api.py` (runs), `code/score_price_history.py` (release
scorer; asserts that rescoring GPT-6 Luna reproduces the release mean F1),
`code/analyze_price_history.py` and `code/plot_price_history.R`. The five-month version from the
release models alone is in `output/sidecar/price_over_time_20261212/`.
