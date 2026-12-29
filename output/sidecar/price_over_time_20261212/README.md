# Price of a fixed quality level over time (2026-12-12)

For each date, this takes the API models of release tasks46 that were already available and
finds the cheapest one whose mean F1 on the 46 tasks reaches a threshold. Cost is dollars per
1,000 texts.

**Finding.** Reaching a mean F1 of 0.65 became about 7 times cheaper in five months: $0.29 per
1,000 texts with Gemini 3.1 Flash-Lite (May 7, 2026) against $0.04 with DeepSeek V4.1 Flash
(October 17), at standard prices; at batch prices the decline is 4-fold ($0.14 to $0.04 with
GPT-6 Luna, September 22). Reaching 0.68 became about 5 times cheaper in seven weeks ($2.74 with
Claude Sonnet 5 on June 30, $0.56 with GLM-5.3 on August 18; same ratio at batch prices). Reaching
0.70 did not get cheaper: only Claude Opus 5.5 (September 22, $2.66) and Gemini 4 Argon (October
13, $2.69) reach it. For the main page this means the price decline is at the cheap end, and the
top of the ranking costs about what it did in September.

**Limits.**
- The release has 12 API models, one or two current models per maker, all listed between May
  and October 2026. The series therefore covers five months and each line has one to three steps.
  Models that were cheapest at some earlier date but are not in the release are missing.
- Prices are what the November 2026 release runs cost (current list prices), not the prices at
  each model's release. No historical prices are on file.
- Dates are the day each model id was listed on OpenRouter (`created` in
  `https://openrouter.ai/api/v1/models`, read 2026-12-12; `api_release_dates.csv`). None of the
  12 dates was checked against the maker's announcement.
- DeepSeek V4.1 Flash was run without a batch endpoint, so it has the same cost in both series.
  OpenRouter lists a batch endpoint for it now; it was not used in the release.

**Files.** `models.csv` (12 models: date, mean F1, standard and batch cost), `frontier.csv`
(dates at which the cheapest qualifying model changes), `summary.csv` (first and last price and
the ratio), `fig-price-over-time.pdf` / `.png`. Built by `code/analyze_price_over_time.py` and
`code/plot_price_over_time.R`. The Python script asserts that mean F1 and billed cost match
`release_20261119_tasks46/models.csv`.
