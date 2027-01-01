# Relabeling pilot: do two published regressions hold with Claude labels?

Two papers rest regressions on labels that a language model gave to texts. This
pilot labels the same texts again with Claude, using the authors' prompts, and
reruns the regressions. It is separate from the benchmark: no task, score or
released table changes.

| | Tweets | Speeches |
|---|---|---|
| Paper | t'Serstevens, Cerina and Peper (2025), [arXiv 2503.16193](https://arxiv.org/abs/2503.16193) | Yilmaz and Tokdemir (2026), *Journal of Conflict Resolution*, [doi 10.1177/00220027261495479](https://doi.org/10.1177/00220027261495479) |
| Authors' coder | GPT, Swedish prompt | fine-tuned GPT-4.1 nano |
| New coder | Claude Sonnet and Claude Haiku | Claude Sonnet |
| Texts labeled again | all 19,441 distinct tweets (25,129 rows) | random sample of 4,387 speeches, up to five per president and month |

## Results

Estimates with 95% intervals. "Published" is our rerun of the analysis with the
authors' labels.

**Tweets** (`tweets_h2_results.csv`)

| Quantity | Published | Sonnet | Haiku |
|---|---|---|---|
| Negative out-party / positive in-party tweets, rate ratio | 1.51 [1.45, 1.58] | 1.55 [1.49, 1.61] | 1.76 [1.69, 1.84] |
| Negative out-bloc / positive in-bloc tweets, rate ratio | 0.94 [0.90, 0.99] | 0.99 [0.95, 1.03] | 1.14 [1.09, 1.19] |
| Out-party x negative, log likes | 0.63 [0.54, 0.72] | 0.66 [0.56, 0.76] | 0.60 [0.50, 0.69] |
| Out-party x negative, log retweets | -0.17 [-0.26, -0.09] | -0.03 [-0.11, 0.06] | 0.01 [-0.07, 0.10] |
| Out-bloc x negative, log likes | 0.73 [0.63, 0.83] | 0.74 [0.64, 0.85] | 0.61 [0.51, 0.72] |
| Out-bloc x negative, log retweets | -0.15 [-0.24, -0.06] | -0.03 [-0.12, 0.07] | 0.02 [-0.07, 0.11] |

- The party ratio stays above 1 and the extra likes for negative out-party tweets
  stay positive with both models.
- The negative out-party and out-bloc terms for retweets do not hold: the
  estimates are near zero and every interval includes zero.
- The published bloc ratio is below 1. With Sonnet its interval includes 1, and
  with Haiku it is above 1.
- On the authors' 500 hand-coded tweets, the share of matching labels is 0.70 for
  the published labels, 0.78 for Sonnet and 0.76 for Haiku.

**Speeches** (`speeches_results.csv`, models with the paper's controls, n = 812 or 813 months)

| Finding | Published | Authors' ratings, sampled speeches | Sonnet, sampled speeches | Sonnet, projected to all speeches |
|---|---|---|---|---|
| Inflation raises foreign policy salience | 0.25 [0.11, 0.39] | 0.16 [-0.04, 0.35] | 0.10 [-0.05, 0.25] | 0.19 [0.05, 0.34] |
| Salience predicts more conflicts | 0.18 [0.00, 0.36] | 0.10 [-0.02, 0.23] | 0.20 [0.02, 0.37] | 0.19 [0.01, 0.38] |

- Both findings keep their sign. On the sampled speeches alone the inflation
  estimate is not distinguishable from zero, with the authors' ratings or with
  Sonnet's. It is with the projection, which adds the monthly Sonnet-minus-authors
  difference on the sampled speeches to the authors' monthly score over all speeches.
- The coders' inflation estimates on the same speeches differ by -0.06
  [-0.19, 0.08], so the data do not show that the coder matters here.
- Without controls, neither the published (0.02) nor the projected (0.07)
  inflation estimate is distinguishable from zero.

## Limits

- The two papers were picked by hand, not sampled. They say nothing about how often
  published results change with another coder.
- Claude read batches of texts from files; the authors sent one text per call. The
  comparison therefore changes the model and the procedure together. The
  exact Claude model versions are not recorded in these files.
- The authors of the speech paper fine-tuned their model. A prompted model is a
  different procedure.
- Speeches were sampled, and sampling alone lowers the inflation estimate from 0.25
  to 0.16 with the authors' own ratings. The projection is unbiased when salience
  is the outcome. When salience is the predictor, sampling noise still attenuates it.
- Texts were found for 26,446 of the paper's 28,063 speeches through 2019 (94%;
  `speech_coverage_by_year.csv`). The lowest years are 1977 and 2018 (79%). The
  1,223 speeches of 2020 were left out.
- Speeches from 1945 to 1991 come from scanned books. Some texts contain page
  headers, footnotes, a guest's reply, or mixed columns.
- The tweet regressions use `lme4` where the authors used Stan with vague priors.
  The published estimates are reproduced to within 0.01.

## Files

- `codings/tweets/*.csv`: label per tweet. `id` is the first 20 characters of the
  SHA-256 hash of the tweet text. No tweet text is included.
- `codings/speeches/sonnet.csv`: rating (1 to 5) per speech. `id` is the link that
  the paper's list of speeches uses. No speech text is included.
- `speeches_system.txt`: the rating prompt, transcribed from the paper's Figure 1.
  The tweet prompt is read from the authors' notebook by `01_build_tweet_items.py`.

## Rerun

Run from this folder. Python needs pandas and openpyxl; R needs lme4, digest,
data.table and readxl.

**Tweets, estimates from the released labels.** Uses the authors' public repository
(MIT license); checked at commit `6c17cbe`.

```bash
git clone https://github.com/ftserstevens/Sweden sweden
Rscript 03_estimate_h2.R sweden/data/tweets_merge3dwscore.rds \
  sweden/TweetSentiment/translated.csv codings/tweets tweets_h2_results.csv
```

**Speeches, estimates from the released labels.** Needs two files from the paper's
replication archive, which are not included here: the monthly data and the list of
speeches with the authors' ratings.

```bash
Rscript 12_estimate_speeches.R replication_data.csv speeches.xlsx \
  speeches_results.csv codings/speeches/sonnet.csv
```

**Label again.** `08_agent_batches.py make` writes blinded batch files. Give each
file to a model with the system prompt, save its answers as described in the script,
and run `08_agent_batches.py collect`.

- Tweets: `01_build_tweet_items.py` writes the input for `08`.
- Speeches: `04` collects the 1991 to 2019 texts from govinfo.gov, `05` downloads
  the scanned volumes, `06` and `07` match both to the paper's list, `10` fills
  gaps from PDFs, `09` combines the texts, and `11` draws the sample. Each script
  states its arguments at the top. `05` needs a list of volumes and file sizes
  (`sizes.txt`), which is not included. The downloads are about 53 GB.
