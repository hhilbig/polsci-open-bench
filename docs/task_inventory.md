# Task Inventory

This file is generated from task manifests. Regenerate it after adding, removing, or changing a task:

```bash
python3 code/task_inventory.py --write
```

## Counts

| Category | Directory | Count | Meaning |
| --- | --- | --- | --- |
| Current release | `tasks_ext_v2_20261114/` | 46 | Tasks scored in `output/sidecar/release_20261119_tasks46/`. |
| Earlier releases | `tasks/` | 34 | Manifests of the first release; one task is held out since 2026-09-18. |

## Current Release: Task Families

| Family | Tasks |
| --- | --- |
| Causal relation detection | 1 |
| Event coding | 4 |
| Framing | 1 |
| Ideological position | 3 |
| Moral appeals | 1 |
| Policy-topic coding | 9 |
| Propaganda / Manipulation | 1 |
| Relevance / Incivility | 6 |
| Responsiveness / Evasion | 1 |
| Rhetoric / Discourse Function | 1 |
| Rhetoric / Nostalgia | 1 |
| Rhetoric / Populism | 4 |
| Sentiment / Stance / Tone | 13 |

## Current Release: Tasks

The files in `tasks_ext_v2_20261114/` are links to the manifests below.

| Task | Family | Labels | Manifest |
| --- | --- | --- | --- |
| `ballard_incivility` | Relevance / Incivility | binary | `tasks_v2/ballard_incivility.yaml` |
| `gilardi_stance` | Sentiment / Stance / Tone | 3 labels | `tasks_v2/gilardi_stance.yaml` |
| `ornstein_scotus_sentiment` | Sentiment / Stance / Tone | 3 labels | `tasks_v2/ornstein_scotus_sentiment.yaml` |
| `wesleyan_creative_ads_2022` | Sentiment / Stance / Tone | 3 labels | `tasks_v2/wesleyan_creative_ads_2022.yaml` |
| `halterman_keith_bfrs` | Event coding | 12 labels | `tasks_v2/halterman_keith_bfrs.yaml` |
| `halterman_keith_cmp` | Policy-topic coding | 7 labels | `tasks_v2/halterman_keith_cmp.yaml` |
| `mellon_bes_mii_2024` | Policy-topic coding | 49 labels | `tasks_v2/mellon_bes_mii_2024.yaml` |
| `rheault_line_of_fire_incivility` | Relevance / Incivility | binary | `tasks_v2/rheault_line_of_fire_incivility.yaml` |
| `douglass_icbe_sentence_event_type` | Event coding | 5 labels | `tasks_v2/douglass_icbe_sentence_event_type.yaml` |
| `muller_fujimura_campaign_policy_area` | Policy-topic coding | 12 labels | `tasks_v2/muller_fujimura_campaign_policy_area.yaml` |
| `theocharis_dynamics_incivility` | Relevance / Incivility | binary | `tasks_v2/theocharis_dynamics_incivility.yaml` |
| `toxicity_protests_es` | Relevance / Incivility | binary | `tasks_v2/toxicity_protests_es.yaml` |
| `brandt_gtd_attack_type` | Event coding | 9 labels | `tasks_v2/brandt_gtd_attack_type.yaml` |
| `twitcivility_impoliteness` | Relevance / Incivility | binary | `tasks_v2/twitcivility_impoliteness.yaml` |
| `bestvater_wm_stance` | Sentiment / Stance / Tone | binary | `tasks_v2/bestvater_wm_stance.yaml` |
| `erlich_ati_topics` | Policy-topic coding | 6 binary labels | `tasks_v2/erlich_ati_topics.yaml` |
| `plover_cameo_event` | Event coding | 18 labels | `tasks_v2/plover_cameo_event.yaml` |
| `burnham_trump_stance` | Sentiment / Stance / Tone | 3 labels | `tasks_v2/burnham_trump_stance.yaml` |
| `burnham_covid_threat_minimization` | Sentiment / Stance / Tone | binary | `tasks_v2/burnham_covid_threat_minimization.yaml` |
| `dicocco_manifesto_populism` | Rhetoric / Populism | binary | `tasks_v2/dicocco_manifesto_populism.yaml` |
| `bestvater_kavanaugh_stance` | Sentiment / Stance / Tone | binary | `tasks_v2/bestvater_kavanaugh_stance.yaml` |
| `politicause_causal_relation` | Causal relation detection | binary | `tasks_v2/politicause_causal_relation.yaml` |
| `cap_party_platform_policy_topic` | Policy-topic coding | 21 labels | `tasks_v2/cap_party_platform_policy_topic.yaml` |
| `cap_crs_policy_topic` | Policy-topic coding | 21 labels | `tasks_v2/cap_crs_policy_topic.yaml` |
| `yan_bernhard_offensive` | Sentiment / Stance / Tone | binary | `tasks_ext/yan_bernhard_offensive.yaml` |
| `benoit_manifesto_economic_position` | Ideological position | 5 labels | `tasks_ext/benoit_manifesto_economic_position.yaml` |
| `benoit_manifesto_social_position` | Ideological position | 5 labels | `tasks_ext/benoit_manifesto_social_position.yaml` |
| `lemens_gallego_tweet_position3` | Ideological position | 3 labels | `tasks_ext/lemens_gallego_tweet_position3.yaml` |
| `gpd_speech_populism` | Rhetoric / Populism | 3 labels | `tasks_ext/gpd_speech_populism.yaml` |
| `scdb_opinion_issue_area` | Policy-topic coding | 12 labels | `tasks_ext/scdb_opinion_issue_area.yaml` |
| `kiesel_hyperpartisan_article` | Sentiment / Stance / Tone | binary | `tasks_ext/kiesel_hyperpartisan_article.yaml` |
| `cap_executive_order_policy_topic` | Policy-topic coding | 21 labels | `tasks_ext/cap_executive_order_policy_topic.yaml` |
| `rivlin_angert_pdd_delegitimization` | Relevance / Incivility | binary | `tasks_ext/rivlin_angert_pdd_delegitimization.yaml` |
| `parlasent_en_sentiment` | Sentiment / Stance / Tone | 3 labels | `tasks_ext/parlasent_en_sentiment.yaml` |
| `benson_tucker_unsc_government_stance` | Sentiment / Stance / Tone | 4 labels | `tasks_ext/benson_tucker_unsc_government_stance.yaml` |
| `arslan_claimbuster_checkworthy` | Rhetoric / Discourse Function | 3 labels | `tasks_ext/arslan_claimbuster_checkworthy.yaml` |
| `horak_czech_propaganda` | Propaganda / Manipulation | 5 binary labels | `tasks_ext/horak_czech_propaganda.yaml` |
| `erhard_popbert_populism` | Rhetoric / Populism | 4 binary labels | `tasks_ext/erhard_popbert_populism.yaml` |
| `heseltine_politician_tweet_tone` | Sentiment / Stance / Tone | 3 labels | `tasks_ext/heseltine_politician_tweet_tone.yaml` |
| `chalkidis_trump_populism` | Rhetoric / Populism | 4 labels | `tasks_ext/chalkidis_trump_populism.yaml` |
| `thomas_qevasion_clarity` | Responsiveness / Evasion | 3 labels | `tasks_ext/thomas_qevasion_clarity.yaml` |
| `bevan_uk_pmqs_policy_topic` | Policy-topic coding | 21 labels | `tasks_ext/bevan_uk_pmqs_policy_topic.yaml` |
| `liu_gvfc_frame` | Framing | 9 labels | `tasks_ext/liu_gvfc_frame.yaml` |
| `muller_proksch_polnos_nostalgia` | Rhetoric / Nostalgia | binary | `tasks_ext/muller_proksch_polnos_nostalgia.yaml` |
| `trager_mfrc_political_moral` | Moral appeals | 5 binary labels | `tasks_ext/trager_mfrc_political_moral.yaml` |
| `mets_estonian_immigration_stance` | Sentiment / Stance / Tone | 3 labels | `tasks_ext/mets_estonian_immigration_stance.yaml` |

## Earlier Releases: Task Families

These are source/task-manifest families of the tasks in `tasks/`. The report also groups tasks into five broader annotation types for figures and appendix tables.

| Family | Tasks |
| --- | --- |
| Causal relation detection | 1 |
| Event coding | 8 |
| Hypothesis-conditioned classification | 1 |
| Policy-topic coding | 7 |
| Relevance / Incivility | 7 |
| Rhetoric / Discourse Function | 1 |
| Rhetoric / Populism | 1 |
| Sentiment / Stance / Tone | 8 |

## First Release: Output Coverage

`output/predictions_batched.csv` contains the raw prompt-batched runs. `output/summary_batched.csv` also includes copied `batch_size == 1` serial baselines for comparison, so its model and cell counts are larger than the raw batched file. `output/summary_batched_local_b10.csv` is the report-ready local 10-item comparison view.

| Artifact | Path | Tasks | Models | Cells | Rows | Batch sizes |
| --- | --- | --- | --- | --- | --- | --- |
| Serial predictions | `output/predictions.csv` | 34 | 10 | 340 | 164,250 |  |
| Serial summary | `output/summary.csv` | 33 | 10 | 330 | 330 |  |
| Prompt-batched predictions | `output/predictions_batched.csv` | 34 | 8 | 268 | 130,550 | 10, 20 |
| Prompt-batched summary | `output/summary_batched.csv` | 33 | 10 | 588 | 588 | 1, 10, 20 |
| Local 10-item comparison summary | `output/summary_batched_local_b10.csv` | 34 | 10 | 544 | 544 | 1, 10 |

## Earlier Releases: Tasks

| Task | Family | Labels | Manifest |
| --- | --- | --- | --- |
| `gilardi_relevance` | Relevance / Incivility | binary | `tasks/gilardi_relevance.yaml` |
| `ballard_incivility` | Relevance / Incivility | binary | `tasks/ballard_incivility.yaml` |
| `gilardi_stance` | Sentiment / Stance / Tone | 3 labels | `tasks/gilardi_stance.yaml` |
| `chae_semeval_stance` | Sentiment / Stance / Tone | 3 labels | `tasks/chae_semeval_stance.yaml` |
| `ornstein_scotus_sentiment` | Sentiment / Stance / Tone | 3 labels | `tasks/ornstein_scotus_sentiment.yaml` |
| `wesleyan_creative_ads_2022` | Sentiment / Stance / Tone | 3 labels | `tasks/wesleyan_creative_ads_2022.yaml` |
| `halterman_ccc_protest` | Event coding | 4 labels | `tasks/halterman_ccc_protest.yaml` |
| `halterman_keith_bfrs` | Event coding | 12 labels | `tasks/halterman_keith_bfrs.yaml` |
| `halterman_keith_cmp` | Policy-topic coding | 7 labels | `tasks/halterman_keith_cmp.yaml` |
| `mellon_bes_mii_2024` | Policy-topic coding | 50 labels | `tasks/mellon_bes_mii_2024.yaml` |
| `osnabruegge_cross_domain_topic` | Policy-topic coding | 8 labels | `tasks/osnabruegge_cross_domain_topic.yaml` |
| `rheault_line_of_fire_incivility` | Relevance / Incivility | binary | `tasks/rheault_line_of_fire_incivility.yaml` |
| `haunss_papea_fgz_forms` | Event coding | 7 labels | `tasks/haunss_papea_fgz_forms.yaml` |
| `brandt_political_relevance` | Relevance / Incivility | binary | `tasks/brandt_political_relevance.yaml` |
| `douglass_icbe_sentence_event_type` | Event coding | 5 labels | `tasks/douglass_icbe_sentence_event_type.yaml` |
| `muller_fujimura_campaign_policy_area` | Policy-topic coding | 12 labels | `tasks/muller_fujimura_campaign_policy_area.yaml` |
| `burnham_polnli_entailment` | Hypothesis-conditioned classification | binary | `tasks/burnham_polnli_entailment.yaml` |
| `theocharis_dynamics_incivility` | Relevance / Incivility | binary | `tasks/theocharis_dynamics_incivility.yaml` |
| `toxicity_protests_es` | Relevance / Incivility | binary | `tasks/toxicity_protests_es.yaml` |
| `brandt_gtd_attack_type` | Event coding | 9 labels | `tasks/brandt_gtd_attack_type.yaml` |
| `haunss_papea_claims` | Event coding | 28 labels | `tasks/haunss_papea_claims.yaml` |
| `twitcivility_impoliteness` | Relevance / Incivility | binary | `tasks/twitcivility_impoliteness.yaml` |
| `bestvater_wm_stance` | Sentiment / Stance / Tone | binary | `tasks/bestvater_wm_stance.yaml` |
| `erlich_ati_topics` | Policy-topic coding | 7 binary labels | `tasks/erlich_ati_topics.yaml` |
| `plover_cameo_event` | Event coding | 18 labels | `tasks/plover_cameo_event.yaml` |
| `burnham_polnli_event_entailment` | Event coding | binary | `tasks/burnham_polnli_event_entailment.yaml` |
| `burnham_trump_stance` | Sentiment / Stance / Tone | 3 labels | `tasks/burnham_trump_stance.yaml` |
| `burnham_covid_threat_minimization` | Sentiment / Stance / Tone | binary | `tasks/burnham_covid_threat_minimization.yaml` |
| `dicocco_manifesto_populism` | Rhetoric / Populism | binary | `tasks/dicocco_manifesto_populism.yaml` |
| `bestvater_kavanaugh_stance` | Sentiment / Stance / Tone | binary | `tasks/bestvater_kavanaugh_stance.yaml` |
| `politicause_causal_relation` | Causal relation detection | binary | `tasks/politicause_causal_relation.yaml` |
| `cap_party_platform_policy_topic` | Policy-topic coding | 21 labels | `tasks/cap_party_platform_policy_topic.yaml` |
| `cap_crs_policy_topic` | Policy-topic coding | 21 labels | `tasks/cap_crs_policy_topic.yaml` |
| `agoraspeech_criticism_agenda` | Rhetoric / Discourse Function | 2 labels | `tasks/agoraspeech_criticism_agenda.yaml` |
