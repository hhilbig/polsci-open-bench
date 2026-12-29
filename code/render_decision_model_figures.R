# Figures for the decision-model report, in the benchmark page's CLARA style.
# Input: the CSVs that report_decision_models.py writes to
# output/sidecar/decision_models_20261211/report. Run from the repository root:
#   Rscript code/render_decision_model_figures.R
suppressPackageStartupMessages({
  library(ggplot2); library(dplyr); library(tidyr); library(ggrepel); library(scales)
})
set.seed(20261211)

dir <- "output/sidecar/decision_models_20261211/report"
out <- file.path(dir, "figures"); dir.create(out, showWarnings = FALSE)

CLARA_BLUE <- "#2f6f9f"; CLARA_DARK <- "#1d4f77"; CLARA_GREY <- "grey55"; CLARA_GUIDE <- "grey85"
kind_colors <- c("Decision model" = CLARA_BLUE, "API model" = "grey35", "Open-weight model" = "grey70")

theme_clara <- function(base_size = 11) {
  theme_bw(base_size = base_size) +
    theme(panel.grid = element_blank(), strip.background = element_blank(),
          strip.text = element_text(color = "black", face = "bold", size = base_size - 1, hjust = 0),
          axis.ticks = element_blank(),
          legend.position = "none", plot.margin = margin(8, 14, 8, 8))
}
save_figure <- function(p, stem, width, height) {
  for (ext in c("svg", "pdf", "png")) ggsave(file.path(out, paste0(stem, ".", ext)), p,
                                             width = width, height = height, dpi = 300, bg = "white")
}

overall <- read.csv(file.path(dir, "overall.csv")) |>
  mutate(kind = recode(kind, Decision = "Decision model", API = "API model", open = "Open-weight model"))
stopifnot(nrow(overall) == 40, !any(c("kev-4b", "pplx-decider-v1.2") %in% overall$model))

# 1. Ranked dot plot of all 40 models on the common tasks.
# Open-weight models are left out to keep the figure readable; they are on the main page.
d <- overall |> filter(kind != "Open-weight model") |> arrange(mean_f1) |> mutate(name = factor(label, levels = label))
p <- ggplot(d, aes(mean_f1, name, color = kind)) +
  geom_point(size = 2.3) +
  geom_text(aes(x = 0.74, label = sprintf("%.3f", mean_f1)), hjust = 1, size = 2.9, color = "grey20") +
  scale_color_manual(values = kind_colors[1:2], name = NULL) +
  scale_x_continuous(breaks = seq(0.575, 0.725, 0.025)) +
  coord_cartesian(xlim = c(0.57, 0.74), clip = "off") +
  labs(x = "Mean F1", y = NULL) +
  theme_clara() + theme(legend.position = "top", legend.justification = "left")
save_figure(p, "fig-dm-mean-f1", 6.5, 0.2 * nrow(d) + 1.1)

# 2. Cost and performance for the API and decision models, at standard and at batch prices.
# Decision models and DeepSeek V4.1 Flash have no batch endpoint, so they cost the same in both panels.
prices <- c(cost_standard = "Standard prices", cost_batch = "Batch prices where available")
cd <- overall |> filter(!is.na(cost_standard)) |>
  pivot_longer(c(cost_standard, cost_batch), names_to = "basis", values_to = "cost") |>
  mutate(basis = factor(prices[basis], levels = prices))
# Only a few models are labelled, so the labels do not overlap; the caption names the rest.
# Fixed label positions (multiplier on cost, offset on F1, alignment), set by eye.
lab <- tibble::tribble(
  ~model, ~mx, ~dy, ~hj,
  "pplx-decider-v1.3", 1, 0.008, 0.5,
  "gpt-6-luna-decisions", 1.1, -0.004, 0,
  "gemini-4-argon", 0.9, 0.004, 1,
  "gpt-6-luna", 0.88, 0, 1,
  "claude-haiku-5.5", 0.88, 0, 1,
  "deepseek-v4.1-flash-1017", 0.9, 0.001, 1) |>
  inner_join(cd, by = "model", relationship = "one-to-many")
stopifnot(nrow(lab) == 12)
p <- ggplot(cd, aes(cost, mean_f1, color = kind)) +
  geom_point(size = 2.2) +
  geom_text(data = lab, aes(x = cost * mx, y = mean_f1 + dy, label = label, hjust = hj),
            size = 2.7, show.legend = FALSE) +
  facet_wrap(~basis) +
  scale_color_manual(values = kind_colors[1:2], name = NULL) +
  scale_x_log10(breaks = c(0.03, 0.1, 0.3, 1, 3), labels = c("$0.03", "$0.10", "$0.30", "$1", "$3"),
                expand = expansion(mult = c(0.25, 0.04))) +
  labs(x = "Cost per 1,000 texts", y = "Mean F1") +
  theme_clara() + theme(legend.position = "top", legend.justification = "left")
save_figure(p, "fig-dm-cost-f1", 9.5, 5)

# 3. Per-task gap against the number of labels in practice.
tg <- read.csv(file.path(dir, "task_gap.csv")) |>
  mutate(format = if_else(label_kind == "binary", "Yes or no", "Several labels"))
p <- ggplot(tg, aes(effective_labels, gap)) +
  geom_hline(yintercept = 0, color = CLARA_GUIDE) +
  geom_point(aes(shape = format), color = CLARA_DARK, size = 2.3, stroke = 0.8) +
  scale_shape_manual(values = c("Yes or no" = 1, "Several labels" = 16), name = NULL) +
  scale_x_log10(breaks = c(1, 2, 4, 8, 16)) +
  labs(x = "Labels in practice", y = "F1 gap to other models") +
  theme_clara() + theme(legend.position = "top", legend.justification = "left")
save_figure(p, "fig-dm-labels-gap", 6.5, 4.6)

# 4. Share of texts coded "yes" on the yes-or-no tasks, as dodged points.
yr <- read.csv(file.path(dir, "binary_yes_rates.csv")) |>
  mutate(name = factor(gsub("_", " ", task), levels = rev(gsub("_", " ", task)))) |>
  pivot_longer(c(gold_yes, generative_pred_yes, decision_pred_yes), names_to = "who", values_to = "share") |>
  mutate(who = factor(recode(who, gold_yes = "Human coders", generative_pred_yes = "Other models",
                             decision_pred_yes = "Decision models"),
                      levels = c("Decision models", "Other models", "Human coders")))
p <- ggplot(yr, aes(share, name, color = who)) +
  geom_point(size = 2.2, position = position_dodge(width = 0.6)) +
  scale_color_manual(values = c("Human coders" = "black", "Other models" = "grey60",
                                "Decision models" = CLARA_BLUE), name = NULL,
                     breaks = c("Human coders", "Other models", "Decision models")) +
  scale_x_continuous(labels = percent_format(accuracy = 1)) +
  labs(x = "Texts coded yes", y = NULL) +
  theme_clara() + theme(legend.position = "top", legend.justification = "left", legend.location = "plot")
save_figure(p, "fig-dm-yes-share", 6.5, 5.2)

# 5. Cost per unit of performance: cost per 1,000 texts divided by mean F1, at both price bases.
ce <- overall |> filter(!is.na(cost_standard)) |>
  mutate(per_f1_standard = cost_standard / mean_f1, per_f1_batch = cost_batch / mean_f1) |>
  arrange(desc(per_f1_standard)) |> mutate(name = factor(label, levels = label))
write.csv(ce |> select(model, label, kind, mean_f1, cost_standard, cost_batch, per_f1_standard, per_f1_batch),
          file.path(dir, "cost_per_f1.csv"), row.names = FALSE)
cl <- ce |> pivot_longer(c(per_f1_standard, per_f1_batch), names_to = "basis", values_to = "cost_per_f1") |>
  mutate(basis = factor(c(per_f1_standard = "Standard prices", per_f1_batch = "Batch prices where available")[basis],
                        levels = c("Standard prices", "Batch prices where available")))
p <- ggplot(cl, aes(cost_per_f1, name, color = kind)) +
  geom_point(size = 2.2) +
  geom_text(aes(label = sprintf("$%.3f", cost_per_f1)), nudge_x = 0.12, hjust = 0, size = 2.6, color = "grey30") +
  facet_wrap(~basis) +
  scale_color_manual(values = kind_colors[1:2], name = NULL) +
  scale_x_log10(breaks = c(0.03, 0.1, 0.3, 1, 3), labels = c("$0.03", "$0.10", "$0.30", "$1", "$3"),
                expand = expansion(mult = c(0.04, 0.22))) +
  labs(x = "Cost per 1,000 texts per unit of F1", y = NULL) +
  theme_clara() + theme(legend.position = "top", legend.justification = "left", legend.location = "plot")
save_figure(p, "fig-dm-cost-per-f1", 8.5, 0.2 * nrow(ce) + 1.2)
cat("figures written to", out, "\n")

# 6. Calibration: share of codes that are correct against the stated top probability, in ten bins.
# Bins with fewer than 30 questions are left out. Three models are highlighted; the others are grey.
hl <- c("pplx-decider-v1.3" = CLARA_BLUE, "gpt-6-luna-decisions" = "#b5651d", "solar-decide" = "#8c2d04")
lab_cal <- c("pplx-decider-v1.3" = "Perplexity Decider v1.3", "gpt-6-luna-decisions" = "GPT-6 Luna Decisions",
             "solar-decide" = "Solar Decide")
cb <- read.csv(file.path(dir, "calibration_bins.csv")) |> filter(n >= 30) |>
  mutate(group = if_else(model %in% names(hl), unname(lab_cal[model]), "Other decision models"))
p <- ggplot(cb, aes(stated, correct, group = model, color = group)) +
  geom_abline(slope = 1, intercept = 0, color = CLARA_GUIDE) +
  geom_line(data = filter(cb, group == "Other decision models"), linewidth = 0.4) +
  geom_line(data = filter(cb, group != "Other decision models"), linewidth = 0.9) +
  geom_point(data = filter(cb, group != "Other decision models"), size = 1.6) +
  scale_color_manual(values = c(setNames(unname(hl), unname(lab_cal[names(hl)])), "Other decision models" = "grey75"),
                     breaks = c(unname(lab_cal), "Other decision models"), name = NULL) +
  scale_x_continuous(labels = percent_format(accuracy = 1), limits = c(0.15, 1)) +
  scale_y_continuous(labels = percent_format(accuracy = 1), limits = c(0.15, 1)) +
  coord_equal() +
  guides(color = guide_legend(nrow = 2)) +
  labs(x = "Stated probability", y = "Codes correct") +
  theme_clara() + theme(legend.position = "top", legend.justification = "left", legend.location = "plot")
save_figure(p, "fig-dm-calibration", 6, 6.4)
