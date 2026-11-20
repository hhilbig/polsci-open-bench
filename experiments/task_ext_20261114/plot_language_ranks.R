# Slope chart: each model's rank on all 46 tasks vs on the 10 tasks that are
# not English only (release tasks46_20261119). Reads the subgroup results from
# experiments/task_ext_20261114/subgroup_analysis.py and the page labels from
# the figure manifest. Run from the repository root:
#   Rscript experiments/task_ext_20261114/plot_language_ranks.R
set.seed(20261120)
library(dplyr)
library(ggplot2)
library(jsonlite)

root <- "output/sidecar/release_20261119_tasks46"
out <- file.path(root, "robustness", "subgroups")
splits <- read.csv(file.path(out, "task_splits.csv"))
manifest <- fromJSON(file.path(root, "preview", "llm-benchmark", "figures", "figure-data.json"))
labels <- setNames(manifest$models$label, manifest$models$model)
kind <- setNames(manifest$models$kind, manifest$models$model)

CLARA_BLUE <- "#2f6f9f"
CLARA_GREY <- "grey55"
highlight <- c("gemma4_31b_it_qat_w4a16", "claude-haiku-5.5", "gpt-6.1-sol", "claude-opus-5.5", "gemini-4-argon")

d <- splits |>
  filter(split == "language", group == "Not English only") |>
  transmute(model, all = rank_overall, sub = rank_in_group) |>
  mutate(label = labels[model], open = kind[model] != "API",
         focus = model %in% highlight,
         colour = case_when(!focus ~ "grey85", open ~ CLARA_BLUE, TRUE ~ "grey25"))
stopifnot(nrow(d) == 25, !anyNA(d$label))

long <- bind_rows(transmute(d, model, x = 1, rank = all, colour, focus),
                  transmute(d, model, x = 2, rank = sub, colour, focus))

p <- ggplot(long, aes(x, rank, group = model)) +
  geom_line(data = filter(long, !focus), colour = "grey85", linewidth = 0.5) +
  geom_point(data = filter(long, !focus), colour = "grey80", size = 1.4) +
  geom_line(data = filter(long, focus), aes(colour = colour), linewidth = 1) +
  geom_point(data = filter(long, focus), aes(colour = colour), size = 2.2) +
  geom_text(data = filter(d, focus), aes(x = 0.96, y = all, label = sprintf("%s  %d", label, all), colour = colour),
            inherit.aes = FALSE, hjust = 1, size = 3.3) +
  geom_text(data = filter(d, focus), aes(x = 2.04, y = sub, label = sprintf("%d  %s", sub, label), colour = colour),
            inherit.aes = FALSE, hjust = 0, size = 3.3) +
  scale_colour_identity() +
  scale_y_reverse(breaks = NULL) +
  scale_x_continuous(breaks = c(1, 2), labels = c("All 46 tasks", "10 tasks not only in English"),
                     limits = c(0.35, 2.65), position = "top") +
  labs(x = NULL, y = NULL, caption = "Rank by mean F1 among 25 models. Grey lines are the other 20 models. hannohilbig.com/llm-benchmark") +
  theme_minimal(base_size = 12) +
  theme(panel.grid = element_blank(), axis.text.x.top = element_text(face = "bold", colour = "black"),
        plot.margin = margin(8, 8, 8, 8), plot.caption = element_text(colour = "grey40", size = 9, hjust = 0))

ggsave(file.path(out, "fig-language-ranks.png"), p, width = 7, height = 5.5, dpi = 200, bg = "white")
ggsave(file.path(out, "fig-language-ranks.pdf"), p, width = 7, height = 5.5)
