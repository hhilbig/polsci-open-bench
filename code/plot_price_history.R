# Figure: cheapest API model that reaches a given mean F1, July 2024 to November 2026,
# and the best mean F1 available at each date (CLARA style).
# Input: frontier.csv and best_quality.csv from code/analyze_price_history.py.
# Run from the repository root: Rscript code/plot_price_history.R
suppressPackageStartupMessages({
  library(ggplot2); library(dplyr); library(scales); library(patchwork)
})
set.seed(20261212)

dir <- "output/sidecar/price_history_20261212"
CLARA_DARK <- "#1d4f77"; CLARA_GREY <- "grey55"

labels <- c("gpt-4o-2024-08-06" = "GPT-4o", "gpt-4o-mini" = "GPT-4o mini", "gpt-4.1" = "GPT-4.1",
            "gpt-5" = "GPT-5", "deepseek-v3-0324" = "DeepSeek V3 (Mar 25)", "deepseek-v3.1" = "DeepSeek V3.1",
            "deepseek-v3.2" = "DeepSeek V3.2", "deepseek-v4-flash" = "DeepSeek V4 Flash",
            "deepseek-v4.1-flash-1017" = "DeepSeek V4.1 Flash", "glm-4.6" = "GLM-4.6", "glm-5.3" = "GLM-5.3",
            "gpt-6-luna" = "GPT-6 Luna", "claude-opus-5" = "Claude Opus 5", "claude-opus-5.5" = "Claude Opus 5.5",
            "gemini-4-argon" = "Gemini 4 Argon", "claude-haiku-4.5" = "Claude Haiku 4.5",
            "gemini-3-flash" = "Gemini 3 Flash", "qwen-2.5-72b" = "Qwen 2.5 72B",
            "llama-3.3-70b" = "Llama 3.3 70B", "mistral-small-3" = "Mistral Small 3", "gemini-3.1-flash-lite" = "Gemini 3.1 Flash-Lite",
            "gemma-4-31b" = "Gemma 4 31B", "gemma-4-26b" = "Gemma 4 26B", "qwen3-235b" = "Qwen3 235B",
            "glm-5.3-flash" = "GLM-5.3 Flash", "gemma-3-27b" = "Gemma 3 27B", "gpt-oss-120b" = "GPT-OSS 120B")

theme_clara <- theme_bw(base_size = 10) +
  theme(panel.grid = element_blank(), strip.background = element_blank(),
        strip.text = element_text(color = "black", face = "bold", size = 9.5, hjust = 0),
        axis.ticks = element_blank(), panel.border = element_rect(color = "grey80"),
        legend.position = "none", plot.margin = margin(6, 14, 6, 8))
x_scale <- function(end) scale_x_date(
  breaks = as.Date(c("2024-07-01", "2025-01-01", "2025-07-01", "2026-01-01", "2026-07-01")),
  date_labels = "%b\n%Y", limits = as.Date(c("2024-06-20", end)))

# Panel row 1: price of a fixed quality level.
f <- read.csv(file.path(dir, "frontier.csv")) |>
  mutate(date = as.Date(date), end_date = as.Date(end_date),
         panel = sprintf("Mean F1 of at least %.2f", threshold))
stopifnot(all(f$model %in% names(labels)))
ends <- f |> group_by(panel) |> slice_max(date, n = 1) |> ungroup() |> mutate(date = end_date)
lines <- bind_rows(f, ends) |> arrange(panel, date)
# The last step of each panel is labelled below and to the left so the label stays inside the panel.
lab <- f |> group_by(panel) |> mutate(last = date == max(date)) |> ungroup() |>
  mutate(text = sprintf("%s  $%.2f", labels[model], cost_per_1k),
         left = model %in% c("deepseek-v4-flash", "gemma-4-31b") & !last)

p1 <- ggplot(lines, aes(date, cost_per_1k)) +
  geom_step(linewidth = 0.55, color = CLARA_DARK) +
  geom_point(data = f, size = 1.7, color = CLARA_DARK) +
  geom_text(data = lab, aes(label = text, hjust = ifelse(last | left, 1, 0),
                            vjust = ifelse(last, 1.9, ifelse(left, 0.4, -0.7)),
                            x = date + ifelse(last, 10, ifelse(left, -12, 6))), size = 2.45, color = "grey20") +
  facet_wrap(~panel, nrow = 1) +
  scale_y_log10(breaks = c(0.01, 0.03, 0.1, 0.3, 1, 3), labels = label_dollar(accuracy = 0.01), limits = c(0.012, 5)) +
  x_scale("2026-12-10") +
  labs(x = NULL, y = "Cheapest qualifying model,\n$ per 1,000 texts (log scale)") +
  theme_clara

# Panel row 2: best mean F1 available at each date.
q <- read.csv(file.path(dir, "best_quality.csv")) |>
  mutate(date = as.Date(date), end_date = as.Date(end_date),
         series = factor(series, levels = unique(series)))
stopifnot(all(q$model %in% names(labels)))
qends <- q |> group_by(series) |> slice_max(date, n = 1) |> ungroup() |> mutate(date = end_date)
qlines <- bind_rows(q, qends) |> arrange(series, date)
# Models on both lines are labelled once, on the any-price line.
qlab <- q |> filter(!(series != "Any price" & model %in% c("gpt-4o-mini", "gemma-4-31b", "glm-5.3-flash"))) |>
  mutate(text = labels[model],
         pos = case_when(model == "gemini-4-argon" ~ "above", model == "claude-opus-5" ~ "below_left",
                         model %in% c("claude-opus-5.5", "glm-5.3") ~ "left",
                         series == "Any price" ~ "above_left", TRUE ~ "below_right"),
         hj = c(above = 0.5, below_left = 1, left = 1.12, above_left = 1, below_right = 0)[pos],
         vj = c(above = -1, below_left = 2.3, left = 0.4, above_left = -0.8, below_right = 1.8)[pos])
send <- qends |> mutate(text = sub(" per", "\nper", as.character(series)))

p2 <- ggplot(qlines, aes(date, mean_task_f1, color = series, group = series)) +
  geom_step(linewidth = 0.55) +
  geom_point(data = q, size = 1.7) +
  geom_text(data = qlab, aes(label = text, vjust = vj, hjust = hj),
            size = 2.45, color = "grey20") +
  geom_text(data = send, aes(label = text, vjust = ifelse(series == "Any price", -0.6, 1.2)), hjust = 0,
            nudge_x = 8, size = 2.6, lineheight = 0.9) +
  scale_color_manual(values = setNames(c(CLARA_DARK, CLARA_GREY), levels(q$series))) +
  scale_y_continuous(limits = c(0.62, 0.715), breaks = seq(0.62, 0.70, 0.02)) +
  x_scale("2027-02-20") +
  labs(x = "Date the model was listed on OpenRouter", y = "Best available model,\nmean F1 over 46 tasks") +
  theme_clara + theme(plot.margin = margin(6, 14, 6, 8))

p <- p1 / p2 + plot_layout(heights = c(1, 0.85))
# Post version: the three price panels only.
for (ext in c("pdf", "png")) ggsave(file.path(dir, paste0("fig-price-levels.", ext)),
                                    p1 + labs(x = "Date the model was listed on OpenRouter"),
                                    width = 10, height = 3.6, dpi = 400)
for (ext in c("pdf", "png")) ggsave(file.path(dir, paste0("fig-price-history.", ext)), p,
                                    width = 10, height = 6.4, dpi = 300, bg = "white")

# Single-panel figure for a post: price of GPT-4o-level quality (mean F1 at most 0.01 below GPT-4o's).
g <- read.csv(file.path(dir, "gpt4o_level_price.csv")) |>
  mutate(date = as.Date(date), end_date = as.Date(end_date))
stopifnot(all(g$model %in% names(labels)))
glabels <- c(labels, "gpt-4o-2024-08-06" = "GPT-4o (Aug 2024)", "deepseek-v3-0324" = "DeepSeek V3")
glines <- bind_rows(g, g |> slice_max(date, n = 1) |> mutate(date = end_date)) |> arrange(date)
glab <- g |> mutate(text = sprintf("%s\n$%.2f", glabels[model], cost_per_1k))
p3 <- ggplot(glines, aes(date, cost_per_1k)) +
  geom_step(linewidth = 0.7, color = CLARA_DARK) +
  geom_point(data = g, size = 2.2, color = CLARA_DARK) +
  geom_text(data = glab, aes(label = text), hjust = 0, vjust = -0.35, nudge_x = 8, size = 3.1,
            lineheight = 0.95, color = "grey20") +
  scale_y_log10(breaks = c(0.03, 0.1, 0.3, 1, 3), labels = label_dollar(accuracy = 0.01), limits = c(0.04, 6)) +
  scale_x_date(breaks = as.Date(c("2024-07-01", "2025-01-01", "2025-07-01", "2026-01-01", "2026-07-01")),
               date_labels = "%b\n%Y", limits = as.Date(c("2024-06-20", "2027-02-10"))) +
  labs(x = NULL, y = "Cheapest model at GPT-4o's level,\n$ per 1,000 texts (log scale)") +
  theme_clara + theme(axis.text = element_text(size = 9.5), axis.title = element_text(size = 10.5))
for (ext in c("pdf", "png")) ggsave(file.path(dir, paste0("fig-gpt4o-level-price.", ext)), p3,
                                    width = 6.4, height = 4, dpi = 400, bg = "white")
