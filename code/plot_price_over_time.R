# Figure: cheapest API model that reaches a given mean F1, by date (CLARA style).
# Input: frontier.csv from code/analyze_price_over_time.py. Run from the repository root:
#   Rscript code/plot_price_over_time.R
suppressPackageStartupMessages({
  library(ggplot2); library(dplyr); library(scales)
})
set.seed(20261212)

dir <- "output/sidecar/price_over_time_20261212"
CLARA_DARK <- "#1d4f77"; CLARA_GREY <- "grey55"

labels <- c("gemini-3.1-flash-lite" = "Gemini 3.1\nFlash-Lite", "gpt-6-luna" = "GPT-6 Luna",
            "deepseek-v4.1-flash-1017" = "DeepSeek\nV4.1 Flash", "claude-sonnet-5" = "Claude Sonnet 5",
            "glm-5.3" = "GLM-5.3", "claude-opus-5.5" = "Claude Opus 5.5")
basis_names <- c(cost_standard = "Standard price", cost_batch = "Batch price")

f <- read.csv(file.path(dir, "frontier.csv")) |>
  mutate(date = as.Date(date), release_date = as.Date(release_date),
         panel = sprintf("Mean F1 of at least %.2f", threshold),
         basis = factor(basis_names[basis], levels = basis_names))
stopifnot(all(f$model %in% names(labels)), nrow(f) == 11)

# Each line runs to the release date at the last price.
ends <- f |> group_by(panel, basis) |> slice_max(date, n = 1) |> ungroup() |> mutate(date = release_date)
lines <- bind_rows(f, ends) |> arrange(panel, basis, date)

# Model names and prices are printed for the standard-price series only.
lab <- f |> filter(basis == "Standard price") |>
  mutate(text = sprintf("%s\n$%.2f", labels[model], cost_per_1k),
         below = model == "deepseek-v4.1-flash-1017",
         x = date + ifelse(below, 0, 5), y = ifelse(below, 0.029, cost_per_1k),
         vj = ifelse(below, 1, -0.3), hj = ifelse(below, 0.5, 0))
# The two series are named once, in the first panel.
series <- f |> filter(threshold == 0.65, model == "gemini-3.1-flash-lite") |>
  mutate(date = as.Date("2026-07-05"), vj = ifelse(basis == "Standard price", -0.6, 1.6))

p <- ggplot(lines, aes(date, cost_per_1k, color = basis, group = basis)) +
  geom_step(linewidth = 0.55) +
  geom_point(data = f, size = 1.7) +
  geom_text(data = lab, aes(x, y, label = text, vjust = vj, hjust = hj), size = 2.6, lineheight = 0.9,
            color = "grey20") +
  geom_text(data = series, aes(label = basis, vjust = vj), hjust = 0, size = 2.7) +
  facet_wrap(~panel, nrow = 1) +
  scale_color_manual(values = c("Standard price" = CLARA_DARK, "Batch price" = CLARA_GREY)) +
  scale_y_log10(breaks = c(0.03, 0.1, 0.3, 1, 3), labels = label_dollar(accuracy = 0.01),
                limits = c(0.012, 6)) +
  scale_x_date(breaks = as.Date(c("2026-05-01", "2026-07-01", "2026-09-01", "2026-11-01")),
               date_labels = "%b", limits = as.Date(c("2026-04-25", "2026-12-05"))) +
  labs(x = "Date in 2026 (models enter when listed on OpenRouter)",
       y = "Cheapest qualifying model,\n$ per 1,000 texts (log scale)") +
  theme_bw(base_size = 10) +
  theme(panel.grid = element_blank(), strip.background = element_blank(),
        strip.text = element_text(color = "black", face = "bold", size = 9.5, hjust = 0),
        axis.ticks = element_blank(), panel.border = element_rect(color = "grey80"),
        legend.position = "none", plot.margin = margin(8, 14, 8, 8))

for (ext in c("pdf", "png")) ggsave(file.path(dir, paste0("fig-price-over-time.", ext)), p,
                                    width = 9, height = 3.6, dpi = 300, bg = "white")
