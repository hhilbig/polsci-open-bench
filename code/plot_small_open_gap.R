# Draft figure: best mean F1 so far, any model versus open-weight models under 40 billion
# parameters, April 2024 to November 2026 (CLARA style). Modelled on Epoch AI's
# "laptop-sized open models" figure, with step lines instead of fitted trends.
# Inputs: release tasks46 models.csv, the price-history scores (models_all.csv), the six older
# small models scored by code/score_small_open_gap.py (scores.csv) and
# experiments/model_release_dates.csv.
# Run from the repository root: Rscript code/plot_small_open_gap.R
suppressPackageStartupMessages({
  library(ggplot2); library(dplyr)
})
set.seed(20261226)

out <- "output/sidecar/small_open_gap_20261226"
dir.create(out, showWarnings = FALSE, recursive = TRUE)
CLARA_DARK <- "#1d4f77"; CLARA_GREY <- "grey50"
END <- as.Date("2026-11-19")  # date of release tasks46

# Open-weight models under 40 billion parameters (size from the model name) and their labels.
# GLM-4.7 Flash is left out: its parameter count is not on file.
small <- c(
  "mistral-small-3" = "Mistral Small 3 (24B)", "gemma-3-27b" = "Gemma 3 27B",
  "gemma-4-26b" = "Gemma 4 26B", "gemma3_12b_it_fp8_dynamic" = "Gemma 3 12B",
  "gemma4_31b_it_qat_w4a16" = "Gemma 4 31B", "qwen3_30b_a3b_instruct_2507_fp8" = "Qwen3 30B",
  "qwen3_5_35b_a3b_fp8" = "Qwen3.5 35B", "qwen3_5_9b_bf16" = "Qwen3.5 9B",
  "qwen3_6_27b_fp8" = "Qwen3.6 27B", "qwen3_6_35b_a3b_fp8" = "Qwen3.6 35B",
  "qwen3_8_27b_fp8" = "Qwen3.8 27B",
  # Older models run on Hive on 2026-12-28 with the release's config (code/score_small_open_gap.py).
  "qwen1_5_32b_chat" = "Qwen1.5 32B", "qwen2_5_32b_instruct_bf16" = "Qwen2.5 32B",
  "deepseek_r1_distill_qwen_32b_bf16" = "DeepSeek R1 Distill 32B",
  "mistral_small_3_1_24b_bf16" = "Mistral Small 3.1 (24B)", "gemma3_27b_it_fp8_dynamic" = "Gemma 3 27B (Hive)",
  "qwen3_32b_bf16" = "Qwen3 32B")
other_labels <- c("gpt-4o-mini" = "GPT-4o mini", "gpt-4o-2024-08-06" = "GPT-4o", "gpt-4.1" = "GPT-4.1",
                  "glm-5.3" = "GLM-5.3", "glm-5.3-flash" = "GLM-5.3 Flash")

# Scores. API-served models: price-history table (release API models included).
# Open models run on Hive: the release table, dated by Hugging Face repository creation.
api <- read.csv("output/sidecar/price_history_20261212/models_all.csv") |>
  transmute(model, date = as.Date(release_date), f1 = mean_task_f1)
dates <- read.csv("experiments/model_release_dates.csv") |>
  transmute(model, date = as.Date(release_date))
hive <- read.csv("output/sidecar/release_20261119_tasks46/models.csv") |>
  filter(access == "open") |> transmute(model, f1 = mean_task_f1) |>
  inner_join(dates, by = "model")
older <- read.csv(file.path(out, "scores.csv")) |> transmute(model, f1 = mean_task_f1) |>
  inner_join(dates, by = "model")
stopifnot(nrow(hive) == 13, nrow(older) == 6, !anyDuplicated(api$model))
hive <- bind_rows(hive, older)
# Gemma 4 31B was scored twice (Hive 4-bit and a hosted 8-bit version); keep the Hive score.
d <- bind_rows(filter(api, model != "gemma-4-31b"), hive) |>
  filter(model != "glm4_7_flash") |>
  mutate(group = ifelse(model %in% names(small), "small", "other"))
stopifnot(all(names(small) %in% d$model))

# Best-so-far (record-setting) models in each series.
records <- function(x) x |> arrange(date, desc(f1)) |> filter(f1 > lag(cummax(f1), default = -Inf))
rec <- bind_rows(
  # The any-model series starts at the first scored API model (July 2024): no larger or closed
  # model from before that date was scored, so an earlier start would only repeat the small series.
  records(filter(d, date >= min(api$date))) |> mutate(series = "Any model"),
  records(filter(d, group == "small")) |> mutate(series = "Open-weight, under 40B parameters"))
steps <- rec |> group_by(series) |>
  group_modify(~ bind_rows(.x, slice_tail(.x, n = 1) |> mutate(date = END))) |> ungroup()
rec <- rec |> mutate(label = coalesce(small[model], other_labels[model]))
stopifnot(!anyNA(rec$label))
write.csv(rec |> select(series, date, model, label, f1), file.path(out, "records.csv"), row.names = FALSE)

# Lag: months from the date a model of any kind first reached a level to the date a small open
# model first reached it.
any_rec <- filter(rec, series == "Any model"); sm_rec <- filter(rec, series != "Any model")
lag_tab <- any_rec |> filter(group == "other") |> rowwise() |>
  mutate(small_date = suppressWarnings(min(sm_rec$date[sm_rec$f1 >= f1])),
         small_model = if (is.finite(small_date)) sm_rec$label[sm_rec$date == small_date][1] else NA,
         months = as.numeric(small_date - date) / 30.44) |> ungroup() |>
  select(label, f1, date, small_model, small_date, months)
write.csv(lag_tab, file.path(out, "lags.csv"), row.names = FALSE)
print(as.data.frame(lag_tab))
arrows <- lag_tab |> filter(is.finite(months), label %in% c("GPT-4o", "GPT-4.1")) |>
  mutate(text = sprintf("%.0f months", months))

cols <- c("Any model" = CLARA_GREY, "Open-weight, under 40B parameters" = CLARA_DARK)
lab <- rec |> filter(!(series == "Any model" & group == "small")) |>
  mutate(above = series == "Any model",
         hj = case_when(model %in% c("glm-5.3", "glm-5.3-flash", "gemma4_31b_it_qat_w4a16") ~ 1.06,
                        model == "gpt-4o-mini" ~ 1.12, model == "qwen2_5_32b_instruct_bf16" ~ -0.08, TRUE ~ 0),
         vj = case_when(model == "glm-5.3" ~ 1.9, model %in% c("gemma4_31b_it_qat_w4a16", "qwen2_5_32b_instruct_bf16") ~ -0.9,
                        model == "gpt-4o-mini" ~ 0.4,
                        above ~ -0.9, TRUE ~ 1.9))

p <- ggplot() +
  geom_point(data = filter(d, !model %in% rec$model),
             aes(date, f1, color = ifelse(group == "small", names(cols)[2], names(cols)[1])),
             size = 1.1, alpha = 0.35) +
  geom_segment(data = arrows, aes(x = date, xend = small_date, y = f1, yend = f1),
               linetype = "22", linewidth = 0.3, color = "grey35") +
  geom_text(data = arrows, aes(x = date + (small_date - date) * 0.62, y = f1, label = text),
            vjust = -0.6, size = 2.5, color = "grey25") +
  geom_step(data = steps, aes(date, f1, color = series), linewidth = 0.6) +
  geom_point(data = rec, aes(date, f1, color = series), size = 1.9) +
  geom_text(data = lab, aes(date, f1, label = label, color = series, hjust = hj, vjust = vj), size = 2.6) +
  annotate("text", x = as.Date("2024-03-20"), y = 0.716, label = "Best model of any kind so far",
           hjust = 0, size = 2.9, color = CLARA_GREY, fontface = "bold") +
  annotate("text", x = as.Date("2024-03-20"), y = 0.709,
           label = "Best open-weight model under 40 billion parameters so far",
           hjust = 0, size = 2.9, color = CLARA_DARK, fontface = "bold") +
  scale_color_manual(values = cols) +
  scale_x_date(breaks = as.Date(c("2024-07-01", "2025-01-01", "2025-07-01", "2026-01-01", "2026-07-01")),
               date_labels = "%b\n%Y", limits = as.Date(c("2024-03-10", "2026-12-10"))) +
  scale_y_continuous(limits = c(0.565, 0.72), breaks = seq(0.58, 0.72, 0.02)) +
  labs(x = NULL, y = "Mean F1 on 46 text coding tasks") +
  theme_bw(base_size = 10) +
  theme(panel.grid = element_blank(), axis.ticks = element_blank(),
        panel.border = element_rect(color = "grey80"), legend.position = "none",
        plot.margin = margin(6, 14, 6, 8))

ggsave(file.path(out, "fig-small-open-gap.pdf"), p, width = 7, height = 4.2)
ggsave(file.path(out, "fig-small-open-gap.png"), p, width = 7, height = 4.2, dpi = 400)

# ---- Second figure: the same record-setting models in Epoch AI's layout ----
# Dots are record-setting models and lines are least-squares fits of F1 on release date (one per
# series). No confidence bands and no average-gap band are drawn: the small-model line rests on
# three points, and the two lines cross, so the horizontal distance between them changes sign
# (trend_gap.csv has it by month).
fit <- lapply(split(rec, rec$series), function(x) lm(f1 ~ as.numeric(date), data = x))
grid <- seq(min(rec$date), END, by = "day")
pred <- bind_rows(lapply(names(fit), function(s) {
  x <- grid[grid >= min(rec$date[rec$series == s])]
  pr <- predict(fit[[s]], data.frame(date = x), interval = "confidence", level = 0.90)
  data.frame(series = s, date = x, f1 = pr[, "fit"], lo = pr[, "lwr"], hi = pr[, "upr"])
}))
co <- lapply(fit, coef)
t_any <- grid[grid >= min(any_rec$date)]
level <- co[["Any model"]][1] + co[["Any model"]][2] * as.numeric(t_any)
t_small <- (level - co[[names(cols)[2]]][1]) / co[[names(cols)[2]]][2]
gap_months <- (t_small - as.numeric(t_any)) / 30.44
trend <- data.frame(date = t_any, any_level = level, gap_months = gap_months)
write.csv(trend[format(trend$date, "%d") == "01" | trend$date %in% range(t_any), ],
          file.path(out, "trend_gap.csv"), row.names = FALSE)
slopes <- sapply(co, function(z) unname(z[2]) * 365.25)
cat(sprintf("F1 gain per year: any model %.3f, small open %.3f\n", slopes["Any model"], slopes[names(cols)[2]]))
cat(sprintf("Gap between trend lines: mean %.1f months (start %.1f, end %.1f)\n",
            mean(gap_months), gap_months[1], gap_months[length(gap_months)]))
cross <- t_any[which(gap_months <= 0)[1]]
cat("Trend lines cross on", format(cross), "\n")

lab2 <- rec |> filter(!(series == "Any model" & group == "small")) |>
  mutate(hj = case_when(model == "glm-5.3" ~ -0.12, model == "glm-5.3-flash" ~ 0.6,
                        series == "Any model" ~ 1.08, TRUE ~ -0.08),
         vj = case_when(model == "glm-5.3" ~ 1.3, model == "glm-5.3-flash" ~ -1.3,
                        series == "Any model" ~ -0.5, TRUE ~ 1.6))
p2 <- ggplot() +
  geom_line(data = pred, aes(date, f1, color = series), linewidth = 0.55) +
  geom_point(data = rec, aes(date, f1, fill = series), shape = 21, color = "white", size = 2.4, stroke = 0.4) +
  geom_text(data = lab2, aes(date, f1, label = label, color = series, hjust = hj, vjust = vj), size = 2.6) +
  annotate("text", x = as.Date("2024-03-20"), y = 0.716, label = "Record-setting models of any kind",
           hjust = 0, size = 2.9, color = CLARA_GREY, fontface = "bold") +
  annotate("text", x = as.Date("2024-03-20"), y = 0.709,
           label = "Record-setting open-weight models under 40 billion parameters",
           hjust = 0, size = 2.9, color = CLARA_DARK, fontface = "bold") +
  scale_color_manual(values = cols) + scale_fill_manual(values = cols) +
  scale_x_date(breaks = as.Date(c("2024-07-01", "2025-01-01", "2025-07-01", "2026-01-01", "2026-07-01")),
               date_labels = "%b\n%Y") +
  scale_y_continuous(breaks = seq(0.58, 0.72, 0.02)) +
  coord_cartesian(xlim = as.Date(c("2024-03-10", "2026-12-10")), ylim = c(0.565, 0.72)) +
  labs(x = NULL, y = "Mean F1 on 46 text coding tasks") +
  theme_bw(base_size = 10) +
  theme(panel.grid.major.y = element_line(color = "grey92", linewidth = 0.3),
        panel.grid.major.x = element_blank(), panel.grid.minor = element_blank(),
        axis.ticks = element_blank(), panel.border = element_rect(color = "grey80"),
        legend.position = "none", plot.margin = margin(6, 14, 6, 8))
ggsave(file.path(out, "fig-small-open-gap-trend.pdf"), p2, width = 7, height = 4.2)
ggsave(file.path(out, "fig-small-open-gap-trend.png"), p2, width = 7, height = 4.2, dpi = 400)
