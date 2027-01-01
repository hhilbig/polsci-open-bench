# Rerun the main regressions of Yilmaz and Tokdemir (2026) with new codes of the same speeches.
# Usage: Rscript 12_estimate_speeches.R replication_data.csv speeches.xlsx OUT.csv LABELS.csv [LABELS.csv ...]
# LABELS are outputs of 08_agent_batches.py collect (id = link, label = 1 to 5), one or more waves of one coder.
# Rows: "published" uses the authors' monthly scores; "authors, sampled speeches" averages the authors' own scores
# over the sampled speeches only; "agents, sampled speeches" uses the new codes of exactly those speeches.
# "projected" adds the monthly agent-minus-author difference on the sampled speeches to the authors' score over all
# speeches. The sample is random within months, so this is unbiased for the agents' score over all speeches and removes
# most of the sampling noise. It is used for salience as the outcome; as a predictor its noise still attenuates.
# So the sampled rows differ only in who coded, and published against authors only in the sampling.
set.seed(20261231); library(data.table)
a <- commandArgs(TRUE); d <- fread(a[1]); s <- as.data.table(readxl::read_excel(a[2]))
L <- unique(rbindlist(lapply(a[-(1:3)], fread, colClasses = "character")), by = "id")
last <- function(x) sub(".* ", "", x)
s[, `:=`(date = as.Date(substr(as.character(date), 1, 10)), id = link)]
x <- merge(L[, .(id, agent = as.numeric(label))], unique(s, by = "id"), by = "id"); stopifnot(nrow(x) == nrow(L))
cat(nrow(x), "coded speeches; correlation with the authors' scores", round(cor(x$agent, x$score), 3),
    "; same score", round(mean(x$agent == x$score), 3), "; means", round(mean(x$agent), 2), round(mean(x$score), 2), "\n")
m <- x[, .(agent = mean(agent), author = mean(score), k = .N), by = .(p = last(president), year = year(date), month = month(date))]
d[, p := last(president)]; stopifnot(!anyDuplicated(d[, .(p, year, month)]))
d <- merge(d, m, by = c("p", "year", "month"), all.x = TRUE)
cat("months with coded speeches:", sum(!is.na(d$agent)), "of", nrow(d), "\n")
ctl <- "+ monthly_approval + election + pres_sec_term + unified + democrat + coldwar"
est <- function(D) rbindlist(lapply(c("", ctl), function(z) {
  f1 <- lm(as.formula(paste("S ~ ch_inflation_lag_1mth", z)), D)
  f2 <- glm(as.formula(paste("mipall_count ~ S + ch_inflation_lag_1mth", z)), D, family = poisson)
  g <- function(f, v, o) { b <- summary(f)$coefficients[v, ]; data.table(outcome = o, term = v, controls = z != "", est = b[1], se = b[2], p = b[4], n = nobs(f)) }
  rbind(g(f1, "ch_inflation_lag_1mth", "salience"), g(f2, "S", "conflicts"), g(f2, "ch_inflation_lag_1mth", "conflicts")) }))
u <- d[!is.na(agent)]
out <- rbind(cbind(data = "published", est(copy(d)[, S := fine_tune_temp0])),
             cbind(data = "published, months sampled", est(copy(u)[, S := fine_tune_temp0])),
             cbind(data = "authors, sampled speeches", est(copy(u)[, S := author])),
             cbind(data = "agents, sampled speeches", est(copy(u)[, S := agent])),
             cbind(data = "agents, all speeches (projected)", est(copy(u)[, S := fine_tune_temp0 + agent - author])))
# difference between coders on the same speeches, resampling months
one <- function(D) est(copy(D)[, S := agent])$est - est(copy(D)[, S := author])$est
bs <- replicate(500, one(u[sample(.N, .N, TRUE)]))
df <- est(copy(u)[, S := agent])[, .(outcome, term, controls)]
df <- cbind(data = "agents minus authors", df, est = one(u), se = apply(bs, 1, sd), p = NA, n = nrow(u),
            lo = apply(bs, 1, quantile, .025), hi = apply(bs, 1, quantile, .975))
out[, `:=`(lo = est - 1.96 * se, hi = est + 1.96 * se)]
out <- rbind(out, df, use.names = TRUE); fwrite(out, a[3])
print(out[, .(data, outcome, term, controls, est = round(est, 3), lo = round(lo, 3), hi = round(hi, 3), p = round(p, 4), n)])
