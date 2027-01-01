# Reproduce H2 of t'Serstevens, Cerina and Peper (2025) for each coding of the tweets:
# log(1 + likes or retweets) on out-group x negative and in-group x positive, with author
# and time-of-day random effects. The authors fit this in Stan with vague priors; lme4
# gives the same model without the priors and runs in seconds. Reads codings from CODINGS_DIR.
# Usage: Rscript 03_estimate_h2.R <tweets_merge3dwscore.rds> <translated.csv> <codings_dir> <out.csv>
library(lme4)
set.seed(20261230)
a <- commandArgs(TRUE)
d <- readRDS(a[1])
stopifnot(nrow(d) == 25129)

parse_label <- function(x) {  # one label named, any case or punctuation; otherwise unusable
  x <- toupper(x); L <- c("NEGATIVE", "NEUTRAL", "POSITIVE")
  hit <- sapply(L, function(l) grepl(l, x, fixed = TRUE))
  ifelse(rowSums(hit) == 1, L[max.col(hit, ties.method = "first")], NA)
}
codings <- list(published_gpt = d$sentiment_openai_sw)
key <- read.csv(a[2])$sw_text
for (f in list.files(a[3], "\\.csv$", full.names = TRUE)) {  # one file per coder: id, label, batch
  r <- read.csv(f)
  hash <- function(x) substr(sapply(x, digest::digest, algo = "sha256", serialize = FALSE), 1, 20)
  ids <- hash(key)
  cr <- !ids %in% r$id   # read.csv turns the carriage return inside one tweet into a newline
  ids[cr] <- hash(gsub("\n", "\r", key[cr], fixed = TRUE))
  stopifnot(setequal(ids, r$id))
  codings[[sub("\\.csv$", "", basename(f))]] <- parse_label(r$label)[match(ids, r$id)][match(d$uni_text, key)]
}

fit <- function(s, group, reaction) {
  ing <- if (group == "party") d$target_inparty else d$target_inbloc
  g <- factor(if (group == "party") d$party_author else d$bloc_author)
  x <- data.frame(y = log(1 + d[[paste0("public_metrics.", reaction, "_count")]]), g,
                  out = !ing, neg = s == "NEGATIVE", pos = s == "POSITIVE",
                  author = d$author_id, tod = d$timeofday)
  x <- x[!is.na(s), ]
  m <- lmer(y ~ g + out + neg + pos + I(out & neg) + I(!out & pos) + (1 | author) + (1 | tod), x)
  k <- summary(m)$coefficients
  i <- grep("out", rownames(k)); i <- i[grepl("I\\(", rownames(k)[i])]
  data.frame(group, outcome = reaction, term = c("out x negative", "in x positive"), n = nrow(x),
             est = k[i, 1], lo = k[i, 1] - 1.96 * k[i, 2], hi = k[i, 1] + 1.96 * k[i, 2])
}
ratio <- function(s, group) {  # H1: Poisson rate ratio, exact conditional interval
  ing <- if (group == "party") d$target_inparty else d$target_inbloc
  np <- sum(!ing & s == "NEGATIVE", na.rm = TRUE); pp <- sum(ing & s == "POSITIVE", na.rm = TRUE)
  p <- poisson.test(c(np, pp))
  data.frame(group, outcome = "tweets", term = "negative out / positive in", n = np + pp,
             est = np / pp, lo = p$conf.int[1], hi = p$conf.int[2])
}
res <- do.call(rbind, lapply(names(codings), function(k) {
  s <- codings[[k]]
  o <- do.call(rbind, c(lapply(c("party", "bloc"), function(g) ratio(s, g)),
    lapply(c("party", "bloc"), function(g) fit(s, g, "like")),
    lapply(c("party", "bloc"), function(g) fit(s, g, "retweet"))))
  cbind(coding = k, unusable = sum(is.na(s)), agree_published = mean(s == d$sentiment_openai_sw, na.rm = TRUE), o)
}))
row.names(res) <- NULL
write.csv(res, a[4], row.names = FALSE)
print(res, digits = 3)
