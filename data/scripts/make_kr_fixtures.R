# Reference values for the Kenward-Roger module (src/lib/lmm/kenwardroger.ts).
#
# Refits some of the fitter's fixtures (src/lib/lmm/__tests__/fixtures/*.json, made by make_lmm_fixtures.R) and two
# small unbalanced designs simulated here, and records what pbkrtest and lmerTest report with Kenward-Roger's method:
# the adjusted covariance matrix of the fixed effects (pbkrtest::vcovAdj), t tests of each coefficient
# (lmerTest summary(ddf = "Kenward-Roger")), F tests of each term (lmerTest anova(ddf = "Kenward-Roger")) and one
# multi-df test with pbkrtest::KRmodcomp. Writes src/lib/lmm/__tests__/fixtures/kr/kr_reference.json.
#
# Run from the repository root:  Rscript data/scripts/make_kr_fixtures.R
# Needs: lme4, lmerTest, pbkrtest, jsonlite.

suppressPackageStartupMessages({
  library(lme4)
  library(lmerTest)
  library(pbkrtest)
  library(jsonlite)
})

fix_dir <- "src/lib/lmm/__tests__/fixtures"
out <- file.path(fix_dir, "kr", "kr_reference.json")
ctrl <- lmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 1e5))

as_df <- function(d) {
  d <- as.data.frame(lapply(d, function(col) if (is.list(col)) unlist(lapply(col, function(v) if (is.null(v)) NA else v)) else col),
                     stringsAsFactors = FALSE)
  d
}

kr_case <- function(name, formula, data, contrasts = list(), levels = list(), note = "") {
  fac <- names(data)[vapply(data, is.character, logical(1))]
  for (v in fac) data[[v]] <- factor(data[[v]], levels = if (!is.null(levels[[v]])) levels[[v]] else sort(unique(data[[v]])))
  ctr <- if (length(contrasts)) lapply(contrasts, function(k) switch(k, sum = "contr.sum", treatment = "contr.treatment")) else NULL
  fit <- lmerTest::lmer(as.formula(formula), data = data, REML = TRUE, contrasts = ctr, control = ctrl)
  co <- summary(fit, ddf = "Kenward-Roger")$coefficients
  cs <- summary(fit, ddf = "Satterthwaite")$coefficients
  aov <- anova(fit, type = 3, ddf = "Kenward-Roger")
  Va <- as.matrix(vcovAdj(fit))
  # A multi-df test of all fixed effects except the intercept, by KRmodcomp with a restriction matrix.
  p <- length(fixef(fit))
  multi <- NULL
  if (p >= 3) {
    L <- cbind(0, diag(p - 1))
    kr <- KRmodcomp(fit, L)
    multi <- list(L = unname(L), F = kr$test["Ftest", "stat"], numDF = kr$test["Ftest", "ndf"],
                  denDF = kr$test["Ftest", "ddf"], Fscaling = kr$test["Ftest", "F.scaling"], p = kr$test["Ftest", "p.value"])
  }
  list(
    name = name, note = note, formula = formula, contrasts = if (length(contrasts)) contrasts else structure(list(), names = character()),
    levels = lapply(data[fac], levels),
    data = lapply(data, function(col) if (is.factor(col)) as.character(col) else col),
    expected = list(
      singular = isSingular(fit),
      names = rownames(co),
      estimate = unname(co[, "Estimate"]),
      vcov = unname(as.matrix(vcov(fit))),
      vcovAdj = unname(Va),
      se = unname(co[, "Std. Error"]),
      df = unname(co[, "df"]),
      t = unname(co[, "t value"]),
      p = unname(co[, "Pr(>|t|)"]),
      satterthwaiteDf = unname(cs[, "df"]),
      anova = lapply(rownames(aov), function(t) list(term = t, F = aov[t, "F value"], numDF = aov[t, "NumDF"], denDF = aov[t, "DenDF"], p = aov[t, "Pr(>F)"])),
      multi = multi
    )
  )
}

from_fixture <- function(file, note = NULL) {
  fx <- fromJSON(file.path(fix_dir, paste0(file, ".json")), simplifyVector = TRUE)
  kr_case(fx$name, fx$formula, as_df(fx$data), contrasts = as.list(fx$contrasts), levels = as.list(fx$levels),
          note = if (is.null(note)) fx$note else note)
}

ids <- function(prefix, n) sprintf("%s%02d", prefix, seq_len(n))

# Six sites of unequal size, condition within site with a random slope: few groups and unbalanced, where
# Kenward-Roger and Satterthwaite differ.
sim_sites <- function(seed = 11) {
  set.seed(seed)
  sizes <- c(6, 10, 8, 16, 12, 20)
  site <- rep(ids("site", 6), sizes)
  j <- match(site, ids("site", 6))
  u0 <- rnorm(6, 0, 30); u1 <- rnorm(6, 0, 20)
  cond <- unlist(lapply(sizes, function(n) rep(c("ctl", "trt"), length.out = n)))
  cond[c(3, 20, 41)] <- "trt"  # a little imbalance within sites
  x <- as.numeric(cond == "trt") - 0.5
  y <- 100 + u0[j] + (15 + u1[j]) * x + rnorm(length(j), 0, 25)
  data.frame(y = y, cond = cond, site = site, stringsAsFactors = FALSE)
}

# Split-plot: group between participants (unequal groups), time within, random intercepts and time slopes;
# a few observations missing.
sim_split <- function(seed = 12) {
  set.seed(seed)
  n <- 14
  subj <- ids("s", n)
  group <- rep(c("ctrl", "drug"), c(6, 8))
  d <- expand.grid(time = 0:4, subj = subj, stringsAsFactors = FALSE)
  js <- match(d$subj, subj)
  d$group <- group[js]
  u0 <- rnorm(n, 0, 8); u1 <- rnorm(n, 0, 2)
  d$score <- 50 + 4 * (d$group == "drug") + (1 + u1[js] + 1.5 * (d$group == "drug")) * d$time + u0[js] + rnorm(nrow(d), 0, 4)
  d <- d[-c(5, 17, 33, 52, 64), ]
  d[, c("score", "time", "group", "subj")]
}

cases <- list(
  from_fixture("sleep_slopes"),
  from_fixture("sleep_uncorrelated"),
  from_fixture("sleep_intercept"),
  from_fixture("crossed_sum"),
  from_fixture("crossed_treatment"),
  from_fixture("three_level_sum"),
  from_fixture("factorial_maximal"),
  from_fixture("nested_slash"),
  kr_case("sites_unbalanced", "y ~ cond + (1 + cond | site)", sim_sites(), contrasts = list(cond = "sum"),
          note = "six sites of unequal size, random slope: few groups, unbalanced"),
  kr_case("split_plot", "score ~ group * time + (1 + time | subj)", sim_split(), contrasts = list(group = "sum"),
          note = "between-participant group x within-participant time, unequal groups, missing rows")
)
for (cs in cases) cat(sprintf("%-20s singular=%-5s KR df: %s | Satt df: %s\n", cs$name, cs$expected$singular,
                              paste(round(cs$expected$df, 2), collapse = " "), paste(round(cs$expected$satterthwaiteDf, 2), collapse = " ")))
writeLines(toJSON(cases, auto_unbox = TRUE, digits = NA, null = "null", na = "null"), out)
cat("wrote", out, "\n")
