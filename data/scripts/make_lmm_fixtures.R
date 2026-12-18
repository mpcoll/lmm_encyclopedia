# Reference fits for the browser mixed-model fitter (src/lib/lmm/).
#
# Simulates a set of datasets covering the designs the site uses (random slopes, correlations, uncorrelated terms,
# crossed and nested factors, factor coding, unbalanced and missing data, a singular fit), fits each with lme4 and
# lmerTest, and writes data + results to src/lib/lmm/__tests__/fixtures/<name>.json. The TypeScript tests fit the
# same data and compare.
#
# Run from the repository root:  Rscript data/scripts/make_lmm_fixtures.R
# Needs: lme4, lmerTest, jsonlite. Only simulated data are used, so the fixtures carry no third-party licence.

suppressPackageStartupMessages({
  library(lme4)
  library(lmerTest)
  library(jsonlite)
})

out_dir <- "src/lib/lmm/__tests__/fixtures"
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

ids <- function(prefix, n) sprintf("%s%02d", prefix, seq_len(n))

# ---------- Datasets ----------

# Reaction time over days of sleep restriction, 18 participants x 10 days (a sleepstudy-like design).
sim_sleep <- function(seed = 1) {
  set.seed(seed)
  subj <- ids("s", 18)
  re <- MASS::mvrnorm(18, c(0, 0), matrix(c(24^2, 0.1 * 24 * 6, 0.1 * 24 * 6, 6^2), 2))
  d <- expand.grid(Days = 0:9, Subject = subj, stringsAsFactors = FALSE)
  j <- match(d$Subject, subj)
  d$Reaction <- 250 + re[j, 1] + (10 + re[j, 2]) * d$Days + rnorm(nrow(d), 0, 25)
  d[, c("Reaction", "Days", "Subject")]
}

# Crossed participants x items, condition varies within both; some rows dropped and some outcomes missing.
sim_crossed <- function(seed = 2, n_subj = 30, n_item = 20, item_sd = 25, drop = 0.1) {
  set.seed(seed)
  subj <- ids("p", n_subj)
  item <- ids("i", n_item)
  S <- MASS::mvrnorm(n_subj, c(0, 0), matrix(c(60^2, 0.3 * 60 * 25, 0.3 * 60 * 25, 25^2), 2))
  I <- if (item_sd > 0) MASS::mvrnorm(n_item, c(0, 0), matrix(c(item_sd^2, 0, 0, (item_sd / 2)^2), 2)) else matrix(0, n_item, 2)
  d <- expand.grid(item = item, subj = subj, cond = c("A", "B"), stringsAsFactors = FALSE)
  js <- match(d$subj, subj)
  ji <- match(d$item, item)
  x <- as.numeric(d$cond == "B")
  d$rt <- 600 + S[js, 1] + I[ji, 1] + (30 + S[js, 2] + I[ji, 2]) * x + rnorm(nrow(d), 0, 80)
  if (drop > 0) {
    d <- d[-sample(nrow(d), round(drop * nrow(d))), ]
    d$rt[sample(nrow(d), 5)] <- NA
  }
  rownames(d) <- NULL
  d[, c("rt", "cond", "subj", "item")]
}

# 2 x 2 within-participant design, 10 trials per cell, maximal random structure.
sim_factorial <- function(seed = 3) {
  set.seed(seed)
  subj <- ids("s", 24)
  sds <- c(50, 40, 40, 40)
  R <- matrix(0.2, 4, 4); diag(R) <- 1
  S <- MASS::mvrnorm(24, rep(0, 4), diag(sds) %*% R %*% diag(sds))
  d <- expand.grid(rep = 1:10, A = c("a1", "a2"), B = c("b1", "b2"), subj = subj, stringsAsFactors = FALSE)
  js <- match(d$subj, subj)
  xa <- ifelse(d$A == "a2", 0.5, -0.5)
  xb <- ifelse(d$B == "b2", 0.5, -0.5)
  d$y <- 500 + S[js, 1] + (25 + S[js, 2]) * xa + (10 + S[js, 3]) * xb + (15 + S[js, 4]) * xa * xb + rnorm(nrow(d), 0, 40)
  d[, c("y", "A", "B", "subj")]
}

# One three-level within-participant factor, crossed with items (for multi-df F tests).
sim_three <- function(seed = 6) {
  set.seed(seed)
  subj <- ids("p", 24)
  item <- ids("i", 15)
  S <- MASS::mvrnorm(24, c(0, 0, 0), diag(c(40, 20, 20)^2))
  I <- rnorm(15, 0, 20)
  d <- expand.grid(item = item, subj = subj, cond = c("low", "mid", "high"), stringsAsFactors = FALSE)
  js <- match(d$subj, subj)
  ji <- match(d$item, item)
  x1 <- (d$cond == "mid") - 1 / 3
  x2 <- (d$cond == "high") - 1 / 3
  d$y <- 400 + S[js, 1] + I[ji] + (10 + S[js, 2]) * x1 + (25 + S[js, 3]) * x2 + rnorm(nrow(d), 0, 50)
  d[, c("y", "cond", "subj", "item")]
}

# Pupils in classes in schools; class labels repeat across schools, so nesting must be explicit.
sim_nested <- function(seed = 4) {
  set.seed(seed)
  d <- expand.grid(pupil = 1:15, class = paste0("c", 1:4), school = ids("sch", 10), stringsAsFactors = FALSE)
  u_school <- rnorm(10, 0, 4)
  u_class <- rnorm(40, 0, 2)
  js <- match(d$school, ids("sch", 10))
  jc <- as.integer(factor(paste(d$school, d$class)))
  d$x <- round(rnorm(nrow(d)), 4)
  d$y <- 50 + u_school[js] + u_class[jc] + 3 * d$x + rnorm(nrow(d), 0, 8)
  d[, c("y", "x", "school", "class")]
}

# ---------- Export ----------

varcorr_list <- function(fit) {
  vc <- VarCorr(fit)
  lapply(names(vc), function(g) {
    m <- vc[[g]]
    s <- attr(m, "stddev")
    cr <- attr(m, "correlation")
    list(group = g, names = names(s), sd = unname(s), corr = unname(if (is.null(cr)) diag(length(s)) else cr))
  })
}

ranef_list <- function(fit) {
  re <- ranef(fit)
  lapply(names(re), function(g) list(group = g, levels = rownames(re[[g]]), names = colnames(re[[g]]), values = unname(as.matrix(re[[g]]))))
}

write_case <- function(name, formula, data, REML = TRUE, contrasts = NULL, note = "") {
  f <- as.formula(formula)
  fac <- names(data)[vapply(data, is.character, logical(1))]
  for (v in fac) data[[v]] <- factor(data[[v]])
  ctr <- NULL
  if (!is.null(contrasts)) {
    ctr <- lapply(contrasts, function(k) switch(k, sum = "contr.sum", treatment = "contr.treatment"))
  }
  fit <- lmerTest::lmer(f, data = data, REML = REML, contrasts = ctr,
                        control = lmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 1e5)))
  singular <- isSingular(fit)
  co <- summary(fit)$coefficients
  df <- if ("df" %in% colnames(co)) unname(co[, "df"]) else rep(NA, nrow(co))
  aov <- tryCatch(anova(fit, type = 3, ddf = "Satterthwaite"), error = function(e) NULL)
  exp_aov <- if (is.null(aov) || singular) NULL else lapply(rownames(aov), function(t) list(
    term = t, F = aov[t, "F value"], numDF = aov[t, "NumDF"], denDF = aov[t, "DenDF"]))
  res <- list(
    name = name,
    note = note,
    formula = formula,
    REML = REML,
    contrasts = if (is.null(contrasts)) structure(list(), names = character()) else contrasts,
    levels = lapply(data[fac], levels),
    data = lapply(data, function(col) if (is.factor(col)) as.character(col) else col),
    expected = list(
      nobs = nobs(fit),
      ngrps = as.list(ngrps(fit)),
      fixef = list(names = rownames(co), estimate = unname(co[, "Estimate"]), se = unname(co[, "Std. Error"]),
                   df = if (singular) NULL else df, t = unname(co[, "t value"])),
      sigma = sigma(fit),
      varcorr = varcorr_list(fit),
      ranef = ranef_list(fit),
      theta = unname(getME(fit, "theta")),
      objective = if (REML) unname(REMLcrit(fit)) else unname(deviance(fit)),
      logLik = as.numeric(logLik(fit)),
      AIC = AIC(fit),
      BIC = BIC(fit),
      singular = singular,
      anova = exp_aov
    )
  )
  path <- file.path(out_dir, paste0(name, ".json"))
  writeLines(toJSON(res, auto_unbox = TRUE, digits = NA, null = "null", na = "null", pretty = FALSE), path)
  cat(sprintf("%-22s singular=%-5s objective=%.4f  %s\n", name, singular, res$expected$objective, path))
}

sleep <- sim_sleep()
crossed <- sim_crossed()
factorial <- sim_factorial()
nested <- sim_nested()
three <- sim_three()
sing <- sim_crossed(seed = 7, n_subj = 20, n_item = 12, item_sd = 0, drop = 0)

write_case("sleep_slopes", "Reaction ~ Days + (Days | Subject)", sleep, note = "random intercept and slope, correlated")
write_case("sleep_slopes_ml", "Reaction ~ Days + (Days | Subject)", sleep, REML = FALSE, note = "same model, ML")
write_case("sleep_uncorrelated", "Reaction ~ Days + (Days || Subject)", sleep, note = "double-bar: uncorrelated intercept and slope")
write_case("sleep_intercept", "Reaction ~ Days + (1 | Subject)", sleep, note = "random intercept only")
write_case("crossed_treatment", "rt ~ cond + (1 + cond | subj) + (1 + cond | item)", crossed,
           note = "crossed participants and items, treatment coding, unbalanced with missing outcomes")
write_case("crossed_sum", "rt ~ cond + (1 + cond | subj) + (1 + cond | item)", crossed, contrasts = list(cond = "sum"),
           note = "same, sum coding")
write_case("crossed_nointercept", "rt ~ cond + (0 + cond | subj) + (1 | item)", crossed,
           note = "no-intercept random term: one random effect per condition level")
write_case("factorial_maximal", "y ~ A * B + (A * B | subj)", factorial, contrasts = list(A = "sum", B = "sum"),
           note = "2 x 2 within, maximal 4 x 4 random covariance, sum coding")
write_case("three_level_sum", "y ~ cond + (1 + cond | subj) + (1 | item)", three, contrasts = list(cond = "sum"),
           note = "three-level factor, sum coding, 3 x 3 random covariance: multi-df F test")
write_case("nested_slash", "y ~ x + (1 | school/class)", nested, note = "nested factors with repeated class labels")
write_case("singular_items", "rt ~ cond + (1 | subj) + (1 | item)", sing, note = "no true item variance: singular fit")
