# Reference values for the model-checking helpers (src/lib/lmm/diagnostics.ts, influence.ts, autocorr.ts,
# simresid.ts), computed with lme4, nlme, influence.ME and base R on the simulated data of two existing fixtures.
# Writes src/lib/lmm/__tests__/diag-fixtures/diagnostics.json.
#
# Run from the repository root:  Rscript data/scripts/make_diagnostics_fixtures.R
# Needs: lme4, nlme, jsonlite, influence.ME and DHARMa (install.packages(c("influence.ME", "DHARMa"))).

suppressPackageStartupMessages({
  library(lme4)
  library(nlme)
  library(jsonlite)
  library(influence.ME)
  library(DHARMa)
})

fx <- "src/lib/lmm/__tests__/fixtures"
out_dir <- "src/lib/lmm/__tests__/diag-fixtures"
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

read_data <- function(name) {
  f <- fromJSON(file.path(fx, paste0(name, ".json")))
  as.data.frame(lapply(f$data, function(v) if (is.character(v)) factor(v) else v))
}

# ---------- Random slopes (sleepstudy-like) ----------
sleep <- read_data("sleep_slopes")
fit <- lmer(Reaction ~ Days + (Days | Subject), data = sleep)
re <- ranef(fit, condVar = TRUE)$Subject
pv <- attr(re, "postVar")                      # 2 x 2 x 18
cond_resid <- unname(resid(fit))
marg_resid <- unname(sleep$Reaction - predict(fit, re.form = NA))
lw0 <- lowess(fitted(fit), cond_resid, f = 2 / 3, iter = 0, delta = 0)
lw3 <- lowess(fitted(fit), cond_resid, f = 0.3, iter = 3, delta = 0)

# nlme fit of the same model, ACF of the within-group (Pearson) residuals.
sleep_l <- sleep[order(sleep$Subject, sleep$Days), ]
lfit <- lme(Reaction ~ Days, random = ~ Days | Subject, data = sleep_l)
acf <- ACF(lfit, maxLag = 5)

# influence.ME: delete each participant, Cook's distance and DFBETAS.
inf <- influence(fit, group = "Subject")
cd <- cooks.distance(inf)          # influence.ME scales by the vcov of each deletion fit
dfb <- dfbetas(inf)
V <- as.matrix(vcov(fit))           # the usual definition scales by the full fit's vcov
cd_full <- apply(inf$alt.fixed, 1, function(b) {
  d <- fixef(fit) - b
  drop(t(d) %*% solve(V) %*% d) / length(d)
})

# DHARMa: average KS statistic and dispersion ratio over 100 seeds, conditional and unconditional simulations.
dharma <- lapply(c("conditional", "unconditional"), function(re) {
  r <- sapply(1:100, function(s) {
    sr <- simulateResiduals(fit, n = 250, simulateREs = re, seed = s)
    c(testUniformity(sr, plot = FALSE)$statistic, testDispersion(sr, plot = FALSE)$statistic)
  })
  list(simulateREs = re, ks_D = mean(r[1, ]), dispersion = mean(r[2, ]))
})

# ---------- Crossed participants x items (conditional variances with two grouping factors) ----------
crossed <- read_data("crossed_sum")
cfx <- fromJSON(file.path(fx, "crossed_sum.json"))
cfit <- lmer(as.formula(cfx$formula), data = crossed, contrasts = lapply(cfx$contrasts, function(x) paste0("contr.", x)))
cre <- ranef(cfit, condVar = TRUE)
crossed_condvar <- lapply(names(cre), function(g) {
  pv <- attr(cre[[g]], "postVar")
  list(group = g, levels = rownames(cre[[g]]), names = colnames(cre[[g]]),
       condVar = lapply(seq_len(dim(pv)[3]), function(l) pv[, , l, drop = TRUE]))
})

# ---------- Distribution helpers ----------
set.seed(5)
u <- c(runif(150), rbeta(50, 2, 2))
ks <- suppressWarnings(ks.test(u, "punif", exact = FALSE))
pp <- c(1e-10, 0.001, 0.02, 0.2, 0.5, 0.77, 0.975, 0.9999)

out <- list(
  sleep = list(
    formula = "Reaction ~ Days + (Days | Subject)",
    cond_resid = cond_resid,
    marg_resid = marg_resid,
    condvar = lapply(seq_len(dim(pv)[3]), function(l) pv[, , l]),
    levels = rownames(re),
    lowess0 = list(x = lw0$x, y = lw0$y),
    lowess3 = list(x = lw3$x, y = lw3$y),
    acf = acf$ACF,
    cooks = unname(cd[, 1]),
    cooks_full = unname(cd_full),
    cooks_levels = rownames(cd),
    dfbetas = unname(dfb),
    dfbetas_levels = rownames(dfb)
  ),
  dharma = dharma,
  crossed = list(formula = cfx$formula, condvar = crossed_condvar),
  ks = list(u = u, D = unname(ks$statistic), p = ks$p.value),
  qnorm = list(p = pp, q = qnorm(pp)),
  ppoints = list(n5 = ppoints(5), n12 = ppoints(12)),
  skew = list(x = u, value = mean((u - mean(u))^3) / mean((u - mean(u))^2)^1.5)
)
writeLines(toJSON(out, digits = NA, auto_unbox = TRUE), file.path(out_dir, "diagnostics.json"))
cat("wrote", file.path(out_dir, "diagnostics.json"), "\n")
