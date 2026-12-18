# How often lme4 warns when fitting a maximal model to a small crossed design, and whether the warnings matter.
# Quoted on src/content/topics/estimation/convergence.mdx and singular-fits.mdx.
# Design: 20 participants x 12 items x 2 repetitions, condition c = +-0.5 within participants and items, with 15% of
# the trials missing at random (so the design is unbalanced and the fixed effects depend on the variance estimates).
# True model: rt = 500 + S0 + I0 + (20 + S1 + I1) c + e, SDs: S0 60, S1 30, I0 40, I1 20, e 100, no correlations.
# Each dataset is fitted with lmer()'s defaults (nloptwrap); every fit with a convergence warning is refitted with
# bobyqa and Nelder_Mead (as allFit() would) to see whether the estimates move.
# Run: Rscript data/scripts/sim_convergence.R   (about 5 minutes on 4 cores). Writes data/results/convergence.json.
library(lme4)
library(parallel)
library(jsonlite)

sim <- function(seed, n_subj = 20, n_item = 12, reps = 2) {
  set.seed(seed)
  d <- expand.grid(subj = 1:n_subj, item = 1:n_item, rep = 1:reps)
  d$c <- ifelse((d$subj + d$item) %% 2 == 0, -0.5, 0.5)
  S <- cbind(rnorm(n_subj, 0, 60), rnorm(n_subj, 0, 30))
  I <- cbind(rnorm(n_item, 0, 40), rnorm(n_item, 0, 20))
  d$rt <- 500 + S[d$subj, 1] + I[d$item, 1] + (20 + S[d$subj, 2] + I[d$item, 2]) * d$c + rnorm(nrow(d), 0, 100)
  d$subj <- factor(d$subj); d$item <- factor(d$item)
  d[runif(nrow(d)) > 0.15, ]
}

fit_capture <- function(d, optimizer = "nloptwrap") {
  msgs <- character()
  fit <- withCallingHandlers(
    lmer(rt ~ c + (1 + c | subj) + (1 + c | item), data = d, control = lmerControl(optimizer = optimizer)),
    warning = function(e) { msgs <<- c(msgs, conditionMessage(e)); invokeRestart("muffleWarning") },
    message = function(e) { msgs <<- c(msgs, conditionMessage(e)); invokeRestart("muffleMessage") })
  list(fit = fit, msgs = msgs)
}

one <- function(seed) {
  d <- sim(seed)
  r <- fit_capture(d)
  fit <- r$fit
  m <- r$msgs
  out <- list(seed = seed, singular = isSingular(fit),
              grad = any(grepl("max|grad|", m, fixed = TRUE)),
              hessian = any(grepl("Hessian", m)),
              scaled = any(grepl("unable to evaluate scaled gradient", m)),
              anywarn = any(!grepl("boundary \\(singular\\)", m)) && length(m) > 0,
              messages = paste(m, collapse = " | "))
  if (out$anywarn) {
    alt <- lapply(c("bobyqa", "Nelder_Mead"), function(o) fit_capture(d, o)$fit)
    ll <- sapply(alt, logLik)
    best <- alt[[which.max(ll)]]
    se <- sqrt(diag(vcov(fit)))
    out$loglik_gain <- max(ll) - as.numeric(logLik(fit))
    out$fixef_shift_se <- max(abs(fixef(best) - fixef(fit)) / se)
    out$se_rel_change <- max(abs(sqrt(diag(vcov(best))) / se - 1))
    sd_default <- as.data.frame(VarCorr(fit))$sdcor
    sd_best <- as.data.frame(VarCorr(best))$sdcor
    out$sdcor_maxdiff <- max(abs(sd_best - sd_default))
  }
  out
}

nsim <- 1000
res <- mclapply(1:nsim, one, mc.cores = 4)
tab <- do.call(rbind, lapply(res, function(x) data.frame(seed = x$seed, singular = x$singular, grad = x$grad,
  hessian = x$hessian, scaled = x$scaled, anywarn = x$anywarn,
  loglik_gain = if (is.null(x$loglik_gain)) NA else x$loglik_gain,
  fixef_shift_se = if (is.null(x$fixef_shift_se)) NA else x$fixef_shift_se,
  sdcor_maxdiff = if (is.null(x$sdcor_maxdiff)) NA else x$sdcor_maxdiff,
  se_rel_change = if (is.null(x$se_rel_change)) NA else x$se_rel_change)))
w <- tab[tab$anywarn, ]
summary_list <- list(
  nsim = nsim,
  singular = mean(tab$singular),
  any_convergence_warning = mean(tab$anywarn),
  grad_warning = mean(tab$grad),
  hessian_warning = mean(tab$hessian),
  warned = nrow(w),
  warned_loglik_gain_gt_0.01 = sum(w$loglik_gain > 0.01),
  warned_loglik_gain_max = max(w$loglik_gain),
  warned_fixef_shift_se_max = max(w$fixef_shift_se),
  warned_fixef_shift_se_gt_0.01 = sum(w$fixef_shift_se > 0.01),
  warned_sdcor_maxdiff_gt_1 = sum(w$sdcor_maxdiff > 1),
  warned_se_rel_change_max = max(w$se_rel_change),
  per_seed = tab
)
write_json(summary_list, "data/results/convergence.json", auto_unbox = TRUE, digits = 6, pretty = TRUE)
print(summary_list[names(summary_list) != "per_seed"])
