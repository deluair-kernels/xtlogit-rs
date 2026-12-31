suppressPackageStartupMessages(library(survival))
d <- read.csv(commandArgs(trailingOnly=TRUE)[1])
start <- proc.time()[["elapsed"]]
fit <- clogit(y ~ age + tenure + south + strata(panel_id), data=d,
              method="exact", control=coxph.control(eps=1e-13, toler.chol=1e-15))
elapsed <- proc.time()[["elapsed"]] - start
stopifnot(all(is.finite(coef(fit))), is.null(fit$fail))
cat(sprintf("ELAPSED_MS=%.12g\nLL=%.17g\nCONVERGED=1\n", elapsed * 1000, fit$loglik[2]))
cat(sprintf("BETA_%d=%.17g\nSE_%d=%.17g\n",0:2,coef(fit),0:2,sqrt(diag(vcov(fit)))),sep="")
