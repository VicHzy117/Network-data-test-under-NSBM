rm(list = ls())

library(Rcpp)
library(RcppArmadillo)

## Run this script from the nsbm_mcmc_core folder:
##   Rscript examples/example_simulation.R
source("R/test_procedure.R")
Rcpp::sourceCpp("src/main_mcmc.cpp")

simulate_two_community <- function(n = 40) {
  stopifnot(n %% 2 == 0)

  Z <- rep(1:2, each = n / 2)
  Q <- matrix(c(0.8, 0.1, 0.1, 0.8), nrow = 2, byrow = TRUE)
  mu <- matrix(c(1, 3, 3, 1), nrow = 2, byrow = TRUE)

  A <- matrix(0L, n, n)
  X <- matrix(0, n, n)

  for (i in seq_len(n - 1L)) {
    for (j in (i + 1L):n) {
      A[i, j] <- rbinom(1L, size = 1L, prob = Q[Z[i], Z[j]])
      A[j, i] <- A[i, j]

      if (A[i, j] == 1L) {
        X[i, j] <- rnorm(1L, mean = mu[Z[i], Z[j]], sd = 1)
      } else {
        X[i, j] <- rnorm(1L, mean = 0, sd = 1)
      }
      X[j, i] <- X[i, j]
    }
  }

  list(X = X, A = A, Z = Z)
}

run_one_method <- function(X, A_true, method, iteration = 500, burnin = 250) {
  cat("\nRunning", method, "\n")

  out <- nsbm_mcmc_cpp(
    X = X,
    iteration = iteration,
    method = method,
    verbose_every = 250
  )

  alphas <- c(0.01, 0.05, 0.10)
  result <- data.frame(
    method = method,
    alpha = alphas,
    tdr = NA_real_,
    fdr = NA_real_,
    discoveries = NA_integer_
  )

  for (k in seq_along(alphas)) {
    A_est <- PostA(
      qval_chain = out$qval_chain,
      X = X,
      burnin = burnin,
      alpha = alphas[k]
    )$A

    metrics <- eval_A(A_est, A_true)
    result$tdr[k] <- metrics$tdr
    result$fdr[k] <- metrics$fdr
    result$discoveries[k] <- metrics$discoveries
  }

  result
}

set.seed(20260507)
simu <- simulate_two_community(n = 40)

mfm_result <- run_one_method(simu$X, simu$A, method = "MFM")
sg_result <- run_one_method(simu$X, simu$A, method = "SG")

print(rbind(mfm_result, sg_result), row.names = FALSE)
