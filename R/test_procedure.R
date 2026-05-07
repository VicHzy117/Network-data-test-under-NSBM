############################################################
## Evaluation and posterior graph inference helpers
############################################################

eval_A <- function(A_hat, A_true) {
  if (!is.matrix(A_hat) || !is.matrix(A_true)) {
    stop("A_hat and A_true must both be matrices.")
  }
  if (!identical(dim(A_hat), dim(A_true))) {
    stop("A_hat and A_true must have the same dimensions.")
  }

  ## Only use the upper triangle because all graphs are undirected.
  ut <- upper.tri(A_true)
  y <- as.integer(A_true[ut] != 0)
  yhat <- as.integer(A_hat[ut] != 0)

  TP <- sum(yhat == 1L & y == 1L)
  FP <- sum(yhat == 1L & y == 0L)
  TN <- sum(yhat == 0L & y == 0L)
  FN <- sum(yhat == 0L & y == 1L)

  discoveries <- TP + FP
  true_edges <- TP + FN
  true_non_edges <- TN + FP
  total_pairs <- TP + FP + TN + FN

  ## Empirical FDP is defined as 0 when there are no discoveries.
  fdr <- if (discoveries > 0) FP / discoveries else 0
  precision <- if (discoveries > 0) TP / discoveries else NA_real_
  tdr <- if (true_edges > 0) TP / true_edges else NA_real_
  tnr <- if (true_non_edges > 0) TN / true_non_edges else NA_real_
  acc <- (TP + TN) / total_pairs

  list(
    acc = acc,
    tdr = tdr,
    tnr = tnr,
    precision = precision,
    fdr = fdr,
    TP = TP,
    FP = FP,
    TN = TN,
    FN = FN,
    discoveries = discoveries
  )
}


PostA <- function(qval_chain, X, burnin, alpha) {
  if (!is.matrix(qval_chain)) {
    stop("qval_chain must be a matrix.")
  }
  if (!is.matrix(X)) {
    stop("X must be a matrix.")
  }
  if (nrow(X) != ncol(X)) {
    stop("X must be a square matrix.")
  }
  if (length(alpha) != 1L || !is.finite(alpha) || alpha < 0 || alpha > 1) {
    stop("alpha must be a single number in [0, 1].")
  }
  if (length(burnin) != 1L || burnin < 0 || burnin != floor(burnin)) {
    stop("burnin must be a nonnegative integer.")
  }

  n <- nrow(X)
  n_edges <- n * (n - 1) / 2
  if (nrow(qval_chain) != n_edges) {
    stop("nrow(qval_chain) must equal n * (n - 1) / 2.")
  }
  if (burnin >= ncol(qval_chain)) {
    stop("burnin must be smaller than ncol(qval_chain).")
  }

  ## Average posterior q-values after burn-in, then threshold by alpha.
  keep <- seq.int(burnin + 1L, ncol(qval_chain))
  qval_mean <- rowMeans(qval_chain[, keep, drop = FALSE], na.rm = TRUE)

  ## qval_chain is stored in the C++ row-wise upper-triangle order:
  ## (1,2), (1,3), ..., (1,n), (2,3), ..., (n-1,n).
  ## Do not use A[upper.tri(A)] <- ... here: R fills upper.tri in
  ## column-major order, which would attach q-values to the wrong edges.
  A <- matrix(0L, n, n)
  idx <- 1L
  for (i in seq_len(n - 1L)) {
    for (j in (i + 1L):n) {
      A[i, j] <- as.integer(qval_mean[idx] < alpha)
      A[j, i] <- A[i, j]
      idx <- idx + 1L
    }
  }

  list(
    A = A,
    qvalues = qval_mean
  )
}
