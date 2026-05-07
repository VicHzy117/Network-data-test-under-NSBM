#include "nsbm_header.h"

// ------------------------------------------------------------
// Extract the upper-triangular entries of a symmetric matrix X
// into a vector, in the order
// (1,2), (1,3), ..., (1,n), (2,3), ..., (n-1,n).
//
// This is useful because for an undirected graph / symmetric
// data matrix, the upper triangle contains all unique edges.
// ------------------------------------------------------------
NumericVector upper_tri_vec_cpp(NumericMatrix X) {
  int n = X.nrow();
  
  // X should be square
  if (X.ncol() != n) stop("X must be square.");
  
  // number of upper-triangular off-diagonal entries
  int m = n * (n - 1) / 2;
  
  NumericVector out(m);
  int idx = 0;
  
  // loop over upper triangle only
  for (int i = 0; i < n - 1; i++) {
    for (int j = i + 1; j < n; j++) {
      out[idx++] = X(i, j);
    }
  }
  
  return out;
}


// ------------------------------------------------------------
// Draw n samples from an inverse-gamma distribution with
// parameters (shape, rate).
//
// If Y ~ Gamma(shape, rate), then 1/Y ~ Inv-Gamma(shape, rate).
//
// Note:
// R::rgamma(shape, scale) uses "scale", not "rate".
// So rate = r  corresponds to scale = 1/r.
// ------------------------------------------------------------
arma::vec rinvgamma1_cpp(const int n,
                         const double shape,
                         const double rate) {
  if (n < 0) stop("n must be nonnegative.");
  if (shape <= 0 || rate <= 0) stop("shape and rate must be positive.");
  
  arma::vec out(n);
  
  for (int i = 0; i < n; i++) {
    // sample from inverse-gamma via reciprocal gamma
    out[i] = 1.0 / R::rgamma(shape, 1.0 / rate);
  }
  
  return out;
}


// ------------------------------------------------------------
// Pre-compute log V_n(t) for t = 1,...,n in the MFM prior.
//
// Here V_n(t) is the normalization term appearing in the
// mixture-of-finite-mixtures prior. We compute everything on the
// log scale for numerical stability.
//
// Inputs:
//   n         : number of observations
//   gamma     : Dirichlet concentration parameter in MFM
//   lambda    : Poisson prior parameter on the number of clusters
//   tail_prob : controls truncation of the infinite sum over w
//
// Method:
//   We truncate the sum over w at a large enough upper bound,
//   chosen via a Poisson quantile.
//
// For each t = 1,...,n, we compute
//   log V_n(t) = log sum_{w=t}^{max_w} exp(b_w)
// using a log-sum-exp recursion for stability.
// ------------------------------------------------------------
arma::vec compute_logVn_cpp(const int n,
                            const double gamma,
                            const double lambda,
                            const double tail_prob) {
  if (n <= 0) stop("n must be positive.");
  if (gamma <= 0) stop("gamma must be positive.");
  if (lambda <= 0) stop("lambda must be positive.");
  if (tail_prob <= 0 || tail_prob >= 1) stop("tail_prob must be in (0,1).");
  
  // truncate the infinite sum over w using a high Poisson quantile
  int max_w = R::qpois(1.0 - tail_prob, lambda, 1, 0) + 1;
  
  arma::vec logVn(n);
  
  // compute logVn[t-1] corresponding to t = 1,...,n
  for (int t = 1; t <= n; t++) {
    
    // r stores the current log-sum-exp accumulator
    double r = R_NegInf;
    
    for (int w = t; w <= max_w; w++) {
      
      // log of falling factorial w_(t) = w! / (w-t)!
      double log_num = R::lgammafn(w + 1.0) - R::lgammafn(w - t + 1.0);
      
      // log of rising factorial (gamma * w)^(n)
      // implemented through gamma functions
      double log_den = R::lgammafn(gamma * w + n) - R::lgammafn(gamma * w);
      
      // log prior mass for K = w under Poisson(lambda),
      // note the code uses dpois(w - 1, lambda)
      double log_prior = R::dpois(w - 1.0, lambda, 1);
      
      // one term inside the summation, on log scale
      double b = log_num - log_den + log_prior;
      
      // log-sum-exp update:
      // r = log(exp(r) + exp(b))
      double m = std::max(r, b);
      
      if (R_finite(m)) {
        r = std::log(std::exp(r - m) + std::exp(b - m)) + m;
      } else {
        // handles the initial case when both are -Inf
        r = m;
      } 
    }
    
    logVn[t - 1] = r;
  } 
  
  return logVn;
} 