#include "nsbm_header.h"

/*
 ------------------------------------------------------------
 Sample latent adjacency matrix A given current parameters.
 
 Model:
 
 For each node pair (i,j),
 
 A_ij ~ Bernoulli(p_ij)
 
 where
 
 p_ij =
 P(A_ij = 1 | X_ij, Z, Q, mu, sigma)
 
 Likelihood:
 
 If A_ij = 1:
 X_ij ~ N(mu_{z_i z_j}, sigma_{z_i z_j})
 
 If A_ij = 0:
 X_ij ~ N(0, 1)
 
 Prior:
 
 P(A_ij = 1) = Q_{z_i z_j}
 P(A_ij = 0) = 1 - Q_{z_i z_j}
 
 Posterior probability:
 
 p_ij =
 q * f_alt(x)
 -------------------------
 q * f_alt(x) + (1-q)*f_null(x)
 
 We compute everything in log scale for numerical stability.
 
 OUTPUT:
 
 symmetric adjacency matrix A
 
 COMPLEXITY:
 
 O(n²)
 
 ------------------------------------------------------------
 */
IntegerMatrix update_A_cpp(NumericMatrix X,
                           IntegerVector Z,
                           NumericMatrix Q,
                           NumericMatrix mu,
                           NumericMatrix sigma) {
  
  int n = Z.size();
  
  int K = Rcpp::max(Z);
  
  /*
   check parameter dimensions
   */
  
  if (Q.nrow() != K || Q.ncol() != K ||
      mu.nrow() != K || mu.ncol() != K ||
      sigma.nrow() != K || sigma.ncol() != K) {
    
    stop("Q, mu, sigma must all be K x K where K = max(Z).");
  }
  
  /*
   adjacency matrix
   
   symmetric
   diagonal = 0
   */
  
  IntegerMatrix A(n, n);
  
  for (int i = 0; i < n; i++)
    A(i, i) = 0;
  
  /*
   iterate over upper triangle only
   */
  
  for (int i = 0; i < n - 1; i++) {
    
    int zi = Z[i] - 1;
    
    if (zi < 0 || zi >= K)
      stop("Z must contain labels in 1,...,K.");
    
    for (int j = i + 1; j < n; j++) {
      
      int zj = Z[j] - 1;
      
      if (zj < 0 || zj >= K)
        stop("Z must contain labels in 1,...,K.");
      
      /*
       connection prior probability
       */
      
      double q =
        Q(zi, zj);
      
      /*
       standard deviation of alternative model
       */ 
      
      double sd_alt =
        std::sqrt(
          sigma(zi, zj)
        );
      
      /*
       log likelihood under alternative model
       A_ij = 1
       */
      
      double log_alt =
        R::dnorm(
          X(i, j),
          mu(zi, zj),
          sd_alt,
          1
        );
      
      /*
       log likelihood under null model
       A_ij = 0
       */ 
      
      double log_null =
        R::dnorm(
          X(i, j),
          0.0,
          1.0,
          1
        );
      
      /*
       log posterior (unnormalized)
       
       a1 = log P(A=1, X)
       a0 = log P(A=0, X)
       */
       
      double a1 =
        std::log(q) + log_alt;
      
      double a0 =
        std::log1p(-q) + log_null;
      
      /*
       log-sum-exp trick for numerical stability
       
       avoids overflow when exponentiating
       */
       
      double mmax =
        std::max(a1, a0);
      
      double log_denom =
        mmax
        + std::log(
            std::exp(a1 - mmax)
        + std::exp(a0 - mmax)
        );
       
      /*
       posterior probability of edge
       */
       
      double p_ij =
        std::exp(
          a1 - log_denom
        );
       
      /*
       sample edge indicator 
       */
      
      int Aij =
        R::rbinom(
          1.0,
          p_ij
        );
      
      /*
       symmetric adjacency matrix
       */
      
      A(i, j) = Aij;
      A(j, i) = Aij;
    }
  }
   
  return A;
}