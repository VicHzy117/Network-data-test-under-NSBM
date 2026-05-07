#include "nsbm_header.h"

/*
 ------------------------------------------------------------
 Update cluster assignment Z under the SG prior.
 
 Compared with the MFM version, the main differences are:
 
 1. Existing cluster prior weight:
 log n_c
 
 
 2. New cluster prior weight:
 log(lambda_sg)
 
 3. After completing the Gibbs sweep over Z,
 update lambda_sg from its Stirling-Gamma posterior.
 
 The likelihood part is the same as in the MFM version.
 
 Model components:
 A_ij : latent binary edge indicator
 X_ij : observed edge weight
 Q    : block connection probabilities
 mu   : Gaussian block means
 sigma: Gaussian block variances
 ------------------------------------------------------------
 */
Rcpp::List update_z_sg_cpp(IntegerVector Z,
                           NumericMatrix X,
                           IntegerMatrix A,
                           NumericMatrix Q,
                           NumericMatrix mu,
                           NumericMatrix sigma,
                           double lambda_sg,
                           double a_sg,
                           double b_sg,
                           double alpha,
                           double beta,
                           double rou,
                           double kappa,
                           double delta,
                           double xi) {
  
  int n = Z.size();
  
  /*
   self-edges are excluded
   */
  for (int i = 0; i < n; i++) {
    A(i, i) = 0;
    X(i, i) = 0.0;
  }
  
  /*
   relabel cluster labels to 1,...,K
   */
  IntegerVector labs = sort_unique(Z);
  int K = labs.size();
  
  IntegerVector Z_new(n);
  
  for (int i = 0; i < n; i++) {
    for (int k = 0; k < K; k++) {
      if (Z[i] == labs[k]) {
        Z_new[i] = k + 1;
        break;
      }
    }
  }
  
  Z = clone(Z_new);
  
  /*
   cluster sizes
   */
  IntegerVector nc(K);
  
  for (int i = 0; i < n; i++)
    nc[Z[i] - 1]++;
  
  /*
   restrict parameter matrices to active clusters only
   */
  NumericMatrix Q_sub(K, K), mu_sub(K, K), sigma_sub(K, K);
  
  for (int r = 0; r < K; r++) {
    for (int s = 0; s < K; s++) {
      Q_sub(r, s) = Q(labs[r] - 1, labs[s] - 1);
      mu_sub(r, s) = mu(labs[r] - 1, labs[s] - 1);
      sigma_sub(r, s) = sigma(labs[r] - 1, labs[s] - 1);
    }
  }
  
  Q = Q_sub;
  mu = mu_sub;
  sigma = sigma_sub;
  
  /*
   precompute null log-density:
   X_ij | A_ij = 0 ~ N(0,1)
   */
  NumericMatrix logphi0(n, n);
  
  for (int i = 0; i < n; i++) {
    for (int j = 0; j < n; j++) {
      logphi0(i, j) = R::dnorm(X(i, j), 0.0, 1.0, 1);
    }
  }
  
  double logB_ab = R::lbeta(alpha, beta);
  
  /*
   Gibbs update node-by-node
   */
  for (int i = 0; i < n; i++) {
    
    int z_old = Z[i];
    
    /*
     temporarily remove node i from its current cluster
     */
    Z[i] = NA_INTEGER;
    nc[z_old - 1]--;
    
    /*
     if cluster becomes empty, delete it
     */
    if (nc[z_old - 1] == 0) {
      
      int K_old = K;
      int drop = z_old - 1;
      
      NumericMatrix Q2(K_old - 1, K_old - 1);
      NumericMatrix mu2(K_old - 1, K_old - 1);
      NumericMatrix sigma2(K_old - 1, K_old - 1);
      IntegerVector nc2(K_old - 1);
      
      int rr = 0;
      
      for (int r = 0; r < K_old; r++) {
        
        if (r == drop) continue;
        
        nc2[rr] = nc[r];
        
        int ss = 0;
        for (int s = 0; s < K_old; s++) {
          
          if (s == drop) continue;
          
          Q2(rr, ss) = Q(r, s);
          mu2(rr, ss) = mu(r, s);
          sigma2(rr, ss) = sigma(r, s);
          
          ss++;
        }
        
        rr++;
      }
      
      Q = Q2;
      mu = mu2;
      sigma = sigma2;
      nc = nc2;
      K = K_old - 1;
      
      /*
       relabel remaining nodes after deleting one cluster
       */
      for (int j = 0; j < n; j++) {
        if (Z[j] != NA_INTEGER && Z[j] > z_old)
          Z[j] = Z[j] - 1;
      }
    }
    
    /*
     log posterior weights for assigning node i
     to existing clusters
     */
    NumericVector logw_exist(K, R_NegInf);
    
    for (int c = 0; c < K; c++) {
      
      /*
       SG prior contribution for existing cluster:
       log n_c
       */
      double lw = std::log((double) nc[c]);
      
      for (int j = 0; j < n; j++) {
        
        if (j == i) continue;
        if (Z[j] == NA_INTEGER) continue;
        
        int zj = Z[j] - 1;
        int Aij = A(i, j);
        double Xij = X(i, j);
        
        /*
         Bernoulli likelihood of A_ij
         */
        double p = Q(c, zj);
        lw += R::dbinom(Aij, 1.0, p, 1);
        
        /*
         Gaussian likelihood of X_ij
         */
        if (Aij == 0) {
          lw += logphi0(i, j);
        } else {
          lw += R::dnorm(Xij,
                         mu(c, zj),
                         std::sqrt(sigma(c, zj)),
                         1);
        }
      }
      
      logw_exist[c] = lw;
    }
    
    /*
     SG prior contribution for creating a new cluster:
     log(lambda_sg)
     */
    double logw_new = std::log(lambda_sg);
    
    /*
     integrate out new-cluster parameters against existing clusters
     */
    for (int c = 0; c < K; c++) {
      
      std::vector<int> idx_c;
      
      for (int j = 0; j < n; j++) {
        if (Z[j] == (c + 1))
          idx_c.push_back(j);
      }
      
      int nc_c = idx_c.size();
      
      /*
       number of active edges between node i and cluster c
       */
      int Sic = 0;
      
      for (int t = 0; t < nc_c; t++)
        Sic += A(i, idx_c[t]);
      
      /*
       Beta-Binomial marginal term for Q_new,c
       */
      logw_new += R::lbeta(alpha + Sic,
                           beta + nc_c - Sic) - logB_ab;
      
      /*
       contribution from edges with A_ij = 0
       */
      for (int t = 0; t < nc_c; t++) {
        int j = idx_c[t];
        if (A(i, j) == 0)
          logw_new += logphi0(i, j);
      }
      
      /*
       Normal-Inverse-Gamma marginal term
       for X_ij with A_ij = 1
       */
      if (Sic > 0) {
        
        std::vector<double> xvec;
        
        for (int t = 0; t < nc_c; t++) {
          int j = idx_c[t];
          if (A(i, j) == 1)
            xvec.push_back(X(i, j));
        }
        
        int S = xvec.size();
        
        double xbar = 0.0;
        for (int t = 0; t < S; t++)
          xbar += xvec[t];
        xbar /= S;
        
        double SS = 0.0;
        for (int t = 0; t < S; t++) {
          SS += (xvec[t] - xbar) * (xvec[t] - xbar);
        }
        
        logw_new +=
          (-S / 2.0) * std::log(2.0 * M_PI) +
          0.5 * std::log(kappa / (kappa + S)) +
          std::lgamma(delta + S / 2.0) - std::lgamma(delta) +
          delta * std::log(xi) -
          (delta + S / 2.0) *
          std::log(xi + 0.5 * SS +
          (kappa * S / (2.0 * (kappa + S))) *
          (xbar - rou) * (xbar - rou));
      }
    }
    
    /*
     normalize probabilities
     */
    NumericVector logw(K + 1);
    for (int c = 0; c < K; c++)
      logw[c] = logw_exist[c];
    logw[K] = logw_new;
    
    double mmax = max(logw);
    
    NumericVector w(K + 1);
    double wsum = 0.0;
    
    for (int c = 0; c < K + 1; c++) {
      w[c] = std::exp(logw[c] - mmax);
      wsum += w[c];
    }
    
    NumericVector probs(K + 1);
    for (int c = 0; c < K + 1; c++)
      probs[c] = w[c] / wsum;
    
    /*
     sample a new assignment
     */
    double u = R::runif(0.0, 1.0);
    
    double cumprob = 0.0;
    int choice = K;
    
    for (int c = 0; c < K + 1; c++) {
      cumprob += probs[c];
      if (u <= cumprob) {
        choice = c;
        break;
      }
    }
    
    int z_new;
    
    /*
     assign to an existing cluster
     */
    if (choice < K) {
      z_new = choice + 1;
    }
    
    /*
     create a brand new cluster
     */
    else {
      
      z_new = K + 1;
      
      NumericMatrix Q_star(K + 1, K + 1);
      NumericMatrix mu_star(K + 1, K + 1);
      NumericMatrix sigma_star(K + 1, K + 1);
      
      /*
       copy existing parameter blocks
       */
      for (int r = 0; r < K; r++) {
        for (int s = 0; s < K; s++) {
          Q_star(r, s) = Q(r, s);
          mu_star(r, s) = mu(r, s);
          sigma_star(r, s) = sigma(r, s);
        }
      }
      
      /*
       sample parameters for the new cluster
       from prior
       */
      for (int s = 0; s < K + 1; s++) {
        
        double q_new = R::rbeta(alpha, beta);
        Q_star(K, s) = q_new;
        Q_star(s, K) = q_new;
        
        double sigma2_new = 1.0 / R::rgamma(delta, 1.0 / xi);
        sigma_star(K, s) = sigma2_new;
        sigma_star(s, K) = sigma2_new;
        
        double mu_new = R::rnorm(rou, std::sqrt(sigma2_new / kappa));
        mu_star(K, s) = mu_new;
        mu_star(s, K) = mu_new;
      }
      
      Q = Q_star;
      mu = mu_star;
      sigma = sigma_star;
      
      IntegerVector nc_new(K + 1);
      for (int c = 0; c < K; c++)
        nc_new[c] = nc[c];
      nc_new[K] = 0;
      
      nc = nc_new;
      K = K + 1;
    }
    
    /*
     finalize assignment of node i
     */
    Z[i] = z_new;
    nc[z_new - 1]++;
  }
  
  /*
   update lambda_sg after completing the Gibbs sweep over Z
   
   Posterior:
   lambda_sg | Z ~ Stirling-Gamma(a_sg + K, b_sg + 1, n)
   */
  NumericVector lambda_draw =
    rStirgamma_cpp(1,
                   a_sg + K,
                   b_sg + 1.0,
                   n);
  
  lambda_sg = lambda_draw[0];
  
  /*
   return updated state
   */
  return Rcpp::List::create(
    Rcpp::Named("Z") = Z,
    Rcpp::Named("Q") = Q,
    Rcpp::Named("mu") = mu,
    Rcpp::Named("sigma") = sigma,
    Rcpp::Named("lambda_sg") = lambda_sg
  );
}