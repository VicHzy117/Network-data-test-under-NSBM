#include "nsbm_header.h"

/*
 ------------------------------------------------------------
 Update block parameters:
 
 Q        : edge probabilities
 mu       : mean of Gaussian edge weights
 sigma²   : variance of Gaussian edge weights
 
 given:
 
 Z        : cluster labels
 A        : latent adjacency matrix
 X        : observed weighted network
 
 Model structure:
 
 A_ij | Z  ~ Bernoulli(Q_{z_i z_j})
 
 If A_ij = 1:
 X_ij ~ N(mu_{z_i z_j}, sigma²_{z_i z_j})
 
 If A_ij = 0:
 X_ij ~ N(0, 1)
 
 We use conjugate priors:
 
 Q_rs:
 
 off-diagonal blocks:
 Q_rs ~ Beta(alpha, beta)
 
 diagonal blocks:
 Q_rr ~ Beta(alpha', beta')
 
 Gaussian parameters:
 
 sigma²_rs ~ Inv-Gamma(delta, xi)
 
 mu_rs | sigma²_rs
 ~ Normal(rou, sigma²_rs / kappa)
 
 Posterior updates use standard conjugate formulas.
 
 OUTPUT:
 
 updated Q, mu, sigma matrices
 
 COMPLEXITY:
 
 O(n²)
 
 since we iterate through all node pairs.
 ------------------------------------------------------------
 */
Rcpp::List update_Q_mu_sigma_cpp(IntegerVector Z,
                                 NumericMatrix X,
                                 IntegerMatrix A,
                                 double alpha,
                                 double beta,
                                 double alpha_prime,
                                 double beta_prime,
                                 double rou,
                                 double kappa,
                                 double delta,
                                 double xi) {
  
  int n = Z.size();
  
  int K = Rcpp::max(Z);
  
  /*
   ensure diagonals are zero
   no self edges
   */
  
  for (int i = 0; i < n; i++) {
    
    A(i, i) = 0;
    
    X(i, i) = 0.0;
  }
  
  /*
   collect node indices for each cluster
   
   members[k] = nodes in cluster k
   */
  
  std::vector< std::vector<int> > members(K);
  
  for (int i = 0; i < n; i++) {
    
    int zi = Z[i];
    
    if (zi < 1 || zi > K)
      stop("Z must contain labels in 1,...,K.");
    
    members[zi - 1].push_back(i);
  }
  
  /*
   storage for updated parameters
   */
  
  NumericMatrix Q_new(K, K);
  
  NumericMatrix mu_new(K, K);
  
  NumericMatrix sigma_new(K, K);
  
  /*
   iterate over block pairs
   
   (r,s) with r <= s
   
   symmetric parameters
   */
  
  for (int r = 0; r < K; r++) {
    
    std::vector<int> idx_r = members[r];
    
    int nr = idx_r.size();
    
    for (int s = r; s < K; s++) {
      
      std::vector<int> idx_s = members[s];
      
      int ns = idx_s.size();
      
      /*
       sufficient statistics:
       
       N_rs = number of possible edges
       S_rs = number of active edges
       xvec = observed weights where A_ij = 1
       */
      
      int N_rs = 0;
      
      int S_rs = 0;
      
      std::vector<double> xvec;
      
      /*
       off-diagonal block
       */
      
      if (r < s) {
        
        N_rs = nr * ns;
        
        for (int ii = 0; ii < nr; ii++) {
          
          int i = idx_r[ii];
          
          for (int jj = 0; jj < ns; jj++) {
            
            int j = idx_s[jj];
            
            S_rs += A(i, j);
            
            if (A(i, j) == 1)
              xvec.push_back(X(i, j));
          }
        }
        
      }
      
      /*
       diagonal block
       */
      
      else {
        
        if (nr <= 1) {
          
          N_rs = 0;
          
          S_rs = 0;
          
        } else {
          
          N_rs = nr * (nr - 1) / 2;
          
          for (int ii = 0; ii < nr; ii++) {
            
            int i = idx_r[ii];
            
            for (int jj = ii + 1; jj < nr; jj++) {
              
              int j = idx_r[jj];
              
              S_rs += A(i, j);
              
              if (A(i, j) == 1)
                xvec.push_back(X(i, j));
            }
          }
        }
      }
      
      /*
       posterior update for Q_rs
       
       conjugate Beta posterior:
       
       Q_rs | A ~ Beta(prior + successes, prior + failures)
       
       diagonal and off-diagonal blocks
       have different priors
       */
      
      double Q_rs;
      
      if (r == s) {
        
        Q_rs =
          R::rbeta(
            alpha_prime + S_rs,
            beta_prime + (N_rs - S_rs)
          );
        
      } else {
        
        Q_rs =
          R::rbeta(
            alpha + S_rs,
            beta + (N_rs - S_rs)
          );
      }
      
      /*
       posterior update for Gaussian parameters
       
       based only on edges with A_ij = 1
       
       because:
       
       X_ij | A_ij = 0
       comes from null distribution
       N(0,1)
       */
      
      double sigma2_rs;
      
      double mu_rs;
      
      /*
       if no edges present
       
       posterior equals prior
       */
      
      if (S_rs == 0) {
        
        sigma2_rs =
          1.0 /
            R::rgamma(
              delta,
              1.0 / xi
            );
        
        mu_rs =
          R::rnorm(
            rou,
            std::sqrt(
              sigma2_rs / kappa
            )
          );
      }
      
      else {
        
        int S = xvec.size();
        
        /*
         compute sufficient statistics
         */
        
        double sum_x = 0.0;
        
        for (int t = 0; t < S; t++)
          sum_x += xvec[t];
        
        double xbar =
          sum_x / S;
        
        double SS = 0.0;
        
        for (int t = 0; t < S; t++) {
          
          SS +=
            (xvec[t] - xbar)
          *
            (xvec[t] - xbar);
        }
        
        /*
         Normal-Inverse-Gamma posterior update
         */
        
        double kappa_star =
          kappa + S;
        
        double rou_star =
          (kappa * rou + sum_x)
          /
            (kappa + S);
        
        double delta_star =
          delta + S / 2.0;
        
        double xi_star =
          xi
          + SS / 2.0
        + (kappa * S)
        /
        (2.0 * (kappa + S))
          *
            (xbar - rou)
          *
            (xbar - rou);
        
        sigma2_rs =
          1.0 /
            R::rgamma(
              delta_star,
              1.0 / xi_star
            );
        
        mu_rs =
          R::rnorm(
            rou_star,
            std::sqrt(
              sigma2_rs / kappa_star
            )
          );
      }
      
      /*
       store symmetric parameters
       */
      
      Q_new(r, s) = Q_rs;
      Q_new(s, r) = Q_rs;
      
      mu_new(r, s) = mu_rs;
      mu_new(s, r) = mu_rs;
      
      sigma_new(r, s) = sigma2_rs;
      sigma_new(s, r) = sigma2_rs;
    }
  }
  
  return Rcpp::List::create(
    
    Rcpp::Named("Q") = Q_new,
    
    Rcpp::Named("mu") = mu_new,
    
    Rcpp::Named("sigma") = sigma_new
  );
}