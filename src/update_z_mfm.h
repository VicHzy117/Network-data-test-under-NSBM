#include "nsbm_header.h"

/*
 Update cluster assignment Z under MFM-SBM model.
 
 Model components:
 A_ij : binary adjacency indicator
 X_ij : edge weight when A_ij = 1
 Q    : block connection probability matrix
 mu   : mean of Gaussian edge weights
 sigma: variance of Gaussian edge weights 
 
 Prior:
 Q_rs ~ Beta(alpha, beta)
 mu_rs | sigma_rs ~ Normal(rou, sigma_rs / kappa)
 sigma_rs ~ Inv-Gamma(delta, xi)
  
 MFM prior:
 cluster weights include term logVn[K] - logVn[K-1]
  
 Strategy:
 Gibbs update for each node i:
 1. remove node i from its cluster
 2. compute probability of assigning i to:
 (a) existing clusters
 (b) a new cluster 
 3. sample new assignment
 4. if new cluster selected, expand parameter matrices
 */

Rcpp::List update_z_mfm_cpp(
    IntegerVector Z,
    NumericMatrix X,
    IntegerMatrix A,
    NumericMatrix Q,
    NumericMatrix mu,
    NumericMatrix sigma,
    NumericVector logVn,
    double gamma,
    double alpha,
    double beta,
    double rou,
    double kappa,
    double delta,
    double xi 
) {
   
  int n = Z.size();
   
  /*
   Ensure diagonal elements do not contribute likelihood.
   Self edges are not allowed in SBM.
   */ 
  for (int i = 0; i < n; i++) {
    A(i,i) = 0;
    X(i,i) = 0.0;
  } 
  
  /*
   Relabel clusters to be contiguous:
   labels ∈ {1,...,K}
    
   This avoids label gaps after cluster deletion.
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
   Count number of nodes in each cluster
   */ 
  IntegerVector nc(K);
   
  for (int i = 0; i < n; i++)
    nc[ Z[i]-1 ]++; 
  
  /*
   Subset parameter matrices to active clusters only
   */ 
  NumericMatrix Q_sub(K,K);
  NumericMatrix mu_sub(K,K);
  NumericMatrix sigma_sub(K,K);
  
  for (int r = 0; r < K; r++) {
    
    for (int s = 0; s < K; s++) {
      
      Q_sub(r,s)     = Q( labs[r]-1 , labs[s]-1 );
      mu_sub(r,s)    = mu( labs[r]-1 , labs[s]-1 );
      sigma_sub(r,s) = sigma( labs[r]-1 , labs[s]-1 );
      
    }
  }
  
  Q     = Q_sub;
  mu    = mu_sub;
  sigma = sigma_sub;
  
  
  /*
   Precompute log density for zero edges:
   
   X_ij | A_ij = 0  ~ Normal(0,1)
   
   Used when there is no connection.
   */
  NumericMatrix logphi0(n,n);
  
  for (int i = 0; i < n; i++) {
    
    for (int j = 0; j < n; j++) {
      
      logphi0(i,j) =
        R::dnorm(
          X(i,j),
          0.0,
          1.0,
          1   // return log density
        );
      
    }
  }
  
  double logB_ab = R::lbeta(alpha, beta);
  
  
  /*
   Gibbs update each node sequentially
   */
  for (int i = 0; i < n; i++) {
    
    int z_old = Z[i];
    
    /*
     temporarily remove node i
     */
    Z[i] = NA_INTEGER;
    
    nc[z_old-1]--;
    
    
    /*
     If cluster becomes empty after removal,
     delete cluster and shrink parameter matrices.
     */
    if ( nc[z_old-1] == 0 ) {
      
      int K_old = K;
      
      int drop = z_old-1;
      
      NumericMatrix Q2(K_old-1,K_old-1);
      NumericMatrix mu2(K_old-1,K_old-1);
      NumericMatrix sigma2(K_old-1,K_old-1);
      
      IntegerVector nc2(K_old-1);
      
      int rr = 0;
      
      for (int r = 0; r < K_old; r++) {
        
        if (r == drop) continue;
        
        nc2[rr] = nc[r];
        
        int ss = 0;
        
        for (int s = 0; s < K_old; s++) {
          
          if (s == drop) continue;
          
          Q2(rr,ss)     = Q(r,s);
          mu2(rr,ss)    = mu(r,s);
          sigma2(rr,ss) = sigma(r,s);
          
          ss++;
          
        }
        
        rr++;
        
      }
      
      Q     = Q2;
      mu    = mu2;
      sigma = sigma2;
      
      nc = nc2;
      
      K = K_old-1;
      
      
      /*
       shift cluster labels after deletion
       */
      for (int j = 0; j < n; j++) {
        
        if ( Z[j] != NA_INTEGER && Z[j] > z_old )
          
          Z[j]--;
        
      }
      
    }
    
    
    /*
     compute log probability of assigning i
     to each existing cluster
     */
    NumericVector logw_exist(K, R_NegInf);
    
    for (int c = 0; c < K; c++) {
      
      double lw = std::log(gamma + nc[c]);
      
      
      for (int j = 0; j < n; j++) {
        
        if (j == i) continue;
        
        if (Z[j] == NA_INTEGER) continue;
        
        
        int zj  = Z[j]-1;
        
        int Aij = A(i,j);
        
        double Xij = X(i,j);
        
        
        /*
         Bernoulli likelihood for adjacency
         */
        double p = Q(c,zj);
        
        lw += R::dbinom(Aij, 1.0, p, 1);
        
        
        /*
         conditional Gaussian likelihood
         */
        if (Aij == 0) {
          
          lw += logphi0(i,j);
          
        } else {
          
          lw += R::dnorm(
            
            Xij,
            
            mu(c,zj),
            
            std::sqrt( sigma(c,zj) ),
            
            1
            
          );
          
        }
        
      }
      
      logw_exist[c] = lw;
      
    }
    
    
    
    /*
     probability of forming a new cluster
     
     includes MFM prior correction term
     */
    double logw_new =
      
      std::log(gamma)
      
      +
        
        ( logVn[K] - logVn[K-1] );
    
    
    
    /*
     integrate out parameters for new cluster
     using conjugate priors
     */
    for (int c = 0; c < K; c++) {
      
      /*
       nodes currently in cluster c
       */
      std::vector<int> idx_c;
      
      for (int j = 0; j < n; j++) {
        
        if (Z[j] == c+1)
          
          idx_c.push_back(j);
        
      }
      
      int nc_c = idx_c.size();
      
      
      /*
       number of edges between node i
       and cluster c
       */
      int Sic = 0;
      
      for (int t = 0; t < nc_c; t++)
        
        Sic += A(i, idx_c[t]);
      
      
      /*
       Beta-Binomial marginal likelihood
       */
      logw_new +=
        
        R::lbeta(alpha + Sic,
                 beta  + nc_c - Sic)
        
        -
          
          logB_ab;
      
      
      
      /*
       likelihood contribution when A_ij=0
       */
      for (int t = 0; t < nc_c; t++) {
        
        int j = idx_c[t];
        
        if (A(i,j) == 0)
          
          logw_new += logphi0(i,j);
        
      }
      
      
      
      /*
       Normal-Inverse-Gamma marginal likelihood
       for edge weights when A_ij=1
       */
      if (Sic > 0) {
        
        std::vector<double> xvec;
        
        for (int t = 0; t < nc_c; t++) {
          
          int j = idx_c[t];
          
          if (A(i,j)==1)
            
            xvec.push_back(X(i,j));
          
        }
        
        int S = xvec.size();
        
        double xbar = 0.0;
        
        for (int t = 0; t < S; t++)
          
          xbar += xvec[t];
        
        xbar /= S;
        
        
        double SS = 0.0;
        
        for (int t = 0; t < S; t++)
          
          SS += (xvec[t]-xbar)*(xvec[t]-xbar);
        
        
        
        logw_new +=
          
          (-S/2.0)*std::log(2*M_PI)
          
          +
            
            0.5*std::log(
                
                kappa/(kappa+S)
          
            )
          
          +
            
            std::lgamma(delta+S/2.0)
          
          -
            
            std::lgamma(delta)
          
          +
            
            delta*std::log(xi)
          
          -
            
            (delta+S/2.0)
          
          *
            
            std::log(
              
              xi
              
              +
                
                0.5*SS
        
        +
          
          (kappa*S/(2*(kappa+S)))
          
          *
            
            (xbar-rou)*(xbar-rou)
          
            );
        
      }
      
    }
    
    
    
    /*
     normalize probabilities
     */
    NumericVector logw(K+1);
    
    for (int c = 0; c < K; c++)
      
      logw[c] = logw_exist[c];
    
    logw[K] = logw_new;
    
    
    double mmax = max(logw);
    
    NumericVector w(K+1);
    
    double wsum = 0;
    
    for (int c = 0; c < K+1; c++) {
      
      w[c] = std::exp(logw[c]-mmax);
      
      wsum += w[c];
      
    }
    
    NumericVector probs(K+1);
    
    for (int c = 0; c < K+1; c++)
      
      probs[c] = w[c]/wsum;
    
    
    
    /*
     sample new cluster assignment
     */
    double u = R::runif(0,1);
    
    double cumprob = 0;
    
    int choice = K;
    
    for (int c = 0; c < K+1; c++) {
      
      cumprob += probs[c];
      
      if (u <= cumprob) {
        
        choice = c;
        
        break;
        
      }
      
    }
    
    
    
    int z_new;
    
    /*
     assign to existing cluster
     */
    if (choice < K) {
      
      z_new = choice+1;
      
    }
    
    /*
     create new cluster
     */
    else {
      
      z_new = K+1;
      
      
      NumericMatrix Q_star(K+1,K+1);
      
      NumericMatrix mu_star(K+1,K+1);
      
      NumericMatrix sigma_star(K+1,K+1);
      
      
      /*
       copy old parameters
       */
      for (int r = 0; r < K; r++) {
        
        for (int s = 0; s < K; s++) {
          
          Q_star(r,s)     = Q(r,s);
          
          mu_star(r,s)    = mu(r,s);
          
          sigma_star(r,s) = sigma(r,s);
          
        }
      }
      
      
      
      /*
       sample parameters for new cluster
       */
      for (int s = 0; s < K+1; s++) {
        
        double q_new = R::rbeta(alpha,beta);
        
        Q_star(K,s) = q_new;
        
        Q_star(s,K) = q_new;
        
        
        double sigma2_new =
          
          1.0 /
            
            R::rgamma(delta, 1.0/xi);
        
        
        sigma_star(K,s) = sigma2_new;
        
        sigma_star(s,K) = sigma2_new;
        
        
        double mu_new =
          
          R::rnorm(
            
            rou,
            
            std::sqrt(
              
              sigma2_new/kappa
        
            )
          
          );
        
        mu_star(K,s) = mu_new;
        
        mu_star(s,K) = mu_new;
        
      }
      
      
      
      Q     = Q_star;
      
      mu    = mu_star;
      
      sigma = sigma_star;
      
      
      
      IntegerVector nc_new(K+1);
      
      for (int c = 0; c < K; c++)
        
        nc_new[c] = nc[c];
      
      nc_new[K] = 0;
      
      nc = nc_new;
      
      K = K+1;
      
    }
    
    
    
    Z[i] = z_new;
    
    nc[z_new-1]++;
    
  }
  
  
  
  /*
   return updated parameters
   */
  return Rcpp::List::create(
    
    Rcpp::Named("Z") = Z,
    
    Rcpp::Named("Q") = Q,
    
    Rcpp::Named("mu") = mu,
    
    Rcpp::Named("sigma") = sigma
  
  );
  
}