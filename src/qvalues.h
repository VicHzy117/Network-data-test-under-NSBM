#include "nsbm_header.h"

/*
 ------------------------------------------------------------
 Map block pair (q,l) with q <= l to 1-based linear index.
 
 Block pairs are stored in triangular order:
 
 (1,1)
 (1,2) (2,2)
 (1,3) (2,3) (3,3)
 ...
 
 Total number of block pairs:
 Q(Q+1)/2
 
 Example:
 Q = 3
 
 index:
 (1,1) -> 1
 (1,2) -> 2
 (2,2) -> 3
 (1,3) -> 4
 (2,3) -> 5
 (3,3) -> 6
 
 Used to access parameters w, mu, sigma.
 ------------------------------------------------------------
 */
int blockpair_index_1based(int q, int l, int Q) {
  
  if (q > l)
    std::swap(q, l);
  
  /*
   theta$w and theta$nu are stored in q-major upper-triangular order:
   (1,1), (1,2), ..., (1,Q), (2,2), ..., (Q,Q).
   */
  int before_q = (q - 1) * (Q + 1) - (q - 1) * q / 2;
  return before_q + (l - q + 1);
}


/*
 ------------------------------------------------------------
 Compute local false discovery rates (ℓ-values)
 
 ℓ_ij = P(A_ij = 0 | data)
 
 Model:
 edge value X_ij comes from mixture:
 
 f(x) = w_ql N(mu_ql, sigma_ql)
 + (1-w_ql) N(mu0, sigma0)
 
 ℓ-value = posterior prob edge absent
 
 This function uses vectorized upper-triangle representation
 to avoid repeated matrix indexing.
 
 INPUT:
 dataVec : vectorized upper triangle of adjacency matrix
 Z       : cluster labels
 theta   : model parameters
 
 OUTPUT:
 vector of ℓ-values for each edge
 
 COMPLEXITY:
 O(n²)
 ------------------------------------------------------------
 */
NumericVector lvaluesNSBM_gauss_fast_cpp(NumericVector dataVec,
                                         IntegerVector Z,
                                         List theta) {
  
  int n = Z.size();
  
  NumericVector w = theta["w"];
  NumericVector nu0 = theta["nu0"];
  NumericMatrix nu = theta["nu"];
  NumericVector pi = theta["pi"];
  
  int Q = pi.size();
  
  int m = n * (n - 1) / 2;
  
  if (dataVec.size() != m)
    stop("Length of dataVec does not match number of undirected node pairs.");
  
  double mu0 = nu0[0];
  double sigma0 = nu0[1];
  
  NumericVector lval(m);
  
  int idx = 0;
  
  for (int i = 0; i < n - 1; i++) {
    
    int zi = Z[i];
    
    if (zi < 1 || zi > Q)
      stop("Z must contain labels in 1,...,Q.");
    
    for (int j = i + 1; j < n; j++) {
      
      int zj = Z[j];
      
      if (zj < 1 || zj > Q)
        stop("Z must contain labels in 1,...,Q.");
      
      int ind =
        blockpair_index_1based(zi, zj, Q);
      
      double wij =
        w[ind - 1];
      
      double mu1 =
        nu(ind - 1, 0);
      
      double sigma1 =
        nu(ind - 1, 1);
      
      double x =
        dataVec[idx];
      
      double f0 =
        R::dnorm(x, mu0, sigma0, 0);
      
      double f1 =
        R::dnorm(x, mu1, sigma1, 0);
      
      double part_f0 =
        f0 * (1.0 - wij);
      
      lval[idx] =
        part_f0 / (f1 * wij + part_f0);
      
      idx++;
    }
  }
  
  return lval;
}


/*
 ------------------------------------------------------------
 Compute q_delta(t) quantities for MFDR procedure.
 
 For each block pair (q,l), we compute:
 
 P(ℓ_ij <= t | A_ij = 0)
 P(ℓ_ij <= t | A_ij = 1)
 
 These probabilities are derived analytically
 using Gaussian densities.
 
 INPUT:
 theta
 ind     : block pair index
 t       : vector of ℓ thresholds
 
 OUTPUT:
 matrix:
 col 0 = null probability
 col 1 = alternative probability
 
 COMPUTATIONAL BOTTLENECK:
 repeated evaluation of normal CDF
 ------------------------------------------------------------
 */
NumericMatrix q_delta_ql_gauss_cpp(List theta,
                                   int ind,
                                   NumericVector t) {
  
  NumericVector nu0 = theta["nu0"];
  NumericMatrix nu = theta["nu"];
  NumericVector w = theta["w"];
  
  double mu0 = nu0[0];
  double sigma0 = nu0[1];
  
  double mu =
    nu(ind - 1, 0);
  
  double sigma =
    nu(ind - 1, 1);
  
  double w_ind =
    w[ind - 1];
  
  int nb_t = t.size();
  
  NumericMatrix res(nb_t, 2);
  
  double a =
    1.0/(sigma*sigma)
    - 1.0/(sigma0*sigma0);
  
  double b =
  -2.0 * (
      mu/(sigma*sigma)
    - mu0/(sigma0*sigma0)
  );
  
  for (int i = 0; i < nb_t; i++) {
    
    if (t[i] == 1.0) {
      
      res(i,0) = 1.0;
      res(i,1) = 1.0;
      
      continue;
    }
    
    if (!(t[i] > 0.0 && t[i] < 1.0))
      continue;
    
    double cVal =
      mu*mu/(sigma*sigma)
      - mu0*mu0/(sigma0*sigma0)
      + 2.0 * std::log(
          (sigma/sigma0)
      * (1.0/w_ind - 1.0)
      * (1.0/t[i] - 1.0)
      );
    
    /*
     quadratic inequality
     determines interval of x
     where ℓ(x) <= t
     */
    
    if (a != 0.0) {
      
      if (a < 0.0) {
        
        res(i,0) += 1.0;
        res(i,1) += 1.0;
      }
      
      double disc =
        b*b - 4.0*a*cVal;
      
      if (disc > 0.0) {
        
        double sq =
          std::sqrt(
            std::max(0.0, disc)
          );
        
        double z1 =
          (-b + sq)/(2.0*a);
        
        double z2 =
          (-b - sq)/(2.0*a);
        
        res(i,1) +=
          R::pnorm(z1, mu, sigma, 1, 0)
          - R::pnorm(z2, mu, sigma, 1, 0);
        
        res(i,0) +=
        R::pnorm(z1, mu0, sigma0, 1, 0)
          - R::pnorm(z2, mu0, sigma0, 1, 0);
      }
      
    } else {
      
      if (b != 0.0) {
        
        double cutoff =
          -cVal/b;
          
          if (b < 0.0) {
            
            res(i,1) =
              1.0 - R::pnorm(cutoff, mu, sigma, 1, 0);
            
            res(i,0) =
              1.0 - R::pnorm(cutoff, mu0, sigma0, 1, 0);
            
          } else {
            
            res(i,1) =
              R::pnorm(cutoff, mu, sigma, 1, 0);
            
            res(i,0) =
              R::pnorm(cutoff, mu0, sigma0, 1, 0);
          }
          
      } else {
        
        double val =
          (t[i] >= 1.0 - w_ind) ? 1.0 : 0.0;
        
        res(i,0) = val;
        res(i,1) = val;
      }
    }
  }
  
  return res;
}


/*
 ------------------------------------------------------------
 Compute q-values using MFDR formula.
 
 q-value definition:
 
 q_ij = MFDR(ℓ_ij)
 
 This requires integrating mixture probabilities
 over all block pairs.
 
 DOUBLE LOOP over blocks:
 O(Q²)
 
 INNER LOOP over edges:
 O(n²)
 
 TOTAL complexity per iteration:
 O(Q² n²)
 
 THIS IS THE MAIN SLOW PART
 ------------------------------------------------------------
 */
NumericVector qvaluesNSBM_gauss_fast_cpp(NumericVector dataVec,
                                         IntegerVector Z,
                                         List theta,
                                         NumericVector lvalues) {
  
  NumericVector pi = theta["pi"];
  NumericVector w = theta["w"];
  
  int Q = pi.size();
  
  int m = dataVec.size();
  
  if (lvalues.size() != m)
    stop("Length mismatch.");
  
  NumericVector num(m);
  NumericVector den(m);
  NumericVector result(m);
  
  int ind = 0;
  
  for (int q = 0; q < Q; q++) {
    
    for (int l = q; l < Q; l++) {
      
      ind++;
      
      NumericMatrix q01 =
        q_delta_ql_gauss_cpp(
          theta,
          ind,
          lvalues
        );
      
      double f =
        1.0 + (q != l);
      
      double pi_factor =
        pi[q] * pi[l];
      
      double w_ind =
        w[ind - 1];
      
      double coeff_num =
        f * (1.0 - w_ind) * pi_factor;
      
      double coeff_den =
        f * w_ind * pi_factor;
      
      for (int k = 0; k < m; k++) {
        
        num[k] +=
          coeff_num * q01(k,0);
        
        den[k] +=
          coeff_den * q01(k,1);
      }
    }
  }
  
  for (int k = 0; k < m; k++) {
    
    double denom =
      den[k] + num[k];
    
    if (denom != 0.0)
      result[k] =
        num[k]/denom;
  }
  
  return result;
}


/*
 ------------------------------------------------------------
 Wrapper:
 
 compute ℓ-values
 then convert to q-values
 ------------------------------------------------------------
 */
NumericVector qvalues_from_vec_gauss_fast_cpp(NumericVector dataVec,
                                              IntegerVector Z,
                                              List theta) {
  
  NumericVector lval =
    lvaluesNSBM_gauss_fast_cpp(
      dataVec,
      Z,
      theta
    );
  
  NumericVector qval =
    qvaluesNSBM_gauss_fast_cpp(
      dataVec,
      Z,
      theta,
      lval
    );
  
  return qval;
}


/*
 ------------------------------------------------------------
 Convert MCMC parameters into theta list.
 
 INPUT:
 
 Q       connection probabilities
 mu      block means
 sigma   block variances
 Z       cluster labels
 
 OUTPUT:
 
 theta = {
 pi    cluster proportions
 w     block connection probs
 nu0   null distribution parameters
 nu    alternative parameters
 }
 
 nu stored as:
 
 column 1 = mean
 column 2 = std dev
 
 upper triangle storage
 ------------------------------------------------------------
 */
Rcpp::List list_theta_cpp(const NumericMatrix& Q,
                          const NumericMatrix& mu,
                          const NumericMatrix& sigma,
                          const IntegerVector& Z) {
  
  int n = Z.size();
  
  if (n == 0)
    stop("Z empty");
  
  int K =
    Rcpp::max(Z);
  
  if (K <= 0)
    stop("Z must be positive integers.");
  
  if (Q.nrow() != K || Q.ncol() != K ||
      mu.nrow() != K || mu.ncol() != K ||
      sigma.nrow() != K || sigma.ncol() != K)
    stop("dimension mismatch");
  
  /*
   compute cluster proportions
   */
  
  NumericVector counts(K);
  
  for (int i = 0; i < n; i++) {
    
    int zi = Z[i];
    
    if (zi < 1 || zi > K)
      stop("Z out of range");
    
    counts[zi-1] += 1.0;
  }
  
  NumericVector pi =
    counts / n;
  
  /*
   convert block matrices into
   triangular vector form
   */
  
  int m =
    K*(K+1)/2;
  
  NumericVector w(m);
  
  NumericMatrix nu(m,2);
  
  int idx = 0;
  
  for (int j = 0; j < K; j++) {
    
    for (int i = j; i < K; i++) {
      
      w[idx] =
        Q(i,j);
      
      nu(idx,0) =
        mu(i,j);
      
      if (sigma(i,j) < 0)
        stop("negative variance");
      
      nu(idx,1) =
        std::sqrt(
          sigma(i,j)
        );
      
      idx++;
    }
  }
  
  /*
   null distribution parameters
   
   currently fixed:
   N(0,1)
   */
  
  NumericVector nu0 =
    NumericVector::create(
      0.0,
      1.0
    );
  
  return List::create(
    
    Named("pi") = pi,
    
    Named("w") = w,
    
    Named("nu0") = nu0,
    
    Named("nu") = nu
  );
}
