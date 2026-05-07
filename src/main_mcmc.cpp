#include "nsbm_header.h"

// [[Rcpp::depends(RcppArmadillo)]]

#include "utils.h"
#include "sg_sampler.h"
#include "qvalues.h"
#include "update_A.h"
#include "update_Q_mu_sigma.h"
#include "update_z_mfm.h"
#include "update_z_sg.h"

// [[Rcpp::export]]
Rcpp::List nsbm_mcmc_cpp(NumericMatrix X,
                         int iteration,
                         Nullable<List> hyperparameters = R_NilValue,
                         std::string method = "MFM",
                         double c0 = 1.96,
                         bool store_params = false,
                         bool store_Z = false,
                         int verbose_every = 1000) {
  
  /*
   ------------------------------------------------------------
   Main MCMC sampler for NSBM with either:
   
   method = "MFM"
   method = "SG"
   
   Stored objects:
   qval       -> stored as numeric matrix (m x (iteration+1)),
   where m = n(n-1)/2.
   
   Z, Q, mu, sigma are optional. Production simulation runs only need
   qval_chain for posterior graph inference, so skipping large parameter
   lists avoids repeated cloning.
   
   We do NOT store A anymore to reduce memory usage.
   ------------------------------------------------------------
   */
  
  int n = X.nrow();
  
  if (X.ncol() != n)
    stop("X must be a square matrix.");
  
  if (iteration < 1)
    stop("iteration must be >= 1.");
  
  /*
   ------------------------------------------------------------
   Construct default hyperparameters from large entries of X
   
   alt_vals = off-diagonal entries with |X_ij| > c0
   
   Used to initialize:
   xi   = empirical variance of large entries
   rou  = empirical mean absolute value of large entries
   ------------------------------------------------------------
   */
  std::vector<double> alt_vals;
  
  for (int i = 0; i < n; i++) {
    X(i, i) = 0.0;
    
    for (int j = i + 1; j < n; j++) {
      double xij = X(i, j);
      if (std::abs(xij) > c0)
        alt_vals.push_back(xij);
    }
  }
  
  if (alt_vals.size() == 0) {
    stop("No entries of X[upper.tri(X)] satisfy abs(Xij) > c0. Default hyperparameters undefined.");
  }
  
  double mean_abs_alt = 0.0;
  for (size_t i = 0; i < alt_vals.size(); i++)
    mean_abs_alt += std::abs(alt_vals[i]);
  mean_abs_alt /= (double) alt_vals.size();
  
  double mean_alt = 0.0;
  for (size_t i = 0; i < alt_vals.size(); i++)
    mean_alt += alt_vals[i];
  mean_alt /= (double) alt_vals.size();
  
  double var_alt = 0.0;
  if (alt_vals.size() > 1) {
    for (size_t i = 0; i < alt_vals.size(); i++) {
      var_alt += (alt_vals[i] - mean_alt) * (alt_vals[i] - mean_alt);
    }
    var_alt /= (double)(alt_vals.size() - 1);
  } else {
    var_alt = 1.0;
  }
  
  /*
   ------------------------------------------------------------
   Default hyperparameters
   ------------------------------------------------------------
   */
  double delta = 2.0;
  double xi = var_alt;
  double rou = mean_abs_alt;
  double kappa = 1.0;
  
  double alpha = 1.0;
  double beta = 2.0;
  double alpha_prime = 4.0;
  double beta_prime = 2.0;
  
  double gamma = 1.0;
  double lambda = 1.0;
  
  double a_sg = 2.0;
  double b_sg = 1.0;
  
  /*
   ------------------------------------------------------------
   Overwrite defaults if user provides hyperparameters
   ------------------------------------------------------------
   */
  if (hyperparameters.isNotNull()) {
    List hp(hyperparameters);
    
    if (hp.containsElementNamed("delta")) delta = as<double>(hp["delta"]);
    if (hp.containsElementNamed("xi")) xi = as<double>(hp["xi"]);
    if (hp.containsElementNamed("rou")) rou = as<double>(hp["rou"]);
    if (hp.containsElementNamed("kappa")) kappa = as<double>(hp["kappa"]);
    
    if (hp.containsElementNamed("alpha")) alpha = as<double>(hp["alpha"]);
    if (hp.containsElementNamed("beta")) beta = as<double>(hp["beta"]);
    if (hp.containsElementNamed("alpha_prime")) alpha_prime = as<double>(hp["alpha_prime"]);
    if (hp.containsElementNamed("beta_prime")) beta_prime = as<double>(hp["beta_prime"]);
    
    if (hp.containsElementNamed("gamma")) gamma = as<double>(hp["gamma"]);
    if (hp.containsElementNamed("lambda")) lambda = as<double>(hp["lambda"]);
    
    if (hp.containsElementNamed("a_sg")) a_sg = as<double>(hp["a_sg"]);
    if (hp.containsElementNamed("b_sg")) b_sg = as<double>(hp["b_sg"]);
  }
  
  /*
   ------------------------------------------------------------
   Precompute MFM normalizing constants if method = MFM
   ------------------------------------------------------------
   */
  NumericVector logVn;
  
  if (method == "MFM") {
    logVn = compute_logVn_cpp(n, gamma, lambda);
  } else if (method != "SG") {
    stop("method must be either 'MFM' or 'SG'.");
  }
  
  /*
   ------------------------------------------------------------
   Precompute vectorized upper triangle of X once
   
   This is reused in every q-value computation.
   ------------------------------------------------------------
   */
  NumericVector xvec = upper_tri_vec_cpp(X);
  
  /*
   Number of unique undirected edges
   */
  int m = xvec.size();
  
  /*
   ------------------------------------------------------------
   Initialization
   ------------------------------------------------------------
   */
  int K = 1;
  
  IntegerVector Z(n);
  for (int i = 0; i < n; i++)
    Z[i] = 1;
  
  NumericMatrix Q(K, K);
  Q(0, 0) = 0.8;
  
  NumericMatrix sigma(K, K);
  sigma(0, 0) = 1.0;
  
  NumericMatrix mu(K, K);
  mu(0, 0) = rou;
  
  /*
   Initialize latent adjacency matrix A
   */
  IntegerMatrix A(n, n);
  for (int i = 0; i < n; i++) {
    A(i, i) = 0;
    for (int j = i + 1; j < n; j++) {
      int aij = R::rbinom(1.0, 0.5);
      A(i, j) = aij;
      A(j, i) = aij;
    }
  }
  
  /*
   SG-specific parameter
   */
  double lambda_sg = 1.0;
  
  /*
   ------------------------------------------------------------
   Storage
   
   qval_chain is always kept because downstream code averages q-values
   after burn-in to infer A over multiple alpha levels.
   ------------------------------------------------------------
   */
  IntegerMatrix Z_chain;
  if (store_Z)
    Z_chain = IntegerMatrix(n, iteration + 1);

  NumericMatrix qval_chain(m, iteration + 1);
  
  List Q_list;
  List mu_list;
  List sigma_list;
  if (store_params) {
    Q_list = List(iteration + 1);
    mu_list = List(iteration + 1);
    sigma_list = List(iteration + 1);
  }
  
  /*
   Store initial values
   */
  if (store_Z) {
    for (int i = 0; i < n; i++)
      Z_chain(i, 0) = Z[i];
  }
  
  if (store_params) {
    Q_list[0] = clone(Q);
    mu_list[0] = clone(mu);
    sigma_list[0] = clone(sigma);
  }
  
  /*
   Compute initial q-values
   */
  List theta0 = list_theta_cpp(Q, mu, sigma, Z);
  NumericVector qval0 = qvalues_from_vec_gauss_fast_cpp(xvec, Z, theta0);
  
  for (int k = 0; k < m; k++)
    qval_chain(k, 0) = qval0[k];
  
  /*
   Store lambda_sg only when using SG
   */
  List lambda_sg_list;
  if (method == "SG" && store_params) {
    lambda_sg_list = List(iteration + 1);
    lambda_sg_list[0] = lambda_sg;
  }
  
  /*
   ------------------------------------------------------------
   Main MCMC loop
   ------------------------------------------------------------
   */
  for (int it = 0; it < iteration; it++) {
    
    if (verbose_every > 0 && (it + 1) % verbose_every == 0) {
      Rcout << (it + 1) << std::endl;
    }
    
    /*
     Step 1: update latent adjacency A
     */
    A = update_A_cpp(X, Z, Q, mu, sigma);
    
    /*
     Step 2: update cluster labels Z
     */
    if (method == "MFM") {
      
      List outZ = update_z_mfm_cpp(
        Z, X, A, Q, mu, sigma, logVn,
        gamma, alpha, beta, rou, kappa, delta, xi
      );
      
      Z = as<IntegerVector>(outZ["Z"]);
      Q = as<NumericMatrix>(outZ["Q"]);
      mu = as<NumericMatrix>(outZ["mu"]);
      sigma = as<NumericMatrix>(outZ["sigma"]);
      
    } else {
      
      List outZ = update_z_sg_cpp(
        Z, X, A, Q, mu, sigma,
        lambda_sg, a_sg, b_sg,
        alpha, beta, rou, kappa, delta, xi
      );
      
      Z = as<IntegerVector>(outZ["Z"]);
      Q = as<NumericMatrix>(outZ["Q"]);
      mu = as<NumericMatrix>(outZ["mu"]);
      sigma = as<NumericMatrix>(outZ["sigma"]);
      lambda_sg = as<double>(outZ["lambda_sg"]);
    }
    
    /*
     Step 3: update block parameters Q, mu, sigma
     */
    List out_par = update_Q_mu_sigma_cpp(
      Z, X, A,
      alpha, beta, alpha_prime, beta_prime,
      rou, kappa, delta, xi
    );
    
    Q = as<NumericMatrix>(out_par["Q"]);
    mu = as<NumericMatrix>(out_par["mu"]);
    sigma = as<NumericMatrix>(out_par["sigma"]);
    
    /*
     Step 4: compute q-values at current iteration
     */
    List theta = list_theta_cpp(Q, mu, sigma, Z);
    NumericVector qval = qvalues_from_vec_gauss_fast_cpp(xvec, Z, theta);
    
    /*
     Step 5: store current state
     */
    if (store_Z) {
      for (int i = 0; i < n; i++)
        Z_chain(i, it + 1) = Z[i];
    }
    
    for (int k = 0; k < m; k++)
      qval_chain(k, it + 1) = qval[k];
    
    if (store_params) {
      Q_list[it + 1] = clone(Q);
      mu_list[it + 1] = clone(mu);
      sigma_list[it + 1] = clone(sigma);
    }
    
    if (method == "SG" && store_params) {
      lambda_sg_list[it + 1] = lambda_sg;
    }
  }
  
  /*
   ------------------------------------------------------------
   Return output
   
   Z and qval are now matrices.
   A is no longer returned.
   ------------------------------------------------------------
   */
  List out = List::create(Named("qval_chain") = qval_chain);
  
  if (store_Z)
    out["Z_chain"] = Z_chain;
  
  if (store_params) {
    out["Q_list"] = Q_list;
    out["mu_list"] = mu_list;
    out["sigma_list"] = sigma_list;
    
    if (method == "SG")
      out["lambda_sg_list"] = lambda_sg_list;
  }
  
  return out;
}
