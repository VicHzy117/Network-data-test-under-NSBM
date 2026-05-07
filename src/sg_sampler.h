#include "nsbm_header.h"

/*
 ------------------------------------------------------------
 Unnormalized log-density of the Stirling-Gamma distribution.
 
 log f(x) ∝ (a - 1) log x - b [ log Γ(x + m) - log Γ(x) ]
 
 No normalizing constant is needed because we use rejection sampling.
 
 Parameters:
 a, b : shape parameters
 m    : positive integer parameter from MFM prior
 x    : positive continuous variable
 ------------------------------------------------------------
 */
double log_pdf_Stirgamma(double x, double a, double b, int m) {
  return (a - 1.0) * std::log(x) - b * (std::lgamma(x + m) - std::lgamma(x));
}


/*
 ------------------------------------------------------------
 Golden section search to locate the mode of the log density.
 
 Goal:
 x* = argmax_x log f(x)
 
 The Stirling-Gamma density does not have a closed-form mode,
 so we use derivative-free optimization.
 
 Golden section search:
 robust and stable for unimodal functions.
 ------------------------------------------------------------
 */
double golden_max_logpdf(double a, double b, int m,
                         double lower, double upper,
                         double tol, int maxit) {
  
  double gr = (std::sqrt(5.0) + 1.0) / 2.0;
  
  double c = upper - (upper - lower) / gr;
  double d = lower + (upper - lower) / gr;
  
  double fc = log_pdf_Stirgamma(c, a, b, m);
  double fd = log_pdf_Stirgamma(d, a, b, m);
  
  int iter = 0;
  
  while ((upper - lower) > tol && iter < maxit) {
    
    if (fc > fd) {
      
      upper = d;
      d = c;
      fd = fc;
      
      c = upper - (upper - lower) / gr;
      fc = log_pdf_Stirgamma(c, a, b, m);
      
    } else {
      
      lower = c;
      c = d;
      fc = fd;
      
      d = lower + (upper - lower) / gr;
      fd = log_pdf_Stirgamma(d, a, b, m);
    }
    
    iter++;
  }
  
  return 0.5 * (lower + upper);
}


/*
 ------------------------------------------------------------
 Objective function used to compute rejection sampling constant.
 
 We construct proposal:
 
 x = s * U2 / U1
 
 To ensure correctness, we need:
 
 s >= sup_x x sqrt(f(x) / f(x*))
 
 We maximize:
 
 log x + 0.5 [ log f(x) - log f(x*) ]
 ------------------------------------------------------------
 */
double log_ratio_objective(double x, double a, double b, int m, double fx_star) {
  
  if (x <= 0.0)
    return R_NegInf;
  
  return std::log(x)
    + 0.5 * (log_pdf_Stirgamma(x, a, b, m) - fx_star);
}


/*
 ------------------------------------------------------------
 Golden search to compute optimal rejection constant.
 
 Find:
 
 x_s = argmax log_ratio_objective(x)
 
 Then:
 
 s = exp(max value)
 
 This determines the envelope scaling constant
 used in rejection sampling.
 ------------------------------------------------------------
 */
double golden_max_logratio(double a, double b, int m, double fx_star,
                           double lower, double upper,
                           double tol, int maxit) {
  
  double gr = (std::sqrt(5.0) + 1.0) / 2.0;
  
  double c = upper - (upper - lower) / gr;
  double d = lower + (upper - lower) / gr;
  
  double fc = log_ratio_objective(c, a, b, m, fx_star);
  double fd = log_ratio_objective(d, a, b, m, fx_star);
  
  int iter = 0;
  
  while ((upper - lower) > tol && iter < maxit) {
    
    if (fc > fd) {
      
      upper = d;
      d = c;
      fd = fc;
      
      c = upper - (upper - lower) / gr;
      fc = log_ratio_objective(c, a, b, m, fx_star);
      
    } else {
      
      lower = c;
      c = d;
      fc = fd;
      
      d = lower + (upper - lower) / gr;
      fd = log_ratio_objective(d, a, b, m, fx_star);
    }
    
    iter++;
  }
  
  return 0.5 * (lower + upper);
}


/*
 ------------------------------------------------------------
 Compute tuning quantities required for rejection sampling.
 
 Steps:
 
 1. Find the mode:
 x_star = argmax log f(x)
 
 2. Compute optimal envelope constant:
 s = sup_x x sqrt(f(x) / f(x_star))
 
 Outputs:
 x_star   : mode of density
 fx_star  : log density at mode
 x_s      : maximizer of ratio objective
 s        : rejection scaling constant
 
 Constraint:
 1 < a/b < m
 
 Otherwise the Stirling-Gamma density is not proper.
 ------------------------------------------------------------
 */
Rcpp::List sg_tuning_cpp(double a, double b, int m,
                         double upper,
                         double tol,
                         int maxit) {
  
  if (a <= 0.0 || b <= 0.0)
    stop("a and b must be positive.");
  
  if (m < 2)
    stop("m must be >= 2.");
  
  if (!(a / b > 1.0 && a / b < m)) {
    stop("Need 1 < a/b < m for a proper Stirling-gamma.");
  }
  
  if (upper <= 0.0) {
    upper = std::max(50.0, 10.0 * a / b);
  }
  
  double lower = 1e-10;
  
  double x_star =
    golden_max_logpdf(a, b, m, lower, upper, tol, maxit);
  
  double fx_star =
    log_pdf_Stirgamma(x_star, a, b, m);
  
  double x_s =
    golden_max_logratio(a, b, m, fx_star,
                        lower, upper, tol, maxit);
  
  double s =
    std::exp(log_ratio_objective(x_s, a, b, m, fx_star));
  
  return List::create(
    Named("x_star") = x_star,
    Named("fx_star") = fx_star,
    Named("x_s") = x_s,
    Named("s") = s
  );
}


/*
 ------------------------------------------------------------
 Generate samples from Stirling-Gamma using rejection sampling.
 
 Algorithm:
 
 repeat:
 
 U1, U2 ~ Uniform(0,1)
 
 proposal:
 x = s * U2 / U1
 
 accept if:
 
 log(U1) <
 0.5 [ log f(x) - log f(x*) ]
 
 Advantages:
 - no need for normalization constant
 - stable for MFM prior sampling
 
 Returns:
 NumericVector of size nsample
 ------------------------------------------------------------
 */
NumericVector rStirgamma_cpp(int nsample,
                             double a,
                             double b,
                             int m,
                             double upper,
                             double tol,
                             int maxit) {
  
  if (nsample < 0)
    stop("nsample must be nonnegative.");
  
  if (nsample == 0)
    return NumericVector(0);
  
  List tune =
    sg_tuning_cpp(a, b, m, upper, tol, maxit);
  
  double s =
    as<double>(tune["s"]);
  
  double fx_star =
    as<double>(tune["fx_star"]);
  
  NumericVector samples(nsample);
  
  NumericVector UV(2);
  
  for (int i = 0; i < nsample; i++) {
    
    int accepted = 0;
    
    double x = 0.0;
    
    while (accepted == 0) {
      
      UV = runif(2);
      
      if (UV[0] <= 0.0)
        continue;
      
      x = s * UV[1] / UV[0];
      
      if (std::log(UV[0]) <
        0.5 * (log_pdf_Stirgamma(x, a, b, m) - fx_star)) {
        
        samples[i] = x;
        
        accepted = 1;
      }
    }
  }
  
  return samples;
}