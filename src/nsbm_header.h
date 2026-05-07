#ifndef NSBM_HEADER_H
#define NSBM_HEADER_H

#include <RcppArmadillo.h>
#include <iostream>
#include <limits>
#include <cmath>
#include <algorithm>
#include <vector>

using namespace arma;
using namespace Rcpp;

// ---------- utils ----------
NumericVector upper_tri_vec_cpp(NumericMatrix X);
arma::vec rinvgamma1_cpp(const int n,
                         const double shape,
                         const double rate);
arma::vec compute_logVn_cpp(const int n,
                            const double gamma,
                            const double lambda,
                            const double tail_prob = 1e-12);

// ---------- SG sampler ----------
double log_pdf_Stirgamma(double x, double a, double b, int m);
Rcpp::List sg_tuning_cpp(double a, double b, int m,
                         double upper = -1.0,
                         double tol = 1e-8,
                         int maxit = 500);
NumericVector rStirgamma_cpp(int nsample,
                             double a,
                             double b,
                             int m,
                             double upper = -1.0,
                             double tol = 1e-8,
                             int maxit = 500);

// ---------- qvalue ----------
Rcpp::List list_theta_cpp(const NumericMatrix& Q,
                          const NumericMatrix& mu,
                          const NumericMatrix& sigma,
                          const IntegerVector& Z);

NumericVector qvalues_from_vec_gauss_fast_cpp(NumericVector dataVec,
                                              IntegerVector Z,
                                              List theta);

// ---------- updates ----------
IntegerMatrix update_A_cpp(NumericMatrix X,
                           IntegerVector Z,
                           NumericMatrix Q,
                           NumericMatrix mu,
                           NumericMatrix sigma);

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
                                 double xi);

Rcpp::List update_z_mfm_cpp(IntegerVector Z,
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
                            double xi);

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
                           double xi);

#endif