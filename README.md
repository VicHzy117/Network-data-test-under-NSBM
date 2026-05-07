# NSBM MCMC Core

This folder contains the core MCMC and graph-inference utilities used in the
simulation study for weighted network data.

The code supports two Bayesian latent graph models:

- `MFM`: mixture-of-finite-mixtures prior on node clusters
- `SG`: stochastic graph prior variant

For an observed symmetric weighted matrix `X`, the sampler returns posterior
q-values for all unordered node pairs. Graphs are then inferred by thresholding
posterior q-values at a nominal FDR level `alpha`.

## Folder Structure

```text
nsbm_mcmc_core/
  README.md
  R/
    test_procedure.R
  src/
    main_mcmc.cpp
    *.h
  examples/
    example_simulation.R
```

## Requirements

R packages:

```r
install.packages(c("Rcpp", "RcppArmadillo"))
```

The C++ code is compiled from R using:

```r
Rcpp::sourceCpp("src/main_mcmc.cpp")
```

## Main Functions

### `nsbm_mcmc_cpp()`

Defined in `src/main_mcmc.cpp`.

```r
out <- nsbm_mcmc_cpp(
  X = X,
  iteration = 3000,
  method = "MFM"
)
```

The default output contains:

```r
out$qval_chain
```

where rows correspond to unordered node pairs in row-wise upper-triangle order:

```text
(1,2), (1,3), ..., (1,n), (2,3), ..., (n-1,n)
```

Optional chains can be stored with:

```r
store_Z = TRUE
store_params = TRUE
```

### `PostA()`

Defined in `R/test_procedure.R`.

```r
post <- PostA(
  qval_chain = out$qval_chain,
  X = X,
  burnin = 2000,
  alpha = 0.05
)
A_est <- post$A
```

`PostA()` averages q-values after burn-in and reconstructs the adjacency matrix
using the same row-wise upper-triangle order used by the C++ sampler.

### `eval_A()`

Defined in `R/test_procedure.R`.

```r
eval_A(A_est, A_true)
```

Returns TDR, FDR, confusion-count information, and related graph recovery
metrics.

## Minimal Example

Run:

```bash
cd nsbm_mcmc_core
Rscript examples/example_simulation.R
```

The example simulates a small two-community weighted network, runs both MFM and
SG, and reports TDR/FDR at several alpha levels.

## Notes

- The observed matrix `X` must be square and symmetric.
- Diagonal entries are ignored and treated as zero.
- The latent graph is undirected.
- For reproducibility, set `set.seed()` before calling `nsbm_mcmc_cpp()`.
- For production simulation runs, use enough MCMC iterations and burn-in for the
  target problem size.
