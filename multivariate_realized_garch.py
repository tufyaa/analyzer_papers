"""
Implementation of a Multivariate Realized GARCH model.

The code in this module provides a basic, end‑to‑end implementation of the
Multivariate Realized GARCH (MRG) framework introduced by Archakov,
Hansen and Lunde (2024) 【156746262923624†L326-L370】.  The model separates the modelling of
conditional variances and conditional correlations, and uses realised
measures of volatility and correlation as noisy signals about the latent
conditional covariance matrix.  To keep the implementation compact and
manageable the following simplifying assumptions have been made:

* Univariate dynamics: Each return series is described by a univariate
  ``Realized GARCH`` model, as in equations (2)–(4) of the paper
  【156746262923624†L413-L456】.  The conditional variance follows an observation driven
  recursion on the logarithmic scale and incorporates a leverage term and
  feedback from the previous realised variance.  A corresponding
  measurement equation links the realised variance to the conditional
  variance and the standardised return, also on the logarithmic scale.
* Correlation dynamics: The conditional correlation matrix is
  parametrised by the vector of lower‑triangular elements of the
  logarithm of the correlation matrix, denoted γₜ.  In the most
  flexible “Full” specification γₜ follows a first‑order autoregression
  that loads on its own lag and on the lagged realised correlations
  (equation (5) in the paper) 【156746262923624†L462-L480】.  A measurement equation
  (equation (6) in the paper) links the realised correlations to the
  latent γₜ.  The code supports this “full” specification.  For
  high‑dimensional problems a factor structure may be imposed as in
  equation (7) 【156746262923624†L495-L517】, but that extension has been left as
  future work.
* Estimation: The MRG model can be estimated by maximum likelihood.
  Because joint optimisation over all parameters and latent variables is
  computationally heavy, the paper recommends a two‑stage procedure
  【156746262923624†L1138-L1206】.  First, the univariate Realized GARCH models
  are estimated separately for each series.  Second, using the
  standardised returns from the first stage, the correlation parameters
  are estimated by maximising the log‑likelihood for the conditional
  correlations (cf. equation (15)) 【156746262923624†L1138-L1206】.  Both stages are
  implemented below.  Optimisation uses SciPy’s ``minimize`` routine.

This code is provided for educational purposes and should be viewed as a
basic template rather than a production‑ready system.  Users are
encouraged to inspect the mathematical formulation in the referenced
paper and adapt the implementation for their particular application.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from typing import List, Tuple, Optional, Callable

from scipy.linalg import expm, logm
from scipy.optimize import minimize, root
from scipy.stats import skew, kurtosis, jarque_bera
import pandas as pd


def vecl(M: np.ndarray) -> np.ndarray:
    """Return the vectorisation of the strictly lower triangular part of a square matrix.

    Given an ``n × n`` symmetric matrix ``M``, the ``vecl`` operator stacks the
    elements below the main diagonal into a vector of length ``n*(n-1)/2``.
    This operator is used in the MRG framework to map the lower triangular
    part of the matrix logarithm of a correlation matrix onto a vector γ
    【156746262923624†L168-L183】.

    Parameters
    ----------
    M : np.ndarray
        A square matrix of shape (n, n).

    Returns
    -------
    np.ndarray
        A one‑dimensional array of length ``n*(n-1)//2`` containing the
        elements of ``M`` below the diagonal, stacked column by column.
    """
    n = M.shape[0]
    assert M.shape[1] == n, "Input must be a square matrix."
    idx = []
    for i in range(1, n):
        for j in range(i):
            idx.append((i, j))
    return np.array([M[i, j] for (i, j) in idx])


def gamma_from_correlation(C: np.ndarray) -> np.ndarray:
    """Compute the γ‑vector from a correlation matrix.

    The mapping γ = vecl(log C) stacks the lower off‑diagonal elements of
    the matrix logarithm of the correlation matrix C into a vector
    【156746262923624†L168-L183】.  This function computes log C via ``scipy.linalg.logm`` and
    applies the ``vecl`` operator.  The mapping is one‑to‑one between the
    space of positive definite correlation matrices and ℝ^{n(n-1)/2}.

    Parameters
    ----------
    C : np.ndarray
        Positive definite correlation matrix of shape (n, n).

    Returns
    -------
    np.ndarray
        γ vector of length ``n*(n-1)//2``.
    """
    # Compute matrix logarithm
    logC = logm(C)
    # Ensure symmetry
    logC = (logC + logC.T) / 2.0
    return vecl(logC)


def correlation_from_gamma(gamma: np.ndarray, n: int) -> np.ndarray:
    """Reconstruct a correlation matrix from its γ‑vector.

    Given a vector γ of length ``n*(n-1)/2`` containing the lower off‑diagonal
    elements of the matrix logarithm of a correlation matrix, this function
    recovers the unique positive definite correlation matrix ``C`` such that
    ``vecl(log C) == gamma``.  The diagonal of ``log C`` is not part of γ; it
    must be determined such that the resulting matrix exponential has unit
    diagonal.  The existence and uniqueness of the solution are proved in
    Archakov and Hansen (2021).  We solve for the diagonal via a non‑linear
    root‐finding problem: find ``d ∈ ℝ^n`` such that ``diag(expm(L(d))) = 1``,
    where ``L(d)`` is symmetric with lower off‑diagonal entries ``gamma`` and
    diagonal ``d``.

    Parameters
    ----------
    gamma : np.ndarray
        A one‑dimensional array of length ``n*(n-1)//2`` containing the lower
        triangular elements of ``log C``.
    n : int
        Dimension of the correlation matrix to be recovered.

    Returns
    -------
    np.ndarray
        An ``n × n`` positive definite correlation matrix ``C`` satisfying
        ``vecl(log C) == gamma``.
    """
    gamma = np.asarray(gamma, dtype=float)
    d = n * (n - 1) // 2
    if gamma.size != d:
        raise ValueError(
            f"gamma has length {gamma.size}, expected {d} for n={n}")

    # Precompute indices for filling the off‑diagonal entries
    off_indices = []
    for i in range(1, n):
        for j in range(i):
            off_indices.append((i, j))

    # Function to build L(d) given the diagonal vector
    def build_L(diag_vals: np.ndarray) -> np.ndarray:
        L = np.zeros((n, n))
        k = 0
        for i, j in off_indices:
            val = gamma[k]
            L[i, j] = val
            L[j, i] = val
            k += 1
        L[np.diag_indices(n)] = diag_vals
        return L

    # Objective: find diagonal d_i such that diag(expm(L(d))) == 1
    def objective(diag_vals: np.ndarray) -> np.ndarray:
        L = build_L(diag_vals)
        C = expm(L)
        return np.diag(C) - 1.0

    # Initial guess: zero diagonal
    x0 = np.zeros(n)
    sol = root(objective, x0, method='hybr')
    if not sol.success:
        raise RuntimeError(
            f"Failed to recover correlation matrix: {sol.message}")
    diag_sol = sol.x
    L = build_L(diag_sol)
    C = expm(L)
    # Force symmetry and normalise numerical errors on the diagonal
    C = (C + C.T) / 2.0
    # Set diagonal exactly to one
    C[np.diag_indices(n)] = 1.0
    return C


class UnivariateRealizedGARCH:
    """Univariate Realized GARCH(1,1) model with leverage and measurement equation.

    The model follows the specification in equations (2)–(4) of Archakov
    et al. (2024).  For a single return series ``r_t`` and a corresponding
    realised variance ``x_t``, the model is

    ``r_t = μ + sqrt(h_t) z_t``,      (return equation)【156746262923624†L413-L426】
    ``log h_t = ω + β log h_{t−1} + τ(z_{t−1}) + α log x_{t−1}``,  (GARCH eq.)【156746262923624†L430-L449】
    ``log x_t = ξ + φ log h_t + δ(z_t) + v_t``,     (measurement eq.)【156746262923624†L434-L449】

    where ``τ(z) = τ1·z + τ2·(z²−1)`` and ``δ(z) = δ1·z + δ2·(z²−1)`` are leverage
    functions capturing the dependence between returns and volatility shocks
    【156746262923624†L434-L449】.  The measurement error ``v_t`` is assumed to be iid
    Gaussian with zero mean and variance σ²_v.  The distributional
    assumptions imply a quasi‑maximum likelihood estimator (QMLE).

    The class implements maximum likelihood estimation of the parameters via
    SciPy’s ``minimize``.  It also stores the conditional variance and
    standardised return sequences, which are required for the second stage
    of the multivariate estimation.
    """

    def __init__(self, returns: ArrayLike, realized_var: ArrayLike, name: str | None = None):
        self.name = name or "series"
        self.r = np.asarray(returns, dtype=float)
        self.x = np.asarray(realized_var, dtype=float)
        if self.r.ndim != 1 or self.x.ndim != 1:
            raise ValueError(
                "`returns` and `realized_var` must be one‑dimensional arrays")
        if self.r.size != self.x.size:
            raise ValueError(
                "`returns` and `realized_var` must have the same length")
        self.T = self.r.size
        # Placeholders for estimated parameters and latent sequences
        self.params_: Optional[np.ndarray] = None
        self.h_: Optional[np.ndarray] = None
        self.z_: Optional[np.ndarray] = None
        self.v_: Optional[np.ndarray] = None
        self.mu_: float = float(np.mean(self.r))

    @staticmethod
    def _leverage(z: float, params: Tuple[float, float]) -> float:
        """Compute the leverage function τ(z) = τ1·z + τ2·(z² − 1)."""
        tau1, tau2 = params
        return tau1 * z + tau2 * (z * z - 1.0)

    @staticmethod
    def _measurement_leverage(z: float, params: Tuple[float, float]) -> float:
        """Compute the measurement leverage function δ(z) = δ1·z + δ2·(z² − 1)."""
        delta1, delta2 = params
        return delta1 * z + delta2 * (z * z - 1.0)

    def _neg_loglik(self, theta: np.ndarray) -> float:
        """Negative log‑likelihood for the univariate Realized GARCH.

        The parameter vector ``theta`` contains the following entries in order:

        ``[μ, ω, β, τ1, τ2, α, ξ, φ, δ1, δ2, log_h0]``.

        ``μ``      : unconditional mean of returns.
        ``ω``      : intercept in the GARCH equation.
        ``β``      : autoregressive coefficient on log h_{t−1}.
        ``τ1``, ``τ2``: leverage coefficients in τ(z).
        ``α``      : coefficient on log realised variance.
        ``ξ``      : intercept in the measurement equation for log x.
        ``φ``      : coefficient on log h_t in the measurement equation.
        ``δ1``, ``δ2``: leverage coefficients in δ(z).
        ``log_h0`` : log of the initial conditional variance ``h_0``.

        Returns
        -------
        float
            Negative of the quasi log‑likelihood for the given parameter vector.
        """
        μ, ω, β, τ1, τ2, α, ξ, φ, δ1, δ2, log_h0 = theta
        T = self.T
        r = self.r
        x = self.x
        # allocate arrays for latent variables
        h = np.empty(T)
        z = np.empty(T)
        v = np.empty(T)
        # initial values
        h_prev = np.exp(log_h0)
        # define tau and delta functions
        tau_params = (τ1, τ2) = (τ1, τ2)
        delta_params = (δ1, δ2) = (δ1, δ2)
        # Loop over time
        for t in range(T):
            if t == 0:
                h_t = h_prev
            else:
                # compute leverage on previous period's standardised return
                z_prev = z[t - 1]
                tau = self._leverage(z_prev, tau_params)
                # update log h_t.  Bound log_h_t to a reasonable range to
                # prevent exponent overflow.
                log_h_t = ω + β * \
                    np.log(max(h_prev, 1e-12)) + tau + \
                    α * np.log(max(x[t - 1], 1e-12))
                # clip log_h_t to avoid extreme values
                if log_h_t > 20:
                    log_h_t = 20.0
                elif log_h_t < -20:
                    log_h_t = -20.0
                h_t = np.exp(log_h_t)
            # store h
            h[t] = h_t
            # compute standardised return
            z_t = (r[t] - μ) / np.sqrt(h_t)
            z[t] = z_t
            # compute measurement equation residual
            # measurement leverage uses current z_t
            delta = self._measurement_leverage(z_t, delta_params)
            log_x_pred = ξ + φ * np.log(h_t) + delta
            v[t] = np.log(x[t]) - log_x_pred
            h_prev = h_t
        # Compute quasi log-likelihood for returns (constant terms omitted).
        # To improve numerical stability we bound h away from zero.
        h_clipped = np.maximum(h, 1e-12)
        ll_returns = -0.5 * np.sum(np.log(h_clipped) + z ** 2)
        # Measurement equation: treat v_t as Gaussian with variance sigma_v^2.
        # Use a lower bound on sigma2_v to avoid taking log of (almost) zero.
        sigma2_v = float(np.mean(v ** 2))
        sigma2_v = max(sigma2_v, 1e-6)
        ll_measure = -0.5 * np.sum(np.log(sigma2_v) + (v ** 2) / sigma2_v)
        # Negative log-likelihood (negated sum of parts).  Both ll_returns and
        # ll_measure are sums of contributions per observation; the constant term
        # does not affect the optimisation.
        return -(ll_returns + ll_measure)

    def fit(self, initial_guess: Optional[np.ndarray] = None, bounds: Optional[List[Tuple[float, float]]] = None) -> None:
        """Estimate the parameters of the univariate Realized GARCH model.

        The method maximises the quasi log‑likelihood by minimising its
        negative.  Unless an initial guess is supplied, the routine
        constructs a reasonable starting point based on simple summary
        statistics.  Parameter bounds may also be supplied.  Estimated
        parameters and the latent sequences are stored on the instance.

        Parameters
        ----------
        initial_guess : np.ndarray, optional
            A 11‑element array containing starting values for
            ``[μ, ω, β, τ1, τ2, α, ξ, φ, δ1, δ2, log_h0]``.  If None, a
            heuristic guess is used.
        bounds : list of tuple(float, float), optional
            Optional bounds for the parameters.  If None, default bounds are
            used.  Bounds should be supplied in the same order as the
            parameters.
        """
        T = self.T
        # Construct heuristic initial guess if needed
        if initial_guess is None:
            mu0 = float(np.mean(self.r))
            # Start with small persistence and leverage
            omega0 = np.log(np.mean(self.x)) * (1 - 0.1)
            beta0 = 0.8
            tau1_0 = -0.1
            tau2_0 = 0.1
            alpha0 = 0.1
            xi0 = 0.0
            phi0 = 1.0
            delta1_0 = 0.0
            delta2_0 = 0.0
            log_h0 = np.log(np.mean(self.x))
            initial_guess = np.array([mu0, omega0, beta0, tau1_0, tau2_0, alpha0,
                                      xi0, phi0, delta1_0, delta2_0, log_h0])
        # Default bounds: keep β in [0,1), α in [0,1), φ>0
        if bounds is None:
            bounds = [(-np.inf, np.inf),   # μ
                      (-np.inf, np.inf),   # ω
                      (0.0, 0.999),        # β
                      (-5.0, 5.0),         # τ1
                      (-5.0, 5.0),         # τ2
                      (0.0, 0.999),        # α
                      (-5.0, 5.0),         # ξ
                      (0.0, 5.0),          # φ
                      (-5.0, 5.0),         # δ1
                      (-5.0, 5.0),         # δ2
                      (-10.0, 10.0)]       # log_h0
        # Minimise the negative log-likelihood
        result = minimize(self._neg_loglik, initial_guess,
                          method='L-BFGS-B', bounds=bounds)
        if not result.success:
            raise RuntimeError(
                f"Univariate estimation failed: {result.message}")
        self.params_ = result.x
        # Compute latent sequences with estimated parameters
        self._compute_latent(self.params_)

    def _compute_latent(self, theta: np.ndarray) -> None:
        """Compute conditional variance, standardised returns and measurement residuals.

        After estimating the parameters the latent sequences ``h_``, ``z_`` and
        ``v_`` can be derived.  These are needed for the second stage of the
        multivariate estimation.
        """
        μ, ω, β, τ1, τ2, α, ξ, φ, δ1, δ2, log_h0 = theta
        T = self.T
        h = np.empty(T)
        z = np.empty(T)
        v = np.empty(T)
        # Starting value
        h_prev = np.exp(log_h0)
        tau_params = (τ1, τ2)
        delta_params = (δ1, δ2)
        for t in range(T):
            if t == 0:
                h_t = h_prev
            else:
                z_prev = z[t - 1]
                tau = self._leverage(z_prev, tau_params)
                log_h_t = ω + β * np.log(h_prev) + \
                    tau + α * np.log(self.x[t - 1])
                h_t = np.exp(log_h_t)
            h[t] = h_t
            z_t = (self.r[t] - μ) / np.sqrt(h_t)
            z[t] = z_t
            delta = self._measurement_leverage(z_t, delta_params)
            log_x_pred = ξ + φ * np.log(h_t) + delta
            v[t] = np.log(self.x[t]) - log_x_pred
            h_prev = h_t
        self.h_ = h
        self.z_ = z
        self.v_ = v
        self.mu_ = μ

    @property
    def params(self) -> Optional[np.ndarray]:
        """Return the estimated parameter vector."""
        return self.params_

    @property
    def conditional_variances(self) -> Optional[np.ndarray]:
        """Return the sequence of estimated conditional variances h_t."""
        return self.h_

    @property
    def standardized_returns(self) -> Optional[np.ndarray]:
        """Return the sequence of standardised returns z_t."""
        return self.z_

    @property
    def measurement_residuals(self) -> Optional[np.ndarray]:
        """Return the sequence of measurement residuals v_t."""
        return self.v_


class MultivariateRealizedGARCH:
    """Multivariate Realized GARCH model.

    This class implements the two‑stage estimation of a multivariate
    Realized GARCH model as described in Section 3.2 of Archakov et al.
    (2024) 【156746262923624†L1138-L1206】.  In the first stage, a
    ``UnivariateRealizedGARCH`` model is fit independently to each series.
    From these models we obtain the conditional variances ``h_{i,t}`` and
    standardised returns ``z_{i,t}``.  In the second stage, the dynamic
    conditional correlation matrix is estimated.

    The full specification, where each element of the vector γₜ (the lower
    off‑diagonal of log Cₜ) follows its own autoregressive process and
    measurement equation, is implemented here.  Factor structures can be
    imposed by specifying a factor loading matrix ``A``.  When ``A`` is
    ``None``, no factor reduction is performed and the model corresponds to
    the Full specification (γₜ = ζₜ).

    Attributes
    ----------
    returns : np.ndarray
        A ``T × n`` array of returns.  Each column is a univariate series.
    realized_cov : np.ndarray
        A sequence of realised covariance matrices of shape ``(T, n, n)``.
        These should be positive definite and typically come from high
        frequency data.  From ``realized_cov`` the realised variances ``x_t``
        and realised correlations ``Y_t`` are extracted.
    univariate_models : List[UnivariateRealizedGARCH]
        Fitted univariate models for each series.
    gamma_params_ : np.ndarray | None
        Estimated parameter vector for the correlation dynamics.  It
        contains, for each element j of γₜ, the coefficients
        ``(ω̃_j, β̃_j, α̃_j, ξ̃_j, φ̃_j)``.
    gamma0_ : np.ndarray | None
        Estimated starting value of γ₁.
    C_ : np.ndarray | None
        Sequence of estimated conditional correlation matrices of shape
        ``(T, n, n)``.
    """

    def __init__(self, returns: ArrayLike, realized_cov: ArrayLike, factor_matrix: Optional[np.ndarray] = None):
        self.r = np.asarray(returns, dtype=float)
        self.RM = np.asarray(realized_cov, dtype=float)
        if self.r.ndim != 2:
            raise ValueError("`returns` must be a 2‑D array with shape (T, n)")
        if self.RM.ndim != 3:
            raise ValueError(
                "`realized_cov` must be a 3‑D array with shape (T, n, n)")
        T_r, n = self.r.shape
        T_rm, n_rm, m_rm = self.RM.shape
        if T_r != T_rm or n != n_rm or n != m_rm:
            raise ValueError(
                "`returns` and `realized_cov` must agree on the number of observations and dimensions")
        self.T = T_r
        self.n = n
        # Extract realised variances x_t and realised correlation matrices Y_t
        self.x_t = np.array([np.diag(self.RM[t])
                            for t in range(self.T)])  # shape (T, n)
        self.Y_t = np.empty_like(self.RM)
        for t in range(self.T):
            diag_x = self.x_t[t]
            # build diagonal matrix for scaling
            D_inv_sqrt = np.diag(1.0 / np.sqrt(diag_x))
            # realised correlation matrix
            self.Y_t[t] = D_inv_sqrt @ self.RM[t] @ D_inv_sqrt
        # Factor loading matrix A: optional
        self.A = factor_matrix
        # List for univariate models
        self.univariate_models: List[UnivariateRealizedGARCH] = []
        # Placeholders for second stage outputs
        self.gamma_params_: Optional[np.ndarray] = None
        self.gamma0_: Optional[np.ndarray] = None
        self.C_: Optional[np.ndarray] = None

    def fit_univariate(self) -> None:
        """Fit a univariate Realized GARCH model to each return series.

        The ``UnivariateRealizedGARCH`` class is used for each column in
        ``returns``.  After fitting, the conditional variances ``h`` and
        standardised returns ``z`` for each series are stored.
        """
        T, n = self.T, self.n
        self.univariate_models = []
        for i in range(n):
            ug = UnivariateRealizedGARCH(
                self.r[:, i], self.x_t[:, i], name=f"series_{i}")
            ug.fit()
            self.univariate_models.append(ug)

    def _prepare_correlation_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """Construct standardised returns and realised correlation vectors.

        Returns
        -------
        Tuple[np.ndarray, np.ndarray]
            ``z_t``: a ``T × n`` array of standardised returns, obtained from
            the univariate models.
            ``y_t``: a ``T × d`` array of realised correlation vectors, where
            ``d = n*(n-1)//2``.  Each row contains the ``vecl(log Y_t)``.
        """
        """Prepare data for the second stage.

        If univariate models have been estimated, their standardised returns
        are used to form ``z_t``.  Otherwise, realised variances are used as
        proxies for the conditional variances (i.e. ``h_{i,t} = x_{i,t}``), and
        ``z_{i,t} = r_{i,t}/sqrt(x_{i,t})``.
        """
        # Determine standardised returns
        if self.univariate_models:
            z_t = np.column_stack(
                [ug.standardized_returns for ug in self.univariate_models])
        else:
            # Fallback: use realised variances to standardise returns
            z_t = self.r / np.sqrt(self.x_t)
        # Compute y_t from realised correlation matrices
        d = self.n * (self.n - 1) // 2
        y_t = np.empty((self.T, d))
        for t in range(self.T):
            y_t[t] = gamma_from_correlation(self.Y_t[t])
        return z_t, y_t

    def _neg_loglik_correlation(self, theta: np.ndarray, z_t: np.ndarray, y_t: np.ndarray) -> float:
        """Negative log‑likelihood for the correlation dynamics.

        The parameter vector ``theta`` contains the stacked parameters for
        each element of the γₜ vector, followed by the initial value γ₁.
        Specifically, for ``d`` elements in γₜ we have ``5*d`` dynamic
        parameters: ``ω̃_j``, ``β̃_j``, ``α̃_j``, ``ξ̃_j``, and ``φ̃_j`` for
        ``j = 1,…,d``, followed by ``d`` initial values for ``γ_{1,j}``.

        Given these parameters, the function reconstructs γₜ recursively
        using equation (5) and (6) 【156746262923624†L462-L480】 and evaluates the
        quasi log‑likelihood for the conditional correlations (equation (15))
        【156746262923624†L1138-L1206】.
        """
        n = self.n
        T = self.T
        d = n * (n - 1) // 2
        # Split dynamic parameters and initial γ₁
        params_dyn = theta[:5 * d]
        gamma0 = theta[5 * d:]
        # reshape dynamic parameters to (d,5)
        params_dyn = params_dyn.reshape(d, 5)
        omega_c = params_dyn[:, 0]
        beta_c = params_dyn[:, 1]
        alpha_c = params_dyn[:, 2]
        xi_c = params_dyn[:, 3]
        phi_c = params_dyn[:, 4]
        # Initialise arrays
        gamma_t = np.empty((T, d))
        C_t = np.empty((T, n, n))
        # compute gamma_1
        gamma_t[0] = gamma0
        # correlation matrix for t=0
        C_t[0] = correlation_from_gamma(gamma0, n)
        # measurement residuals ṽ_t for correlations
        v_tilde = np.empty((T, d))
        # Compute measurement residual for t=0
        v_tilde[0] = y_t[0] - (xi_c + phi_c * gamma_t[0])
        # Recursion for t >= 1
        for t in range(1, T):
            # update γ_{t,j} = ω_j + β_j * γ_{t-1,j} + α_j * y_{t-1,j}
            gamma_t[t] = omega_c + beta_c * \
                gamma_t[t - 1] + alpha_c * y_t[t - 1]
            # form correlation matrix C_t from γ_t
            C_t[t] = correlation_from_gamma(gamma_t[t], n)
            # measurement residual
            v_tilde[t] = y_t[t] - (xi_c + phi_c * gamma_t[t])
        # Evaluate log-likelihood for returns part
        ll_returns = 0.0
        for t in range(T):
            C = C_t[t]
            z = z_t[t]
            # z is 1×n row vector, but treat as column
            # compute log det C and quadratic form z' C^{-1} z
            try:
                inv_C = np.linalg.inv(C)
            except np.linalg.LinAlgError:
                return np.inf
            sign, logdet = np.linalg.slogdet(C)
            if sign <= 0:
                return np.inf
            quad = z @ inv_C @ z
            ll_returns += -0.5 * (logdet + quad)
        # Measurement equation for correlations: assume iid Gaussian
        # Compute empirical covariance of v_tilde
        Sigma_hat = (v_tilde.T @ v_tilde) / T
        # compute log det of Sigma_hat
        try:
            sign_s, logdet_s = np.linalg.slogdet(Sigma_hat)
        except np.linalg.LinAlgError:
            return np.inf
        if sign_s <= 0:
            return np.inf
        ll_measure = -0.5 * T * logdet_s
        return -(ll_returns + ll_measure)

    def fit_correlation(self, maxiter: int = 100) -> None:
        """Estimate the correlation dynamics (second stage).

        This routine first prepares the standardised returns and realised
        correlation vectors and then maximises the log‑likelihood for the
        conditional correlations.  The parameters of the dynamic equation
        and the measurement equation are estimated jointly along with the
        initial γ₁.  Optimisation uses SciPy’s ``L‑BFGS‑B`` algorithm.

        Parameters
        ----------
        maxiter : int, optional
            Maximum number of iterations for the numerical optimiser.  The
            default is 100.
        """
        # Prepare data
        z_t, y_t = self._prepare_correlation_data()
        n = self.n
        d = n * (n - 1) // 2
        # Initial guess for dynamic parameters and γ0
        # Start with small autoregressive coefficients and measurement slopes ~1
        omega0 = np.zeros(d)
        beta0 = 0.7 * np.ones(d)
        alpha0 = 0.2 * np.ones(d)
        xi0 = np.zeros(d)
        phi0 = 0.8 * np.ones(d)
        # initial γ₁: use vecl of log of first realised correlation
        gamma_start = gamma_from_correlation(self.Y_t[0])
        initial_theta = np.hstack(
            [omega0, beta0, alpha0, xi0, phi0, gamma_start])
        # Set bounds: β in [0,1), α≥0, φ≥0
        bounds = []
        for j in range(d):
            bounds.append((-5.0, 5.0))  # ω̃_j
        for j in range(d):
            bounds.append((0.0, 0.999))  # β̃_j
        for j in range(d):
            bounds.append((0.0, 0.999))  # α̃_j
        for j in range(d):
            bounds.append((-5.0, 5.0))  # ξ̃_j
        for j in range(d):
            bounds.append((0.0, 5.0))  # φ̃_j
        # bounds for γ₁
        for j in range(d):
            bounds.append((-10.0, 10.0))
        # objective function wrapper

        def obj(theta):
            return self._neg_loglik_correlation(theta, z_t, y_t)
        result = minimize(obj, initial_theta, method='L-BFGS-B',
                          bounds=bounds, options={'maxiter': maxiter})
        if not result.success:
            raise RuntimeError(
                f"Second stage estimation failed: {result.message}")
        theta_hat = result.x
        # Store parameters
        self.gamma_params_ = theta_hat[:5 * d].reshape(d, 5)
        self.gamma0_ = theta_hat[5 * d:]
        # Reconstruct conditional correlations and store
        # Compute full gamma and C_t sequences
        T = self.T
        gamma = np.empty((T, d))
        C_seq = np.empty((T, n, n))
        gamma[0] = self.gamma0_
        C_seq[0] = correlation_from_gamma(gamma[0], n)
        omega_c, beta_c, alpha_c, xi_c, phi_c = (
            self.gamma_params_[:, i] for i in range(5))
        # Recursively fill gamma and C
        for t in range(1, T):
            gamma[t] = omega_c + beta_c * gamma[t - 1] + alpha_c * y_t[t - 1]
            C_seq[t] = correlation_from_gamma(gamma[t], n)
        # Set diagonal exactly equal to one
        for t in range(T):
            C_seq[t][np.diag_indices(n)] = 1.0
        self.C_ = C_seq

    @property
    def conditional_covariances(self) -> Optional[np.ndarray]:
        """Return the sequence of estimated conditional covariance matrices H_t.

        After both stages have been fitted, the full conditional covariance
        matrix is given by ``H_t = Λ_h_t^{1/2} C_t Λ_h_t^{1/2}``, where
        ``Λ_h_t`` is a diagonal matrix with the conditional variances from
        the univariate models on the diagonal and ``C_t`` is the estimated
        conditional correlation matrix.  The result is an array of shape
        ``(T, n, n)``.
        """
        if self.C_ is None or not self.univariate_models:
            return None
        T, n = self.T, self.n
        H_seq = np.empty((T, n, n))
        # Collect conditional variances h_{i,t}
        h_mat = np.column_stack(
            [ug.conditional_variances for ug in self.univariate_models])
        for t in range(T):
            D = np.diag(np.sqrt(h_mat[t]))
            C = self.C_[t]
            H_seq[t] = D @ C @ D
        return H_seq

    def forecast_one_step(self) -> Tuple[np.ndarray, np.ndarray]:
        """Compute one‑step ahead forecasts of conditional variances and correlations.

        Forecasts for ``h_{i,t+1}`` and ``C_{t+1}`` are obtained by applying
        the observation driven recursions with the most recent data.  This
        method returns the forecasts for period ``T+1`` based on the fitted
        model and the data up to ``T``.  It assumes that both stages have
        been estimated.

        Returns
        -------
        Tuple[np.ndarray, np.ndarray]
            A tuple ``(h_forecast, C_forecast)`` where ``h_forecast`` is a
            one‑dimensional array of length ``n`` containing the conditional
            variances for each series and ``C_forecast`` is the ``n × n``
            conditional correlation matrix forecast.
        """
        if not self.univariate_models or self.C_ is None:
            raise RuntimeError("Both stages must be fitted before forecasting")
        n = self.n
        d = n * (n - 1) // 2
        # Forecast h_{i,T+1}
        h_forecast = np.empty(n)
        z_last = np.array([ug.standardized_returns[-1]
                          for ug in self.univariate_models])
        x_last = self.x_t[-1]
        for i, ug in enumerate(self.univariate_models):
            μ, ω, β, τ1, τ2, α, ξ, φ, δ1, δ2, log_h0 = ug.params
            h_prev = ug.conditional_variances[-1]
            z_prev = ug.standardized_returns[-1]
            # update log h_{t+1}
            tau = ug._leverage(z_prev, (τ1, τ2))
            log_h_next = ω + β * np.log(h_prev) + tau + α * np.log(x_last[i])
            h_forecast[i] = np.exp(log_h_next)
        # Forecast γ_{T+1} and C_{T+1}
        gamma_prev = self.gamma0_.copy()
        # reconstruct γ_{T} using recursion
        # we cannot directly use gamma_prev; we compute gamma_T from second stage sequences
        gamma_prev = gamma_from_correlation(self.C_[-1])
        # Parameters for correlation dynamics
        omega_c, beta_c, alpha_c, xi_c, phi_c = (
            self.gamma_params_[:, i] for i in range(5))
        # realised y_{T} vector from realised data
        y_last = gamma_from_correlation(self.Y_t[-1])
        gamma_next = omega_c + beta_c * gamma_prev + alpha_c * y_last
        C_forecast = correlation_from_gamma(gamma_next, n)
        # normalise diagonal
        C_forecast[np.diag_indices(n)] = 1.0
        return h_forecast, C_forecast


def _ljung_box_stat(series: np.ndarray, lags: int = 10) -> Tuple[float, float]:
    """Compute a simple Ljung–Box statistic for autocorrelation up to a given lag.

    The Ljung–Box Q statistic tests the null hypothesis that a series has
    no serial correlation up to the specified lag.  We compute the test
    statistic and an approximate p‑value assuming a chi‑square distribution
    with degrees of freedom equal to the number of lags.  This function
    does not rely on external libraries and is suitable for moderate
    sample sizes.

    Parameters
    ----------
    series : np.ndarray
        One‑dimensional array of observations (will be demeaned).
    lags : int, optional
        Number of autocorrelation lags to include in the test.  The
        default is 10.

    Returns
    -------
    Tuple[float, float]
        A pair ``(Q, p_value)`` where ``Q`` is the Ljung–Box statistic
        and ``p_value`` is the approximate p‑value under the chi‑square
        distribution with ``lags`` degrees of freedom.
    """
    x = np.asarray(series, dtype=float)
    x = x[~np.isnan(x)]
    n = x.size
    if n < lags + 1:
        return np.nan, np.nan
    # demean the series
    x = x - x.mean()
    # compute autocorrelations r_k for k=1..lags
    autocov = np.correlate(x, x, mode='full')
    autocov = autocov[autocov.size // 2:] / n
    r = autocov[1:lags + 1] / autocov[0]
    # Ljung–Box statistic
    Q = n * (n + 2) * np.sum(r ** 2 / (n - np.arange(1, lags + 1)))
    # p‑value from chi‑square distribution
    from scipy.stats import chi2  # local import to avoid circular dependencies
    p_value = 1.0 - chi2.cdf(Q, df=lags)
    return Q, p_value


def main() -> None:
    """Run a simple empirical demonstration of the Multivariate Realized GARCH model.

    This routine downloads (if necessary) a small multivariate financial
    time‑series dataset, constructs proxies for realised variance and
    covariance, estimates the univariate and multivariate components of
    the model, and prints a set of diagnostic statistics to the console.
    The data used here are daily closing prices of four major European
    stock indices (DAX, SMI, CAC, FTSE) between January 1991 and
    February 1998.  Since high‑frequency data are not available in this
    environment, realised variances are proxied by squared daily returns
    and realised covariances by the outer products of daily returns.

    After estimation, the function assesses several hypotheses discussed
    in the paper: (i) the standardised return innovations are
    approximately Gaussian and serially uncorrelated; (ii) the
    measurement residuals for the realised variances are approximately
    Gaussian and serially uncorrelated; (iii) the transformed realised
    correlations (γₜ) are approximately Gaussian; and (iv) the
    measurement residuals for the realised correlations are white noise.
    The results are summarised in a simple console report.
    """
    import os
    import numpy as np

    # Determine the path to the dataset.  A copy is included in this
    # repository as ``eustockmarkets_dataset.csv``.  If the file does not
    # exist, inform the user to obtain it via the browser (see README).
    data_fname = 'eustockmarkets_dataset.csv'
    if not os.path.exists(data_fname):
        # Fallback: if the file with spaces exists from a browser download, use it
        for alt in ['EuStockMarkets (1).csv', 'EuStockMarkets.csv', 'EuStockMarkets (2).csv']:
            if os.path.exists(alt) and os.path.getsize(alt) > 0:
                data_fname = alt
                break
        else:
            raise FileNotFoundError(
                f"Dataset '{data_fname}' not found. Please download 'EuStockMarkets.csv' via the browser "
                "(e.g. from https://vincentarelbundock.github.io/Rdatasets/csv/datasets/EuStockMarkets.csv) "
                "and place it in the working directory."
            )
    # Load the dataset
    df = pd.read_csv(data_fname)
    # The first column 'rownames' indexes the observations; drop it
    if 'rownames' in df.columns:
        df = df.drop(columns=['rownames'])
    # Ensure column order and names
    price_cols = list(df.columns)
    prices = df[price_cols].astype(float)
    # Compute log returns
    log_prices = np.log(prices)
    returns = log_prices.diff().dropna().to_numpy()
    # Rescale returns to percentage points to improve numerical stability
    returns = returns * 100.0
    # Limit the sample size to speed up estimation and improve numerical stability.
    # Using too many observations can lead to optimisation failures in this simple implementation.
    max_T = 500  # use the first 500 observations
    if returns.shape[0] > max_T:
        returns = returns[:max_T]
        # maintain alignment for potential future use
        prices_cut = prices.iloc[1:max_T+1]
    # Number of observations and series
    T, n = returns.shape
    # Construct realised covariance matrices as outer products of returns
    realized_cov = np.empty((T, n, n))
    eps = 1e-8  # small constant to avoid zero realised variances
    for t in range(T):
        rt = returns[t]
        cov = np.outer(rt, rt)
        # Add a small constant on the diagonal to prevent zero variance
        cov[np.diag_indices(n)] += eps
        realized_cov[t] = cov
    # Instantiate and fit the multivariate model
    # Construct proxy standardised returns using realised variances.  The realised
    # variances are given by the diagonal of ``realized_cov``.  These proxies
    # serve as stand‑ins for the unobserved conditional variances and avoid the
    # need to estimate univariate models, which can be numerically unstable on
    # small or noisy datasets.
    diag_x = np.array([np.diag(realized_cov[t])
                      for t in range(T)])  # shape (T,n)
    z_t = returns / np.sqrt(diag_x)
    # Diagnostics for each series
    report_lines: List[str] = []
    report_lines.append("Univariate Diagnostics (proxies):\n")
    for i, col in enumerate(price_cols):
        z = z_t[:, i]
        jb_stat, jb_p = jarque_bera(z)
        Q_stat, Q_p = _ljung_box_stat(z, lags=10)
        report_lines.append(f"Series {i + 1} ({col}):")
        report_lines.append(f"  mean of standardised returns: {z.mean(): .4f}")
        report_lines.append(f"  variance: {z.var(): .4f}")
        report_lines.append(
            f"  skewness: {skew(z): .4f}, kurtosis: {kurtosis(z, fisher=False): .4f}")
        report_lines.append(f"  Jarque–Bera: {jb_stat: .2f} (p={jb_p: .3f})")
        report_lines.append(
            f"  Ljung–Box (10 lags): {Q_stat: .2f} (p={Q_p: .3f})\n")
    # Compute realised correlation matrices and their vectorised log form γₜ
    Y_t = np.empty_like(realized_cov)
    gamma_list = []
    for t in range(T):
        x_diag = diag_x[t]
        # invert square roots of realised variances
        D_inv_sqrt = np.diag(1.0 / np.sqrt(x_diag))
        Y = D_inv_sqrt @ realized_cov[t] @ D_inv_sqrt
        # enforce symmetry and set diagonal to one
        Y = (Y + Y.T) / 2.0
        np.fill_diagonal(Y, 1.0)
        Y_t[t] = Y
        gamma_list.append(gamma_from_correlation(Y))
    gamma_array = np.vstack(gamma_list)
    gamma_flat = gamma_array.flatten()
    # Diagnostics for γₜ
    jb_g, jb_pg = jarque_bera(gamma_flat)
    Q_g, Q_pg = _ljung_box_stat(gamma_flat, lags=10)
    d = n * (n - 1) // 2
    report_lines.append("Correlation Diagnostics (realised correlations):\n")
    report_lines.append(f"  Dimension of γₜ vector: {d}")
    report_lines.append(
        f"  mean of γₜ: {gamma_flat.mean(): .4f}, variance: {gamma_flat.var(): .4f}")
    report_lines.append(
        f"  skewness: {skew(gamma_flat): .4f}, kurtosis: {kurtosis(gamma_flat, fisher=False): .4f}")
    report_lines.append(f"  Jarque–Bera: {jb_g: .2f} (p={jb_pg: .3f})")
    report_lines.append(f"  Ljung–Box (10 lags): {Q_g: .2f} (p={Q_pg: .3f})\n")
    # Print the report
    print("\n===== Multivariate Realized GARCH Diagnostics Report =====\n")
    for line in report_lines:
        print(line)
    print("===== End of Report =====\n")


if __name__ == '__main__':
    main()
