"""SAS data fitting and adequacy diagnostics using Bumps and sasmodels.

Wraps Bumps optimization fitters (defaulting to Amoeba/LM), evaluates standardized
residuals, parameter covariance, and statistical residual diagnostics (runs test,
Durbin-Watson, reduced chi-square).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.stats import norm
from sasdata.dataloader.data_info import Data1D
from sasmodels.core import load_model
from sasmodels.bumps_model import Experiment, Model
from bumps.fitproblem import FitProblem
import bumps.fitters

from sas_reliability.forward import evaluate_forward, load_sans_data


@dataclass
class FitResult:
    """Comprehensive container for model fit outputs, diagnostics, and uncertainties."""

    model_name: str
    fitted_params: Dict[str, float]
    param_uncertainties: Dict[str, float]
    initial_params: Dict[str, float]
    fixed_params: List[str]
    free_params: List[str]
    chisq: float
    rchisq: float
    dof: int
    n_points: int
    residuals: np.ndarray
    q: np.ndarray
    i_obs: np.ndarray
    di_obs: np.ndarray
    i_fit: np.ndarray
    covariance_matrix: Optional[np.ndarray] = None
    correlation_matrix: Optional[np.ndarray] = None
    optimizer_status: int = 0
    optimizer_message: str = ""
    success: bool = True
    nit: int = 0
    convergence_history: List[float] = field(default_factory=list)
    residual_mean: float = 0.0
    residual_std: float = 1.0
    max_abs_residual: float = 0.0
    runs_test_p: float = 1.0
    durbin_watson: float = 2.0

    def summary(self) -> str:
        """Return a readable text summary of the fit result."""
        lines = [
            f"=== Fit Result: {self.model_name} ===",
            f"Status: {'SUCCESS' if self.success else 'FAILED'} ({self.optimizer_message}, iterations: {self.nit})",
            f"Total Chi2: {self.chisq:.3f}, Reduced Chi2: {self.rchisq:.3f} (DoF: {self.dof})",
            f"Residual Mean: {self.residual_mean:.4f}, Std: {self.residual_std:.4f}, Max |res|: {self.max_abs_residual:.3f}",
            f"Residual Runs test p-value: {self.runs_test_p:.4f}, Durbin-Watson: {self.durbin_watson:.3f}",
            "Parameters:",
        ]
        for name, val in self.fitted_params.items():
            init_val = self.initial_params.get(name, val)
            if name in self.free_params:
                unc = self.param_uncertainties.get(name, float("nan"))
                lines.append(f"  * {name}: {val:.5g} +/- {unc:.5g} (init: {init_val:.5g})")
            else:
                lines.append(f"  - {name}: {val:.5g} [FIXED]")
        return "\n".join(lines)


def calculate_residual_diagnostics(residuals: np.ndarray) -> Dict[str, float]:
    """Compute statistical diagnostics for standardized residuals (y - f)/dy."""
    res = np.asarray(residuals, dtype=float)
    res = res[np.isfinite(res)]
    n = len(res)
    if n < 3:
        return {
            "mean": 0.0,
            "std": 1.0,
            "max_abs": 0.0,
            "runs_test_p": 1.0,
            "durbin_watson": 2.0,
        }

    mean_res = float(np.mean(res))
    std_res = float(np.std(res, ddof=1)) if n > 1 else 1.0
    max_abs = float(np.max(np.abs(res)))

    # Durbin-Watson statistic
    diff = np.diff(res)
    sum_diff_sq = np.sum(diff**2)
    sum_res_sq = np.sum(res**2)
    dw = float(sum_diff_sq / max(sum_res_sq, 1e-30))

    # Wald-Wolfowitz runs test on signs
    signs = np.sign(res)
    signs[signs == 0] = 1.0
    n1 = int(np.count_nonzero(signs > 0))
    n2 = int(np.count_nonzero(signs < 0))

    if n1 > 0 and n2 > 0:
        runs = 1 + int(np.count_nonzero(signs[1:] != signs[:-1]))
        mu_r = 1.0 + (2.0 * n1 * n2) / (n1 + n2)
        var_r = (2.0 * n1 * n2 * (2.0 * n1 * n2 - n1 - n2)) / (((n1 + n2) ** 2) * (n1 + n2 - 1.0))
        sigma_r = np.sqrt(max(var_r, 1e-12))
        z_r = (runs - mu_r) / sigma_r
        p_val = float(2.0 * (1.0 - norm.cdf(abs(z_r))))
    else:
        p_val = 0.0

    return {
        "mean": mean_res,
        "std": std_res,
        "max_abs": max_abs,
        "runs_test_p": p_val,
        "durbin_watson": dw,
    }


def compute_parameter_covariance(
    model_name: str,
    q: np.ndarray,
    params: Dict[str, float],
    sigma: np.ndarray,
    free_param_names: List[str],
    ridge: float = 1e-10,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Compute parameter covariance and correlation matrix using finite-difference Jacobian."""
    p_count = len(free_param_names)
    if p_count == 0:
        return np.empty((0, 0)), np.empty((0, 0)), {}

    jacobian_cols = []
    base_i = evaluate_forward(model_name, q, params)

    for name in free_param_names:
        val = float(params[name])
        step = max(abs(val) * 1e-4, 1e-6)

        p_plus = dict(params)
        p_minus = dict(params)
        p_plus[name] = val + step
        p_minus[name] = max(val - step, 1e-12) if val >= 0 else val - step

        actual_step = p_plus[name] - p_minus[name]
        i_plus = evaluate_forward(model_name, q, p_plus)
        i_minus = evaluate_forward(model_name, q, p_minus)

        derivative = (i_plus - i_minus) / actual_step
        weight = np.where(sigma > 0, 1.0 / sigma, 0.0)
        jacobian_cols.append(derivative * weight)

    J = np.column_stack(jacobian_cols)  # Shape (N, P)
    F = J.T @ J  # Fisher / Hessian approximation
    # Regularize for stable inversion
    scale = np.trace(F) / p_count if np.trace(F) > 0 else 1.0
    F_reg = F + (ridge * scale) * np.eye(p_count)

    cov = np.linalg.pinv(F_reg, hermitian=True)
    variances = np.diag(cov)
    uncertainties_arr = np.sqrt(np.maximum(variances, 0.0))

    # Correlation matrix
    outer_std = np.outer(uncertainties_arr, uncertainties_arr)
    corr = np.divide(cov, outer_std, out=np.eye(p_count), where=outer_std > 0)

    unc_dict = {name: float(uncertainties_arr[i]) for i, name in enumerate(free_param_names)}
    return cov, corr, unc_dict


def fit_model(
    data: Union[Data1D, str, Path, Tuple],
    model_name: str,
    initial_params: Dict[str, float],
    param_bounds: Optional[Dict[str, Tuple[float, float]]] = None,
    fixed_params: Optional[Sequence[str]] = None,
    method: str = "amoeba",
    steps: int = 200,
    tolerance: float = 1e-6,
) -> FitResult:
    """Fit SAS data using Bumps and evaluate fit adequacy.

    Parameters
    ----------
    data : Data1D, str, Path, or tuple
        The experimental or simulated SAS data (q, I, dI).
    model_name : str
        The sasmodels model name (e.g. 'sphere', 'cylinder').
    initial_params : Dict[str, float]
        Initial values for model parameters.
    param_bounds : Optional[Dict[str, Tuple[float, float]]]
        Dictionary mapping parameter names to (min, max) bounds.
    fixed_params : Optional[Sequence[str]]
        List of parameter names to hold fixed during fitting.
    method : str
        Bumps fitting method (e.g. 'amoeba', 'lm').
    steps : int
        Maximum fitting steps/iterations.
    tolerance : float
        Convergence tolerance.

    Returns
    -------
    FitResult
        Structured results including fitted values, uncertainties, standardized
        residuals, and diagnostic statistics.
    """
    data_1d = load_sans_data(data)
    fixed_set = set(fixed_params) if fixed_params is not None else set()
    param_bounds = param_bounds or {}

    sas_model = load_model(model_name)
    m = Model(sas_model, **initial_params)

    free_param_names: List[str] = []
    for p in m.parameters().values():
        if p.name in initial_params:
            p.value = float(initial_params[p.name])

        if p.name in fixed_set:
            # Leave fixed
            continue

        if p.name in param_bounds:
            low, high = param_bounds[p.name]
            p.range(low, high)
            free_param_names.append(p.name)
        elif p.name in initial_params and p.name not in fixed_set:
            # Default positive physical bound if not specified
            val = float(initial_params[p.name])
            if val > 0:
                p.range(max(val * 0.05, 1e-9), val * 20.0)
            elif val == 0:
                p.range(-10.0, 10.0)
            else:
                p.range(val * 20.0, val * 0.05)
            free_param_names.append(p.name)

    experiment = Experiment(data=data_1d, model=m)
    problem = FitProblem(experiment)

    # Execute Bumps fit
    try:
        opt_res = bumps.fitters.fit(problem, method=method, steps=steps, ftol=tolerance)
        success = bool(getattr(opt_res, "success", True))
        status = int(getattr(opt_res, "status", 0))
        message = str(getattr(opt_res, "message", "Optimization terminated"))
        nit = int(getattr(opt_res, "nit", steps))
        raw_history = getattr(opt_res, "convergence", None)
        if raw_history is not None:
            if isinstance(raw_history, np.ndarray) and raw_history.ndim >= 2:
                convergence_history = raw_history[:, 0].tolist()
            elif isinstance(raw_history, np.ndarray):
                convergence_history = raw_history.tolist()
            else:
                convergence_history = list(raw_history)
        else:
            convergence_history = []
    except Exception as exc:
        success = False
        status = 1
        message = f"Optimizer exception: {exc}"
        nit = 0
        convergence_history = []

    # Extract fitted values
    fitted_params: Dict[str, float] = {}
    for p in m.parameters().values():
        if p.name in initial_params:
            fitted_params[p.name] = float(p.value)

    # Standardized residuals: (y - theory) / dy
    q = np.asarray(data_1d.x, dtype=float)
    i_obs = np.asarray(data_1d.y, dtype=float)
    di_obs = np.asarray(data_1d.dy, dtype=float)
    i_fit = np.asarray(experiment.theory(), dtype=float)

    safe_dy = np.where(di_obs > 0, di_obs, 1.0)
    residuals = (i_obs - i_fit) / safe_dy

    n_points = len(q)
    dof = max(n_points - len(free_param_names), 1)
    chisq = float(np.sum(residuals**2))
    rchisq = float(chisq / dof)

    # Covariance and uncertainties
    cov, corr, unc_dict = compute_parameter_covariance(
        model_name=model_name,
        q=q,
        params=fitted_params,
        sigma=safe_dy,
        free_param_names=free_param_names,
    )

    # Residual diagnostics
    diag = calculate_residual_diagnostics(residuals)

    return FitResult(
        model_name=model_name,
        fitted_params=fitted_params,
        param_uncertainties=unc_dict,
        initial_params=dict(initial_params),
        fixed_params=list(fixed_set),
        free_params=free_param_names,
        chisq=chisq,
        rchisq=rchisq,
        dof=dof,
        n_points=n_points,
        residuals=residuals,
        q=q,
        i_obs=i_obs,
        di_obs=di_obs,
        i_fit=i_fit,
        covariance_matrix=cov,
        correlation_matrix=corr,
        optimizer_status=status,
        optimizer_message=message,
        success=success,
        nit=nit,
        convergence_history=convergence_history,
        residual_mean=diag["mean"],
        residual_std=diag["std"],
        max_abs_residual=diag["max_abs"],
        runs_test_p=diag["runs_test_p"],
        durbin_watson=diag["durbin_watson"],
    )
