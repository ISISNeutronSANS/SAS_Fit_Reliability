"""Structural ambiguity detection and experiment resolution testing for SAS data.

Implements multi-start fits, 1D profile likelihood grids, multi-model comparisons
(AIC/BIC, residual runs tests), curve indistinguishability checks, and resolution
assessment under measurement and systematic error assumptions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from sasdata.dataloader.data_info import Data1D

from sas_reliability.forward import evaluate_forward, load_sans_data
from sas_reliability.fit import FitResult, fit_model


@dataclass
class MultiStartResult:
    """Results from multi-start fitting across parameter space."""

    model_name: str
    all_runs: List[FitResult]
    acceptable_solutions: List[FitResult]
    best_solution: FitResult
    delta_chisq_threshold: float
    parameter_spreads: Dict[str, Dict[str, float]]  # param -> {'min', 'max', 'rel_spread', 'mean'}
    is_structurally_ambiguous: bool
    max_curve_discrepancy_sigma: float
    tolerance_rel_spread: float = 0.2

    def summary(self) -> str:
        lines = [
            f"=== Multi-Start Ambiguity Analysis: {self.model_name} ===",
            f"Total starts: {len(self.all_runs)}, Acceptable solutions (Delta Chi2 <= {self.delta_chisq_threshold:.1f}): {len(self.acceptable_solutions)}",
            f"Best Chi2: {self.best_solution.chisq:.3f} (Reduced: {self.best_solution.rchisq:.3f})",
            f"Structural Ambiguity Detected: {'YES' if self.is_structurally_ambiguous else 'NO'}",
            f"Max between-solution curve discrepancy: {self.max_curve_discrepancy_sigma:.2f} sigma",
            "Parameter Spreads across acceptable solutions:",
        ]
        for p, s in self.parameter_spreads.items():
            lines.append(
                f"  * {p}: range [{s['min']:.4g}, {s['max']:.4g}], rel_spread = {s['rel_spread'] * 100:.1f}%, mean = {s['mean']:.4g}"
            )
        return "\n".join(lines)


@dataclass
class ProfileFitPoint:
    """A single evaluation point in a 1D profile fit."""

    param_value: float
    chisq: float
    rchisq: float
    delta_chisq: float
    fitted_params: Dict[str, float]
    i_pred: np.ndarray


@dataclass
class ProfileFitResult:
    """Results of a profile likelihood grid scan over one parameter of interest."""

    param_name: str
    points: List[ProfileFitPoint]
    best_value: float
    min_chisq: float
    ci_lower_68: Optional[float]  # Delta chi2 <= 1.0 (approx 68% for 1 param)
    ci_upper_68: Optional[float]
    ci_lower_95: Optional[float]  # Delta chi2 <= 3.84 (approx 95% for 1 param)
    ci_upper_95: Optional[float]
    is_flat_profile: bool

    def summary(self) -> str:
        ci68 = f"[{self.ci_lower_68:.4g}, {self.ci_upper_68:.4g}]" if self.ci_lower_68 and self.ci_upper_68 else "Unbounded"
        ci95 = f"[{self.ci_lower_95:.4g}, {self.ci_upper_95:.4g}]" if self.ci_lower_95 and self.ci_upper_95 else "Unbounded"
        return (
            f"=== Profile Fit: {self.param_name} ===\n"
            f"Best value: {self.best_value:.4g} (min Chi2: {self.min_chisq:.3f})\n"
            f"68% Confidence Interval (Delta Chi2 <= 1.0): {ci68}\n"
            f"95% Confidence Interval (Delta Chi2 <= 3.84): {ci95}\n"
            f"Flat Profile (weakly constrained / coupled): {'YES' if self.is_flat_profile else 'NO'}"
        )


@dataclass
class ModelCandidateEvaluation:
    """Diagnostic metrics for a candidate physical model."""

    model_name: str
    fit_result: FitResult
    k_params: int
    n_data: int
    chisq: float
    rchisq: float
    aic: float
    bic: float
    delta_aic: float = 0.0
    relative_likelihood: float = 1.0
    runs_test_p: float = 1.0


@dataclass
class ModelComparisonReport:
    """Comparative evaluation across distinct candidate models."""

    candidates: List[ModelCandidateEvaluation]
    best_model_name: str
    is_ambiguous: bool
    ambiguity_message: str

    def summary(self) -> str:
        lines = [
            "=== Model Comparison Summary ===",
            f"Best Model: {self.best_model_name}",
            f"Model Ambiguity: {'YES' if self.is_ambiguous else 'NO'} ({self.ambiguity_message})",
            "Model Diagnostics Table:",
            "  Model | k | Chi2 | RedChi2 | AIC | Delta_AIC | Rel_Likelihood | Runs_p",
            "  " + "-" * 75,
        ]
        for c in self.candidates:
            lines.append(
                f"  {c.model_name:<10} | {c.k_params:<2} | {c.chisq:<8.2f} | {c.rchisq:<7.3f} | {c.aic:<7.1f} | "
                f"{c.delta_aic:<9.2f} | {c.relative_likelihood:<14.3g} | {c.runs_test_p:.4f}"
            )
        return "\n".join(lines)


@dataclass
class ResolutionAssessment:
    """Assessment of whether a proposed experiment distinguishes candidate solutions."""

    candidate_labels: Tuple[str, str]
    q: np.ndarray
    intensity_a: np.ndarray
    intensity_b: np.ndarray
    delta_i: np.ndarray
    projected_sigma: np.ndarray
    systematic_fraction: float
    separation_ratio: np.ndarray  # Delta I / sqrt(sigma^2 + (sys * I)^2)
    max_separation: float
    q_max_separation: float
    resolves_ambiguity: bool
    threshold_sigma: float = 3.0

    def summary(self) -> str:
        return (
            f"=== Experiment Resolution Assessment: {self.candidate_labels[0]} vs {self.candidate_labels[1]} ===\n"
            f"Systematic error assumption: {self.systematic_fraction * 100:.1f}%\n"
            f"Max signal separation: {self.max_separation:.2f} sigma (at q = {self.q_max_separation:.4f} A^-1)\n"
            f"Threshold for resolution: >= {self.threshold_sigma:.1f} sigma\n"
            f"Resolves Ambiguity: {'YES - Proposed experiment clearly separates solutions' if self.resolves_ambiguity else 'NO - Ambiguity persists above noise floor'}"
        )


def run_multistart_fits(
    data: Union[Data1D, str, tuple],
    model_name: str,
    base_params: Dict[str, float],
    param_bounds: Dict[str, Tuple[float, float]],
    fixed_params: Optional[Sequence[str]] = None,
    n_starts: int = 5,
    delta_chisq_threshold: float = 4.0,
    tolerance_rel_spread: float = 0.2,
    method: str = "amoeba",
    steps: int = 200,
    seed: int = 42,
) -> MultiStartResult:
    """Perform multi-start optimization to test for disconnected local minima or degeneracies."""
    data_1d = load_sans_data(data)
    rng = np.random.default_rng(seed)
    fixed_set = set(fixed_params) if fixed_params is not None else set()

    free_params = [p for p in base_params if p not in fixed_set]
    all_runs: List[FitResult] = []

    # Run 1 is always the base initial guess
    first_run = fit_model(
        data=data_1d,
        model_name=model_name,
        initial_params=base_params,
        param_bounds=param_bounds,
        fixed_params=fixed_params,
        method=method,
        steps=steps,
    )
    all_runs.append(first_run)

    # Subsequent starts sample uniformly within bounds or around base params
    for i in range(1, n_starts):
        start_params = dict(base_params)
        for p in free_params:
            if p in param_bounds:
                low, high = param_bounds[p]
                start_params[p] = float(rng.uniform(low, high))
            else:
                val = base_params[p]
                start_params[p] = float(val * rng.uniform(0.5, 1.8))

        run_res = fit_model(
            data=data_1d,
            model_name=model_name,
            initial_params=start_params,
            param_bounds=param_bounds,
            fixed_params=fixed_params,
            method=method,
            steps=steps,
        )
        all_runs.append(run_res)

    # Sort runs by chi2
    all_runs.sort(key=lambda r: r.chisq)
    best_solution = all_runs[0]

    # Retain acceptable solutions within delta_chisq_threshold
    acceptable = [r for r in all_runs if (r.chisq - best_solution.chisq) <= delta_chisq_threshold]

    # Calculate parameter spread across acceptable solutions
    spreads: Dict[str, Dict[str, float]] = {}
    is_ambiguous = False
    for p in free_params:
        vals = np.array([r.fitted_params[p] for r in acceptable])
        min_v = float(np.min(vals))
        max_v = float(np.max(vals))
        mean_v = float(np.mean(vals))
        rel_spread = (max_v - min_v) / max(abs(mean_v), 1e-12)
        spreads[p] = {"min": min_v, "max": max_v, "rel_spread": rel_spread, "mean": mean_v}
        if rel_spread > tolerance_rel_spread:
            is_ambiguous = True

    # Check maximum curve discrepancy between any pair of acceptable solutions
    max_curve_sigma = 0.0
    safe_dy = np.where(best_solution.di_obs > 0, best_solution.di_obs, 1.0)
    for i in range(len(acceptable)):
        for j in range(i + 1, len(acceptable)):
            curve_diff = np.abs(acceptable[i].i_fit - acceptable[j].i_fit) / safe_dy
            max_curve_sigma = max(max_curve_sigma, float(np.max(curve_diff)))

    return MultiStartResult(
        model_name=model_name,
        all_runs=all_runs,
        acceptable_solutions=acceptable,
        best_solution=best_solution,
        delta_chisq_threshold=delta_chisq_threshold,
        parameter_spreads=spreads,
        is_structurally_ambiguous=is_ambiguous,
        max_curve_discrepancy_sigma=max_curve_sigma,
        tolerance_rel_spread=tolerance_rel_spread,
    )


def run_profile_fit(
    data: Union[Data1D, str, tuple],
    model_name: str,
    base_params: Dict[str, float],
    target_param: str,
    grid_values: Sequence[float],
    param_bounds: Optional[Dict[str, Tuple[float, float]]] = None,
    fixed_params: Optional[Sequence[str]] = None,
    method: str = "amoeba",
    steps: int = 150,
) -> ProfileFitResult:
    """Run a 1D profile likelihood scan fixing target_param across grid_values."""
    data_1d = load_sans_data(data)
    fixed_set = set(fixed_params) if fixed_params is not None else set()
    fixed_set.add(target_param)

    bounds = dict(param_bounds or {})
    points: List[ProfileFitPoint] = []

    best_chisq = float("inf")
    best_val = float(base_params[target_param])

    for val in grid_values:
        iter_params = dict(base_params)
        iter_params[target_param] = float(val)

        res = fit_model(
            data=data_1d,
            model_name=model_name,
            initial_params=iter_params,
            param_bounds=bounds,
            fixed_params=list(fixed_set),
            method=method,
            steps=steps,
        )

        if res.chisq < best_chisq:
            best_chisq = res.chisq
            best_val = float(val)

        points.append(
            ProfileFitPoint(
                param_value=float(val),
                chisq=res.chisq,
                rchisq=res.rchisq,
                delta_chisq=0.0,  # Will be adjusted after min is found
                fitted_params=res.fitted_params,
                i_pred=res.i_fit,
            )
        )

    # Compute delta_chisq relative to min
    chisqs = [p.chisq for p in points]
    min_chisq = float(np.min(chisqs))
    for p in points:
        p.delta_chisq = p.chisq - min_chisq

    # Find confidence interval crossings
    vals = np.array([p.param_value for p in points])
    dchis = np.array([p.delta_chisq for p in points])

    def find_interval(threshold: float) -> Tuple[Optional[float], Optional[float]]:
        in_interval = vals[dchis <= threshold]
        if len(in_interval) == 0:
            return None, None
        low = float(np.min(in_interval))
        high = float(np.max(in_interval))
        # If interval touches grid boundaries, it might be unconstrained
        is_at_min_bound = (low == vals[0])
        is_at_max_bound = (high == vals[-1])
        return (None if is_at_min_bound else low), (None if is_at_max_bound else high)

    ci_low_68, ci_high_68 = find_interval(1.0)
    ci_low_95, ci_high_95 = find_interval(3.84)

    # Check if profile is flat (delta_chisq never exceeds 1.0 across grid)
    is_flat = float(np.max(dchis)) < 1.0

    return ProfileFitResult(
        param_name=target_param,
        points=points,
        best_value=best_val,
        min_chisq=min_chisq,
        ci_lower_68=ci_low_68,
        ci_upper_68=ci_high_68,
        ci_lower_95=ci_low_95,
        ci_upper_95=ci_high_95,
        is_flat_profile=is_flat,
    )


def compare_models(
    data: Union[Data1D, str, tuple],
    candidate_specs: Sequence[Dict[str, Any]],
    method: str = "amoeba",
    steps: int = 200,
) -> ModelComparisonReport:
    """Fit and statistically compare alternative physical SAS models on the same dataset."""
    data_1d = load_sans_data(data)
    candidates: List[ModelCandidateEvaluation] = []
    n_data = len(data_1d.x)

    for spec in candidate_specs:
        m_name = spec["model_name"]
        init_p = spec["initial_params"]
        bounds = spec.get("param_bounds")
        fixed = spec.get("fixed_params")

        res = fit_model(
            data=data_1d,
            model_name=m_name,
            initial_params=init_p,
            param_bounds=bounds,
            fixed_params=fixed,
            method=method,
            steps=steps,
        )

        k = len(res.free_params)
        # Akaike Information Criterion: AIC = 2k + Chi2
        aic = 2.0 * k + res.chisq
        # Bayesian Information Criterion: BIC = k * ln(n) + Chi2
        bic = k * np.log(max(n_data, 1)) + res.chisq

        candidates.append(
            ModelCandidateEvaluation(
                model_name=m_name,
                fit_result=res,
                k_params=k,
                n_data=n_data,
                chisq=res.chisq,
                rchisq=res.rchisq,
                aic=aic,
                bic=bic,
                runs_test_p=res.runs_test_p,
            )
        )

    # Sort candidates by AIC
    candidates.sort(key=lambda c: c.aic)
    best_candidate = candidates[0]
    min_aic = best_candidate.aic

    # Compute delta AIC and relative likelihood
    for c in candidates:
        c.delta_aic = c.aic - min_aic
        c.relative_likelihood = float(np.exp(-0.5 * c.delta_aic))

    # Detect ambiguity: if second-best candidate has Delta AIC < 2.0
    is_ambiguous = False
    ambiguity_msg = "Unique model identified decisively by AIC."
    if len(candidates) > 1 and candidates[1].delta_aic <= 2.0:
        is_ambiguous = True
        ambiguity_msg = (
            f"Model ambiguity: '{candidates[1].model_name}' has Delta AIC = {candidates[1].delta_aic:.2f} <= 2.0. "
            "Data cannot distinguish between these physical forms."
        )

    return ModelComparisonReport(
        candidates=candidates,
        best_model_name=best_candidate.model_name,
        is_ambiguous=is_ambiguous,
        ambiguity_message=ambiguity_msg,
    )


def assess_experiment_resolution(
    q: np.ndarray,
    intensity_a: np.ndarray,
    intensity_b: np.ndarray,
    measurement_sigma: np.ndarray,
    candidate_labels: Tuple[str, str] = ("Model A", "Model B"),
    systematic_fraction: float = 0.02,
    threshold_sigma: float = 3.0,
) -> ResolutionAssessment:
    """Assess whether a proposed experiment resolves candidate ambiguous solutions above noise and systematic errors."""
    q_arr = np.asarray(q, dtype=float)
    ia = np.asarray(intensity_a, dtype=float)
    ib = np.asarray(intensity_b, dtype=float)
    meas_sig = np.asarray(measurement_sigma, dtype=float)

    delta_i = np.abs(ia - ib)
    # Mean intensity for systematic error scaling
    mean_i = 0.5 * (ia + ib)
    sys_err = systematic_fraction * mean_i
    total_sig = np.sqrt(meas_sig**2 + sys_err**2)
    safe_total_sig = np.where(total_sig > 0, total_sig, 1e-12)

    separation = delta_i / safe_total_sig
    max_sep = float(np.max(separation))
    max_idx = int(np.argmax(separation))
    q_max = float(q_arr[max_idx])

    resolves = max_sep >= threshold_sigma

    return ResolutionAssessment(
        candidate_labels=candidate_labels,
        q=q_arr,
        intensity_a=ia,
        intensity_b=ib,
        delta_i=delta_i,
        projected_sigma=total_sig,
        systematic_fraction=systematic_fraction,
        separation_ratio=separation,
        max_separation=max_sep,
        q_max_separation=q_max,
        resolves_ambiguity=resolves,
        threshold_sigma=threshold_sigma,
    )
