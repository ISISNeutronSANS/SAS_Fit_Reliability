"""Q-resolved parameter sensitivity analysis for SAS data.

Evaluates how predicted intensity changes across momentum transfer q under
controlled, scientifically interpretable perturbations, normalized by measurement
uncertainty (Delta I(q) / sigma(q)).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Union

import numpy as np

from sas_reliability.forward import evaluate_forward


@dataclass
class PerturbationSpec:
    """Specification for perturbing a parameter."""

    param_name: str
    delta: float = 0.05
    is_relative: bool = True
    label: Optional[str] = None

    def get_perturbed_value(self, base_val: float) -> float:
        if self.is_relative:
            return base_val * (1.0 + self.delta)
        return base_val + self.delta

    def get_label(self) -> str:
        if self.label:
            return self.label
        if self.is_relative:
            sign = "+" if self.delta >= 0 else ""
            return f"{self.param_name} ({sign}{self.delta * 100:.1f}%)"
        sign = "+" if self.delta >= 0 else ""
        return f"{self.param_name} ({sign}{self.delta:.3g})"


@dataclass
class SensitivityCurve:
    """Container for a single parameter's q-resolved sensitivity curve."""

    param_name: str
    base_value: float
    perturbed_value: float
    delta_applied: float
    is_relative: bool
    label: str
    q: np.ndarray
    base_intensity: np.ndarray
    perturbed_intensity: np.ndarray
    delta_intensity: np.ndarray
    uncertainty: np.ndarray
    standardized_change: np.ndarray  # Delta I(q) / sigma(q)
    max_standardized_change: float
    q_at_max_sensitivity: float
    integrated_sensitivity: float
    sensitive_q_range: Optional[tuple[float, float]] = None


@dataclass
class SensitivityReport:
    """Full sensitivity report across multiple parameters."""

    model_name: str
    base_params: Dict[str, float]
    curves: Dict[str, SensitivityCurve] = field(default_factory=dict)
    identifiable_params: List[str] = field(default_factory=list)
    weakly_constrained_params: List[str] = field(default_factory=list)
    sensitivity_threshold: float = 2.0

    def summary(self) -> str:
        """Text summary of parameter sensitivity results."""
        lines = [
            f"=== Q-Resolved Sensitivity Analysis: {self.model_name} ===",
            f"Threshold for identifiability: max |Delta I / sigma| >= {self.sensitivity_threshold:.1f}",
            f"Identifiable parameters ({len(self.identifiable_params)}): {', '.join(self.identifiable_params) or 'None'}",
            f"Weakly constrained parameters ({len(self.weakly_constrained_params)}): {', '.join(self.weakly_constrained_params) or 'None'}",
            "Details per parameter:",
        ]
        for name, c in self.curves.items():
            q_range_str = f"[{c.sensitive_q_range[0]:.4f}, {c.sensitive_q_range[1]:.4f}]" if c.sensitive_q_range else "N/A"
            lines.append(
                f"  * {c.label}: max |Delta I / sigma| = {c.max_standardized_change:.2f} at q = {c.q_at_max_sensitivity:.4f} A^-1, "
                f"integrated |Delta I / sigma| dq = {c.integrated_sensitivity:.2f}, peak q-range = {q_range_str}"
            )
        return "\n".join(lines)


def analyze_q_sensitivity(
    model_name: str,
    q: np.ndarray,
    uncertainty: np.ndarray,
    base_params: Dict[str, float],
    perturbations: Optional[Sequence[Union[PerturbationSpec, str]]] = None,
    default_relative_step: float = 0.05,
    identifiability_threshold: float = 2.0,
) -> SensitivityReport:
    """Perform q-resolved perturbation analysis on a SAS model.

    Parameters
    ----------
    model_name : str
        The sasmodels model name.
    q : np.ndarray
        Array of q values.
    uncertainty : np.ndarray
        Measurement uncertainty sigma(q).
    base_params : Dict[str, float]
        Baseline fitted or reference parameter values.
    perturbations : Optional[Sequence[Union[PerturbationSpec, str]]]
        Specific perturbations to run. If strings, interpreted as parameter names
        perturbed by default_relative_step. If None, all numeric base_params are analyzed.
    default_relative_step : float
        Default fractional shift (e.g. 0.05 for +5%).
    identifiability_threshold : float
        Standardized change threshold (in units of sigma) to classify parameter as identifiable.

    Returns
    -------
    SensitivityReport
        The computed sensitivity curves and identifiability classifications.
    """
    q_arr = np.asarray(q, dtype=float)
    sigma_arr = np.asarray(uncertainty, dtype=float)
    safe_sigma = np.where(sigma_arr > 0, sigma_arr, 1.0)

    # Base forward intensity
    base_i = evaluate_forward(model_name, q_arr, base_params)

    # Build perturbation specifications
    specs: List[PerturbationSpec] = []
    if perturbations is None:
        for p_name in base_params:
            specs.append(PerturbationSpec(param_name=p_name, delta=default_relative_step, is_relative=True))
    else:
        for item in perturbations:
            if isinstance(item, str):
                specs.append(PerturbationSpec(param_name=item, delta=default_relative_step, is_relative=True))
            elif isinstance(item, PerturbationSpec):
                specs.append(item)
            else:
                raise TypeError(f"Invalid perturbation specification: {item}")

    curves: Dict[str, SensitivityCurve] = {}
    identifiable: List[str] = []
    weakly_constrained: List[str] = []

    for spec in specs:
        p_name = spec.param_name
        if p_name not in base_params:
            continue

        base_val = float(base_params[p_name])
        pert_val = spec.get_perturbed_value(base_val)

        # Evaluate perturbed model
        perturbed_params = dict(base_params)
        perturbed_params[p_name] = pert_val
        pert_i = evaluate_forward(model_name, q_arr, perturbed_params)

        delta_i = pert_i - base_i
        std_change = delta_i / safe_sigma
        abs_std_change = np.abs(std_change)

        max_change = float(np.max(abs_std_change))
        max_idx = int(np.argmax(abs_std_change))
        q_max = float(q_arr[max_idx])

        # Integrated sensitivity: trapezoidal integral over q
        integrated = float(np.trapezoid(abs_std_change, q_arr)) if len(q_arr) > 1 else max_change

        # Find significant q range (where |Delta I / sigma| > 0.5 * max_change)
        sig_indices = np.where(abs_std_change >= 0.5 * max_change)[0]
        if len(sig_indices) > 0:
            sensitive_q_range = (float(q_arr[sig_indices[0]]), float(q_arr[sig_indices[-1]]))
        else:
            sensitive_q_range = None

        curve = SensitivityCurve(
            param_name=p_name,
            base_value=base_val,
            perturbed_value=pert_val,
            delta_applied=spec.delta,
            is_relative=spec.is_relative,
            label=spec.get_label(),
            q=q_arr,
            base_intensity=base_i,
            perturbed_intensity=pert_i,
            delta_intensity=delta_i,
            uncertainty=sigma_arr,
            standardized_change=std_change,
            max_standardized_change=max_change,
            q_at_max_sensitivity=q_max,
            integrated_sensitivity=integrated,
            sensitive_q_range=sensitive_q_range,
        )

        curves[p_name] = curve
        if max_change >= identifiability_threshold:
            identifiable.append(p_name)
        else:
            weakly_constrained.append(p_name)

    return SensitivityReport(
        model_name=model_name,
        base_params=base_params,
        curves=curves,
        identifiable_params=identifiable,
        weakly_constrained_params=weakly_constrained,
        sensitivity_threshold=identifiability_threshold,
    )
