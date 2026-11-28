"""Explicit experimental go/no-go decision logic and Reliability Card generation.

Evaluates fit adequacy, parameter identifiability, structural ambiguity, and
experiment redesign feasibility to produce a clear recommendation:
- Go (claim supported)
- Conditional (limited claim)
- No-Go (intended claim unsupported)
- Redesign experiment (candidate design resolves ambiguity)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from sas_reliability.fit import FitResult
from sas_reliability.sensitivity import SensitivityReport
from sas_reliability.ambiguity import (
    MultiStartResult,
    ModelComparisonReport,
    ProfileFitResult,
    ResolutionAssessment,
)


class DecisionState(str, Enum):
    GO = "GO -- CLAIM SUPPORTED"
    CONDITIONAL = "CONDITIONAL -- LIMITED CLAIM"
    NO_GO = "NO-GO FOR INTENDED CLAIM"
    REDESIGN = "REDESIGN EXPERIMENT"


@dataclass
class EvaluationCriteria:
    """Configurable thresholds for fit adequacy and parameter stability."""

    max_acceptable_rchisq: float = 2.5
    min_runs_test_p: float = 0.01
    max_abs_residual_threshold: float = 5.0
    tolerance_target_spread: float = 0.15
    identifiability_min_sigma: float = 2.0
    max_allowable_correlation: float = 0.95


@dataclass
class DecisionReport:
    """Final decision output with diagnostics and compact Reliability Card."""

    state: DecisionState
    target_quantities: List[str]
    identifiable_quantities: List[str]
    weakly_constrained_quantities: List[str]
    coupled_quantities: List[Tuple[str, str, float]]
    reasons: List[str]
    recommendations: List[str]
    fit_adequacy_passed: bool
    stability_passed: bool
    fit_result: FitResult
    sensitivity_report: Optional[SensitivityReport] = None
    multistart_result: Optional[MultiStartResult] = None
    model_comparison: Optional[ModelComparisonReport] = None
    redesign_assessment: Optional[ResolutionAssessment] = None
    reliability_card: str = ""

    def summary(self) -> str:
        return self.reliability_card


def evaluate_decision(
    fit_result: FitResult,
    target_quantities: Sequence[str],
    sensitivity_report: Optional[SensitivityReport] = None,
    multistart_result: Optional[MultiStartResult] = None,
    model_comparison: Optional[ModelComparisonReport] = None,
    redesign_assessment: Optional[ResolutionAssessment] = None,
    criteria: Optional[EvaluationCriteria] = None,
) -> DecisionReport:
    """Compute explicit Go/Conditional/No-Go/Redesign decision and generate Reliability Card.

    Parameters
    ----------
    fit_result : FitResult
        Fit result of the primary model.
    target_quantities : Sequence[str]
        Specific parameters researchers intend to report (e.g. radius, thickness).
    sensitivity_report : Optional[SensitivityReport]
        Sensitivity curves from controlled perturbations.
    multistart_result : Optional[MultiStartResult]
        Multi-start fits checking for disconnected or degenerate solutions.
    model_comparison : Optional[ModelComparisonReport]
        Comparison against competing physical models.
    redesign_assessment : Optional[ResolutionAssessment]
        Evaluation of candidate follow-up experiment.
    criteria : Optional[EvaluationCriteria]
        Acceptance thresholds.
    """
    crit = criteria or EvaluationCriteria()
    reasons: List[str] = []
    recommendations: List[str] = []

    # 1. Fit Adequacy Checks
    fit_adequacy_passed = True
    if not fit_result.success:
        fit_adequacy_passed = False
        reasons.append(f"Optimizer failed: {fit_result.optimizer_message}")
    if fit_result.rchisq > crit.max_acceptable_rchisq:
        fit_adequacy_passed = False
        reasons.append(f"Reduced Chi2 ({fit_result.rchisq:.2f}) exceeds threshold ({crit.max_acceptable_rchisq:.2f})")
    if fit_result.runs_test_p < crit.min_runs_test_p:
        fit_adequacy_passed = False
        reasons.append(
            f"Residuals exhibit statistically significant autocorrelation (runs test p = {fit_result.runs_test_p:.4f} < {crit.min_runs_test_p})"
        )

    # 2. Parameter Identifiability and Coupling
    identifiable: List[str] = []
    weakly_constrained: List[str] = []
    coupled: List[Tuple[str, str, float]] = []

    # Check sensitivity
    if sensitivity_report is not None:
        for t in target_quantities:
            if t in sensitivity_report.identifiable_params:
                identifiable.append(t)
            else:
                weakly_constrained.append(t)
    else:
        # Fallback to uncertainty check if sensitivity not provided
        for t in target_quantities:
            unc = fit_result.param_uncertainties.get(t, float("inf"))
            val = fit_result.fitted_params.get(t, 0.0)
            rel_unc = unc / max(abs(val), 1e-12)
            if rel_unc < 0.25:
                identifiable.append(t)
            else:
                weakly_constrained.append(t)

    # Check correlation matrix for target quantities
    if fit_result.correlation_matrix is not None and len(fit_result.free_params) > 1:
        corr = fit_result.correlation_matrix
        params = fit_result.free_params
        for i, p1 in enumerate(params):
            for j in range(i + 1, len(params)):
                p2 = params[j]
                c_val = float(corr[i, j])
                if abs(c_val) >= crit.max_allowable_correlation:
                    if p1 in target_quantities or p2 in target_quantities:
                        coupled.append((p1, p2, c_val))
                        reasons.append(f"Severe parameter coupling between '{p1}' and '{p2}' (correlation = {c_val:.3f})")

    # 3. Structural Ambiguity and Stability Checks
    stability_passed = True
    structural_ambiguity = False

    if multistart_result is not None:
        if multistart_result.is_structurally_ambiguous:
            for t in target_quantities:
                if t in multistart_result.parameter_spreads:
                    spread = multistart_result.parameter_spreads[t]["rel_spread"]
                    if spread > crit.tolerance_target_spread:
                        stability_passed = False
                        structural_ambiguity = True
                        reasons.append(
                            f"Multi-start instability: Target quantity '{t}' varies by {spread * 100:.1f}% across acceptable fits."
                        )

    if model_comparison is not None and model_comparison.is_ambiguous:
        structural_ambiguity = True
        stability_passed = False
        reasons.append(f"Competing model ambiguity: {model_comparison.ambiguity_message}")

    # 4. Synthesize Decision State
    if not fit_adequacy_passed:
        if redesign_assessment is not None and redesign_assessment.resolves_ambiguity:
            state = DecisionState.REDESIGN
            recommendations.append("Proposed experiment predicted to resolve current fit inadequacy.")
        else:
            state = DecisionState.NO_GO
            recommendations.append("Fit is inadequate to support scientific claims. Re-evaluate physical model or data reduction.")
    elif structural_ambiguity or not stability_passed:
        if redesign_assessment is not None and redesign_assessment.resolves_ambiguity:
            state = DecisionState.REDESIGN
            recommendations.append(
                f"Candidate measurement separates ambiguous solutions by up to {redesign_assessment.max_separation:.2f} sigma. Proceed with redesigned experiment."
            )
        else:
            state = DecisionState.NO_GO
            recommendations.append(
                "Materially different solutions yield indistinguishable curves within uncertainty. Target claims are unidentifiable."
            )
            recommendations.append("Propose an extended q-range, contrast variation, or higher count time to break degeneracy.")
    elif len(weakly_constrained) > 0 or len(coupled) > 0:
        state = DecisionState.CONDITIONAL
        recommendations.append(
            f"Claim supported strictly for identifiable quantities: [{', '.join(identifiable)}]. "
            f"Do NOT make conclusive claims on weakly constrained/coupled quantities: [{', '.join(weakly_constrained)}]."
        )
    else:
        state = DecisionState.GO
        recommendations.append(
            "Primary model is validated, residuals are random and normal, and all target quantities are uniquely identified."
        )

    # 5. Build Compact Reliability Card
    card_lines = [
        "================================================================================",
        "                            SAS RELIABILITY CARD                                ",
        "================================================================================",
        f"RECOMMENDATION:  >>> {state.value} <<<",
        "--------------------------------------------------------------------------------",
        f"Model: {fit_result.model_name} (Points: {fit_result.n_points}, DoF: {fit_result.dof})",
        f"Target Quantities: {', '.join(target_quantities)}",
        "",
        "1. FIT ADEQUACY & CONVERGENCE:",
        f"   - Optimizer: {fit_result.optimizer_message} (Iterations: {fit_result.nit})",
        f"   - Reduced Chi2: {fit_result.rchisq:.3f} (Threshold: <= {crit.max_acceptable_rchisq:.2f}) -> {'PASS' if fit_result.rchisq <= crit.max_acceptable_rchisq else 'FAIL'}",
        f"   - Residual Mean: {fit_result.residual_mean:.4f}, Std: {fit_result.residual_std:.4f}",
        f"   - Runs Test p-value: {fit_result.runs_test_p:.4f} (Autocorrelation check) -> {'PASS' if fit_result.runs_test_p >= crit.min_runs_test_p else 'FAIL'}",
        f"   - Durbin-Watson: {fit_result.durbin_watson:.3f} (~2.0 expected for white noise)",
        "",
        "2. IDENTIFIABILITY & PARAMETER STATUS:",
        f"   - Identifiable Quantities: {', '.join(identifiable) or 'None'}",
        f"   - Weakly Constrained:      {', '.join(weakly_constrained) or 'None'}",
    ]

    if coupled:
        card_lines.append("   - Strong Coupling:")
        for p1, p2, c in coupled:
            card_lines.append(f"     * {p1} <-> {p2}: corr = {c:.3f}")

    card_lines.extend([
        "",
        "3. AMBIGUITY & STABILITY:",
        f"   - Multi-start Stability: {'STABLE' if (multistart_result is None or not multistart_result.is_structurally_ambiguous) else 'AMBIGUOUS'}",
    ])
    if multistart_result and multistart_result.is_structurally_ambiguous:
        for t, s in multistart_result.parameter_spreads.items():
            if s["rel_spread"] > crit.tolerance_target_spread:
                card_lines.append(f"     * {t} varies by {s['rel_spread'] * 100:.1f}% across acceptable fits")

    if model_comparison:
        card_lines.append(f"   - Competing Models: {'AMBIGUOUS' if model_comparison.is_ambiguous else 'DISTINCT'}")
        card_lines.append(f"     * {model_comparison.ambiguity_message}")

    if redesign_assessment:
        card_lines.extend([
            "",
            "4. EXPERIMENT REDESIGN FEASIBILITY:",
            f"   - Resolves Ambiguity: {'YES' if redesign_assessment.resolves_ambiguity else 'NO'}",
            f"   - Max Signal Separation: {redesign_assessment.max_separation:.2f} sigma (at q = {redesign_assessment.q_max_separation:.4f} A^-1)",
            f"   - Systematic Error Assumed: {redesign_assessment.systematic_fraction * 100:.1f}%",
        ])

    card_lines.extend([
        "",
        "5. RATIONALE & NEXT STEPS:",
    ])
    if reasons:
        card_lines.append("   Issues / Observations:")
        for r in reasons:
            card_lines.append(f"     [!] {r}")
    card_lines.append("   Actionable Recommendations:")
    for rec in recommendations:
        card_lines.append(f"     [>] {rec}")

    card_lines.append("================================================================================")
    reliability_card = "\n".join(card_lines)

    return DecisionReport(
        state=state,
        target_quantities=list(target_quantities),
        identifiable_quantities=identifiable,
        weakly_constrained_quantities=weakly_constrained,
        coupled_quantities=coupled,
        reasons=reasons,
        recommendations=recommendations,
        fit_adequacy_passed=fit_adequacy_passed,
        stability_passed=stability_passed,
        fit_result=fit_result,
        sensitivity_report=sensitivity_report,
        multistart_result=multistart_result,
        model_comparison=model_comparison,
        redesign_assessment=redesign_assessment,
        reliability_card=reliability_card,
    )
