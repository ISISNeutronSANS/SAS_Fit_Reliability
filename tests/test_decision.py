"""Unit tests for decision logic, Reliability Card generation, and report export."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest

from sas_reliability.fit import FitResult
from sas_reliability.sensitivity import SensitivityCurve, SensitivityReport
from sas_reliability.ambiguity import (
    MultiStartResult,
    ModelComparisonReport,
    ResolutionAssessment,
)
from sas_reliability.decision import (
    DecisionReport,
    DecisionState,
    EvaluationCriteria,
    evaluate_decision,
)
from sas_reliability.report import export_full_reliability_report


def _make_dummy_fit_result(
    rchisq: float = 1.05,
    runs_test_p: float = 0.5,
    success: bool = True,
    radius: float = 50.0,
    radius_unc: float = 0.5,
) -> FitResult:
    q = np.geomspace(0.01, 0.3, 30)
    i_obs = 100.0 / (1.0 + (q * radius) ** 2)
    di_obs = 0.05 * i_obs
    i_fit = i_obs.copy()
    residuals = np.random.normal(0, 1, len(q))

    return FitResult(
        model_name="sphere",
        fitted_params={"radius": radius, "scale": 1.0, "background": 0.001},
        param_uncertainties={"radius": radius_unc, "scale": 0.02},
        initial_params={"radius": radius, "scale": 1.0, "background": 0.001},
        fixed_params=["background"],
        free_params=["radius", "scale"],
        chisq=len(q) * rchisq,
        rchisq=rchisq,
        dof=len(q) - 2,
        n_points=len(q),
        residuals=residuals,
        q=q,
        i_obs=i_obs,
        di_obs=di_obs,
        i_fit=i_fit,
        covariance_matrix=np.diag([radius_unc**2, 0.02**2]),
        correlation_matrix=np.eye(2),
        optimizer_status=0,
        optimizer_message="Converged",
        success=success,
        nit=45,
        residual_mean=0.01,
        residual_std=1.02,
        max_abs_residual=2.4,
        runs_test_p=runs_test_p,
        durbin_watson=1.98,
    )


def test_decision_go():
    fit_res = _make_dummy_fit_result()
    sens_report = SensitivityReport(
        model_name="sphere",
        base_params=fit_res.fitted_params,
        identifiable_params=["radius", "scale"],
        weakly_constrained_params=[],
    )

    decision = evaluate_decision(
        fit_result=fit_res,
        target_quantities=["radius"],
        sensitivity_report=sens_report,
    )

    assert decision.state == DecisionState.GO
    assert "radius" in decision.identifiable_quantities
    assert len(decision.weakly_constrained_quantities) == 0
    assert "SAS RELIABILITY CARD" in decision.reliability_card
    assert "GO -- CLAIM SUPPORTED" in decision.reliability_card


def test_decision_conditional_weakly_constrained():
    fit_res = _make_dummy_fit_result()
    sens_report = SensitivityReport(
        model_name="sphere",
        base_params=fit_res.fitted_params,
        identifiable_params=["scale"],
        weakly_constrained_params=["radius"],
    )

    decision = evaluate_decision(
        fit_result=fit_res,
        target_quantities=["radius"],
        sensitivity_report=sens_report,
    )

    assert decision.state == DecisionState.CONDITIONAL
    assert "radius" in decision.weakly_constrained_quantities
    assert "CONDITIONAL -- LIMITED CLAIM" in decision.reliability_card


def test_decision_nogo_structural_ambiguity():
    fit_res = _make_dummy_fit_result()
    sens_report = SensitivityReport(
        model_name="sphere",
        base_params=fit_res.fitted_params,
        identifiable_params=["radius"],
        weakly_constrained_params=[],
    )

    # Multi-start with wide spread in target quantity
    multistart_res = MultiStartResult(
        model_name="sphere",
        all_runs=[fit_res, fit_res],
        acceptable_solutions=[fit_res, fit_res],
        best_solution=fit_res,
        delta_chisq_threshold=4.0,
        parameter_spreads={"radius": {"min": 35.0, "max": 75.0, "rel_spread": 0.8, "mean": 55.0}},
        is_structurally_ambiguous=True,
        max_curve_discrepancy_sigma=0.3,
    )

    decision = evaluate_decision(
        fit_result=fit_res,
        target_quantities=["radius"],
        sensitivity_report=sens_report,
        multistart_result=multistart_res,
    )

    assert decision.state == DecisionState.NO_GO
    assert "NO-GO FOR INTENDED CLAIM" in decision.reliability_card


def test_decision_redesign():
    fit_res = _make_dummy_fit_result()
    multistart_res = MultiStartResult(
        model_name="sphere",
        all_runs=[fit_res, fit_res],
        acceptable_solutions=[fit_res, fit_res],
        best_solution=fit_res,
        delta_chisq_threshold=4.0,
        parameter_spreads={"radius": {"min": 35.0, "max": 75.0, "rel_spread": 0.8, "mean": 55.0}},
        is_structurally_ambiguous=True,
        max_curve_discrepancy_sigma=0.3,
    )

    # Candidate redesign measurement successfully distinguishes the solutions (separation > 3 sigma)
    q = fit_res.q
    ia = fit_res.i_obs
    ib = 100.0 / (1.0 + (q * 75.0) ** 2)
    res_assess = ResolutionAssessment(
        candidate_labels=("Sol A (R=35)", "Sol B (R=75)"),
        q=q,
        intensity_a=ia,
        intensity_b=ib,
        delta_i=np.abs(ia - ib),
        projected_sigma=0.02 * ia,
        systematic_fraction=0.02,
        separation_ratio=np.ones_like(q) * 4.5,
        max_separation=4.5,
        q_max_separation=0.05,
        resolves_ambiguity=True,
        threshold_sigma=3.0,
    )

    decision = evaluate_decision(
        fit_result=fit_res,
        target_quantities=["radius"],
        multistart_result=multistart_res,
        redesign_assessment=res_assess,
    )

    assert decision.state == DecisionState.REDESIGN
    assert "REDESIGN EXPERIMENT" in decision.reliability_card


def test_export_full_reliability_report():
    fit_res = _make_dummy_fit_result()
    sens_report = SensitivityReport(
        model_name="sphere",
        base_params=fit_res.fitted_params,
        identifiable_params=["radius"],
        weakly_constrained_params=[],
    )
    decision = evaluate_decision(
        fit_result=fit_res,
        target_quantities=["radius"],
        sensitivity_report=sens_report,
    )

    with tempfile.TemporaryDirectory() as tmp_dir:
        files = export_full_reliability_report(decision, tmp_dir, prefix="test_eval")
        assert "card_txt" in files
        assert "details_txt" in files
        assert "fit_residuals_png" in files
        assert Path(files["card_txt"]).is_file()
        assert Path(files["details_txt"]).is_file()
        assert Path(files["fit_residuals_png"]).is_file()
        assert Path(files["card_txt"]).stat().st_size > 0
