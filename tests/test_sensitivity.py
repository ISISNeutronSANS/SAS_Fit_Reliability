"""Unit tests for q-resolved sensitivity analysis."""

from __future__ import annotations

import numpy as np
import pytest

from sas_reliability.forward import evaluate_forward
from sas_reliability.sensitivity import (
    PerturbationSpec,
    SensitivityCurve,
    SensitivityReport,
    analyze_q_sensitivity,
)


def test_perturbation_spec():
    spec_rel = PerturbationSpec(param_name="radius", delta=0.1, is_relative=True)
    assert abs(spec_rel.get_perturbed_value(50.0) - 55.0) < 1e-6
    assert spec_rel.get_label() == "radius (+10.0%)"

    spec_abs = PerturbationSpec(param_name="radius", delta=-2.5, is_relative=False)
    assert abs(spec_abs.get_perturbed_value(50.0) - 47.5) < 1e-6
    assert spec_abs.get_label() == "radius (-2.5)"


def test_analyze_q_sensitivity():
    q = np.geomspace(0.01, 0.3, 30)
    params = {"radius": 60.0, "scale": 1.0, "background": 0.001, "sld": 3.0, "sld_solvent": 1.0}
    intensity = evaluate_forward("sphere", q, params)
    uncertainty = 0.05 * intensity

    report = analyze_q_sensitivity(
        model_name="sphere",
        q=q,
        uncertainty=uncertainty,
        base_params=params,
        perturbations=["radius", "scale"],
        default_relative_step=0.05,
        identifiability_threshold=2.0,
    )

    assert isinstance(report, SensitivityReport)
    assert "radius" in report.curves
    assert "scale" in report.curves

    radius_curve = report.curves["radius"]
    assert radius_curve.max_standardized_change > 0
    assert radius_curve.q_at_max_sensitivity > 0
    assert len(radius_curve.standardized_change) == len(q)
    assert "radius" in report.identifiable_params

    summary_text = report.summary()
    assert "Q-Resolved Sensitivity Analysis" in summary_text
    assert "radius" in summary_text
