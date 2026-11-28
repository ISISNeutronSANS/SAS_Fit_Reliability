"""Unit tests for structural ambiguity analysis and experiment resolution."""

from __future__ import annotations

import numpy as np
import pytest

from sas_reliability.forward import evaluate_forward
from sas_reliability.ambiguity import (
    MultiStartResult,
    ProfileFitResult,
    ModelComparisonReport,
    assess_experiment_resolution,
    compare_models,
    run_multistart_fits,
    run_profile_fit,
)


def test_multistart_fits():
    q = np.geomspace(0.01, 0.25, 25)
    true_p = {"radius": 60.0, "scale": 1.0, "background": 0.001, "sld": 3.0, "sld_solvent": 1.0}
    y_true = evaluate_forward("sphere", q, true_p)
    dy = np.sqrt((0.03 * y_true) ** 2 + 1e-4)
    np.random.seed(42)
    y_obs = y_true + np.random.normal(0, dy)

    res = run_multistart_fits(
        data=(q, y_obs, dy),
        model_name="sphere",
        base_params=true_p,
        param_bounds={"radius": (30.0, 90.0)},
        fixed_params=["scale", "background", "sld", "sld_solvent"],
        n_starts=3,
        delta_chisq_threshold=4.0,
        tolerance_rel_spread=0.2,
        steps=80,
    )

    assert isinstance(res, MultiStartResult)
    assert len(res.all_runs) == 3
    assert len(res.acceptable_solutions) >= 1
    assert "radius" in res.parameter_spreads
    assert abs(res.best_solution.fitted_params["radius"] - 60.0) < 2.0
    # True model should not be structurally ambiguous for sphere radius
    assert res.is_structurally_ambiguous is False


def test_profile_fit():
    q = np.geomspace(0.01, 0.25, 25)
    true_p = {"radius": 50.0, "scale": 1.0, "background": 0.001, "sld": 3.0, "sld_solvent": 1.0}
    y_true = evaluate_forward("sphere", q, true_p)
    dy = np.sqrt((0.03 * y_true) ** 2 + 1e-4)

    grid = np.linspace(45.0, 55.0, 5)
    res = run_profile_fit(
        data=(q, y_true, dy),
        model_name="sphere",
        base_params=true_p,
        target_param="radius",
        grid_values=grid,
        fixed_params=["scale", "background", "sld", "sld_solvent"],
        steps=50,
    )

    assert isinstance(res, ProfileFitResult)
    assert len(res.points) == 5
    assert abs(res.best_value - 50.0) < 1.0
    assert res.min_chisq >= 0.0
    assert res.is_flat_profile is False


def test_compare_models():
    q = np.geomspace(0.01, 0.2, 25)
    sphere_p = {"radius": 50.0, "scale": 1.0, "background": 0.001, "sld": 3.0, "sld_solvent": 1.0}
    y_sphere = evaluate_forward("sphere", q, sphere_p)
    dy = np.sqrt((0.03 * y_sphere) ** 2 + 1e-4)

    specs = [
        {
            "model_name": "sphere",
            "initial_params": {"radius": 48.0, "scale": 1.0, "background": 0.001, "sld": 3.0, "sld_solvent": 1.0},
            "fixed_params": ["scale", "background", "sld", "sld_solvent"],
        },
        {
            "model_name": "cylinder",
            "initial_params": {"radius": 30.0, "length": 100.0, "scale": 1.0, "background": 0.001, "sld": 3.0, "sld_solvent": 1.0},
            "fixed_params": ["scale", "background", "sld", "sld_solvent"],
        },
    ]

    report = compare_models(data=(q, y_sphere, dy), candidate_specs=specs, steps=80)
    assert isinstance(report, ModelComparisonReport)
    assert len(report.candidates) == 2
    # Sphere generated data should prefer sphere model (lower AIC)
    assert report.best_model_name == "sphere"


def test_assess_experiment_resolution():
    q = np.geomspace(0.01, 0.3, 30)
    ia = 100.0 / (1.0 + (q * 50) ** 2)
    ib = 100.0 / (1.0 + (q * 70) ** 2)
    sigma = 0.5 * np.ones_like(q)

    res = assess_experiment_resolution(
        q=q,
        intensity_a=ia,
        intensity_b=ib,
        measurement_sigma=sigma,
        systematic_fraction=0.01,
        threshold_sigma=3.0,
    )
    assert res.max_separation > 3.0
    assert res.resolves_ambiguity is True

    # If uncertainty is overwhelmingly large, it should not resolve
    huge_sigma = 50.0 * np.ones_like(q)
    res_unresolved = assess_experiment_resolution(
        q=q,
        intensity_a=ia,
        intensity_b=ib,
        measurement_sigma=huge_sigma,
        threshold_sigma=3.0,
    )
    assert res_unresolved.resolves_ambiguity is False
