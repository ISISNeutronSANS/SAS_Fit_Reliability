"""Unit tests for sas_reliability fitting and residual diagnostics."""

from __future__ import annotations

import numpy as np
import pytest

from sas_reliability.forward import evaluate_forward
from sas_reliability.fit import (
    calculate_residual_diagnostics,
    compute_parameter_covariance,
    fit_model,
)


def test_calculate_residual_diagnostics():
    # Test with standard normal residuals
    np.random.seed(42)
    res = np.random.normal(0, 1, 100)
    diag = calculate_residual_diagnostics(res)
    assert abs(diag["mean"]) < 0.3
    assert abs(diag["std"] - 1.0) < 0.3
    assert diag["runs_test_p"] > 0.01
    assert 1.5 < diag["durbin_watson"] < 2.5

    # Test with strongly correlated/biased residuals
    correlated_res = np.linspace(-3, 3, 50)
    diag_corr = calculate_residual_diagnostics(correlated_res)
    # Correlation should produce very low runs test p-value and low DW
    assert diag_corr["runs_test_p"] < 0.05
    assert diag_corr["durbin_watson"] < 1.0


def test_compute_parameter_covariance():
    q = np.geomspace(0.01, 0.3, 30)
    params = {"radius": 50.0, "scale": 1.0, "background": 0.001, "sld": 3.0, "sld_solvent": 1.0}
    intensity = evaluate_forward("sphere", q, params)
    sigma = 0.05 * intensity
    free_params = ["radius", "scale"]

    cov, corr, unc = compute_parameter_covariance("sphere", q, params, sigma, free_params)
    assert cov.shape == (2, 2)
    assert corr.shape == (2, 2)
    assert np.all(np.diag(cov) > 0)
    assert "radius" in unc
    assert "scale" in unc
    assert unc["radius"] > 0
    assert unc["scale"] > 0


def test_fit_model_amoeba_sphere():
    q = np.geomspace(0.01, 0.25, 35)
    true_params = {"radius": 60.0, "scale": 1.0, "background": 0.0005, "sld": 3.0, "sld_solvent": 1.0}
    true_y = evaluate_forward("sphere", q, true_params)
    dy = 0.03 * true_y
    np.random.seed(123)
    y_obs = true_y + np.random.normal(0, dy)

    # Initial guess offset from true radius
    init_params = {"radius": 52.0, "scale": 1.0, "background": 0.0005, "sld": 3.0, "sld_solvent": 1.0}
    fixed = ["scale", "background", "sld", "sld_solvent"]

    res = fit_model(
        data=(q, y_obs, dy),
        model_name="sphere",
        initial_params=init_params,
        param_bounds={"radius": (20.0, 100.0)},
        fixed_params=fixed,
        method="amoeba",
        steps=100,
    )

    assert res.success is True
    assert abs(res.fitted_params["radius"] - 60.0) < 2.0
    assert res.rchisq < 3.0
    assert "radius" in res.param_uncertainties
    assert len(res.residuals) == len(q)
    assert res.runs_test_p > 0.01


def test_fit_model_lm_sphere():
    q = np.geomspace(0.01, 0.25, 35)
    true_params = {"radius": 60.0, "scale": 1.0, "background": 0.0005, "sld": 3.0, "sld_solvent": 1.0}
    true_y = evaluate_forward("sphere", q, true_params)
    dy = np.sqrt((0.03 * true_y) ** 2 + 1e-4)
    np.random.seed(123)
    y_obs = true_y + np.random.normal(0, dy)

    init_params = {"radius": 58.0, "scale": 1.0, "background": 0.0005, "sld": 3.0, "sld_solvent": 1.0}
    fixed = ["scale", "background", "sld", "sld_solvent"]

    res = fit_model(
        data=(q, y_obs, dy),
        model_name="sphere",
        initial_params=init_params,
        param_bounds={"radius": (20.0, 100.0)},
        fixed_params=fixed,
        method="lm",
        steps=200,
    )

    assert res.success is True
    assert abs(res.fitted_params["radius"] - 60.0) < 1.0
    assert res.rchisq < 3.0
    assert "radius" in res.param_uncertainties

