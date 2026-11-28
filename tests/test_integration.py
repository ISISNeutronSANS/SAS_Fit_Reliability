"""End-to-end integration tests using Simulate_SANS generated data files."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest

from sas_reliability.forward import load_sans_data, validate_forward_model
from sas_reliability.fit import fit_model
from sas_reliability.sensitivity import analyze_q_sensitivity
from sas_reliability.ambiguity import compare_models, run_multistart_fits
from sas_reliability.decision import DecisionState, evaluate_decision
from sas_reliability.report import export_full_reliability_report


SIM_DIR = Path("Simulate_SANS")


@pytest.mark.skipif(not (SIM_DIR / "simulated_nonmagnetic_sans.dat").is_file(), reason="simulated_nonmagnetic_sans.dat missing")
def test_e2e_sphere_data():
    data_file = SIM_DIR / "simulated_nonmagnetic_sans.dat"
    data = load_sans_data(data_file)
    assert len(data.x) == 160

    # Model initial guess
    init_params = {"radius": 55.0, "scale": 1.0, "background": 0.0002, "sld": 3.0, "sld_solvent": 1.0}
    val = validate_forward_model("sphere", data.x, init_params)
    assert val["is_valid"] is True

    # Fit primary model
    fit_res = fit_model(
        data=data,
        model_name="sphere",
        initial_params=init_params,
        param_bounds={"radius": (20.0, 100.0)},
        fixed_params=["scale", "background", "sld", "sld_solvent"],
        method="amoeba",
        steps=100,
    )
    assert fit_res.success is True
    assert abs(fit_res.fitted_params["radius"] - 60.0) < 1.0
    assert fit_res.rchisq < 1.5
    assert fit_res.runs_test_p > 0.05

    # Sensitivity
    sens_report = analyze_q_sensitivity(
        model_name="sphere",
        q=fit_res.q,
        uncertainty=fit_res.di_obs,
        base_params=fit_res.fitted_params,
        perturbations=["radius"],
    )
    assert "radius" in sens_report.identifiable_params

    # Multi-start
    multistart_res = run_multistart_fits(
        data=data,
        model_name="sphere",
        base_params=fit_res.fitted_params,
        param_bounds={"radius": (30.0, 90.0)},
        fixed_params=["scale", "background", "sld", "sld_solvent"],
        n_starts=3,
        steps=80,
    )
    assert multistart_res.is_structurally_ambiguous is False

    # Decision
    decision = evaluate_decision(
        fit_result=fit_res,
        target_quantities=["radius"],
        sensitivity_report=sens_report,
        multistart_result=multistart_res,
    )
    assert decision.state == DecisionState.GO
    assert "GO -- CLAIM SUPPORTED" in decision.reliability_card

    # Export report
    with tempfile.TemporaryDirectory() as tmp_dir:
        files = export_full_reliability_report(decision, tmp_dir, prefix="e2e_sphere")
        assert Path(files["card_txt"]).is_file()
        assert Path(files["fit_residuals_png"]).is_file()
        assert Path(files["sensitivity_png"]).is_file()


@pytest.mark.skipif(not (SIM_DIR / "cylinder_simulated.dat").is_file(), reason="cylinder_simulated.dat missing")
def test_e2e_cylinder_data_and_model_comparison():
    data_file = SIM_DIR / "cylinder_simulated.dat"
    data = load_sans_data(data_file)
    assert len(data.x) > 50

    # Fit cylinder model
    init_params = {"radius": 38.0, "length": 210.0, "scale": 1.0, "background": 0.0003, "sld": 4.0, "sld_solvent": 1.0}
    fit_res = fit_model(
        data=data,
        model_name="cylinder",
        initial_params=init_params,
        param_bounds={"radius": (15.0, 80.0), "length": (100.0, 350.0)},
        fixed_params=["scale", "background", "sld", "sld_solvent"],
        method="amoeba",
        steps=150,
    )
    assert fit_res.success is True
    assert abs(fit_res.fitted_params["radius"] - 40.0) < 3.0
    assert abs(fit_res.fitted_params["length"] - 220.0) < 15.0

    # Model comparison between cylinder and sphere on cylinder data
    specs = [
        {
            "model_name": "cylinder",
            "initial_params": init_params,
            "param_bounds": {"radius": (15.0, 80.0), "length": (100.0, 350.0)},
            "fixed_params": ["scale", "background", "sld", "sld_solvent"],
        },
        {
            "model_name": "sphere",
            "initial_params": {"radius": 60.0, "scale": 1.0, "background": 0.0003, "sld": 4.0, "sld_solvent": 1.0},
            "fixed_params": ["scale", "background", "sld", "sld_solvent"],
        },
    ]
    comp = compare_models(data=data, candidate_specs=specs, steps=100)
    # The cylinder model should decisively outperform sphere (AIC much lower)
    assert comp.best_model_name == "cylinder"
    assert comp.candidates[1].delta_aic > 10.0  # Decisive rejection of sphere
    assert comp.is_ambiguous is False
