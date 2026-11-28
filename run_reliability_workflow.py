#!/usr/bin/env python3
"""CLI runner for the SAS Fit-Reliability and Decision Support Workflow.

Executes the end-to-end reliability workflow:
1. Validates forward model and loads data (or generates realistic simulated data).
2. Fits the primary model using Bumps (Amoeba or LM) and extracts standardized residuals.
3. Performs q-resolved perturbation sensitivity analysis (Delta I(q) / sigma(q)).
4. Runs multi-start fits to detect structural ambiguity and profile scans.
5. Optionally compares against alternative physical models.
6. Evaluates explicit Go / Conditional / No-Go / Redesign decision.
7. Generates compact text Reliability Card and Matplotlib PNG figures.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

# Ensure local package is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sas_reliability.forward import (
    ModelSpec,
    evaluate_forward,
    load_sans_data,
    validate_forward_model,
)
from sas_reliability.fit import fit_model
from sas_reliability.sensitivity import analyze_q_sensitivity
from sas_reliability.ambiguity import (
    assess_experiment_resolution,
    compare_models,
    run_multistart_fits,
    run_profile_fit,
)
from sas_reliability.decision import EvaluationCriteria, evaluate_decision
from sas_reliability.report import export_full_reliability_report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="SAS Fit-Reliability and Experiment Go/No-Go Decision Workflow."
    )
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Path to SANS data file (ASCII: q, I, dI). If omitted, a realistic dataset is simulated.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="sphere",
        help="Primary sasmodels model name (default: sphere).",
    )
    parser.add_argument(
        "--params",
        type=str,
        default='{"radius": 60.0, "scale": 1.0, "background": 0.0005, "sld": 3.0, "sld_solvent": 1.0}',
        help="Initial model parameters as JSON dictionary.",
    )
    parser.add_argument(
        "--bounds",
        type=str,
        default='{"radius": [20.0, 120.0], "scale": [0.1, 5.0]}',
        help="Parameter bounds as JSON dictionary (param: [min, max]).",
    )
    parser.add_argument(
        "--fixed",
        type=str,
        default="background,sld,sld_solvent",
        help="Comma-separated parameter names to hold fixed during fitting.",
    )
    parser.add_argument(
        "--target-quantities",
        type=str,
        default="radius",
        help="Comma-separated quantities of primary scientific interest to report.",
    )
    parser.add_argument(
        "--method",
        choices=["amoeba", "lm"],
        default="amoeba",
        help="Bumps optimization algorithm (default: amoeba).",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=200,
        help="Maximum optimization iterations (default: 200).",
    )
    parser.add_argument(
        "--multistart",
        type=int,
        default=5,
        help="Number of multi-start fits to test for structural ambiguity (default: 5).",
    )
    parser.add_argument(
        "--profile-param",
        type=str,
        default=None,
        help="Optional parameter name to perform 1D profile likelihood grid scan.",
    )
    parser.add_argument(
        "--competing-models",
        type=str,
        default=None,
        help="Optional JSON list of competing model specifications for model comparison.",
    )
    parser.add_argument(
        "--simulate-redesign",
        action="store_true",
        help="Simulate a follow-up experiment design (e.g. extended q or higher counts) to assess ambiguity resolution.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="reliability_report",
        help="Directory to save report text and PNG figures (default: reliability_report).",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default="sas_eval",
        help="Filename prefix for generated artifacts.",
    )
    return parser


def simulate_synthetic_data(
    model_name: str,
    params: Dict[str, float],
    q_min: float = 0.005,
    q_max: float = 0.35,
    n_points: int = 120,
    noise_frac: float = 0.03,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate realistic synthetic SANS data with counting noise floor."""
    rng = np.random.default_rng(seed)
    q = np.geomspace(q_min, q_max, n_points)
    i_true = evaluate_forward(model_name, q, params)
    # Realistic uncertainty: Poisson-like proportional noise plus background noise floor
    bkg_floor = max(params.get("background", 0.001) * 0.1, 1e-5)
    dy = np.sqrt((noise_frac * i_true) ** 2 + bkg_floor**2)
    y_obs = i_true + rng.normal(0, dy)
    # Ensure strictly positive observations
    y_obs = np.maximum(y_obs, bkg_floor)
    return q, y_obs, dy


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    # 1. Parse configuration
    init_params = json.loads(args.params)
    param_bounds = {}
    if args.bounds:
        raw_bounds = json.loads(args.bounds)
        param_bounds = {k: (float(v[0]), float(v[1])) for k, v in raw_bounds.items()}

    fixed_params = [p.strip() for p in args.fixed.split(",") if p.strip()]
    target_quantities = [p.strip() for p in args.target_quantities.split(",") if p.strip()]

    print("\n" + "=" * 70)
    print("      SAS FIT-RELIABILITY & EXPERIMENT DECISION WORKFLOW")
    print("=" * 70)
    print(f"Model: {args.model}")
    print(f"Target Quantities: {target_quantities}")
    print(f"Optimizer: Bumps ({args.method})")

    # 2. Prepare or simulate data
    if args.data:
        data_path = Path(args.data)
        if not data_path.is_file():
            print(f"[!] Error: Provided data file not found: {data_path}", file=sys.stderr)
            sys.exit(1)
        print(f"Loading data from: {data_path}")
        data_1d = load_sans_data(data_path)
    else:
        print("No input data file specified; generating synthetic dataset...")
        q_sim, y_sim, dy_sim = simulate_synthetic_data(args.model, init_params)
        data_1d = load_sans_data((q_sim, y_sim, dy_sim))

    print(f"Data points: {len(data_1d.x)}, Q range: [{data_1d.x[0]:.4f}, {data_1d.x[-1]:.4f}] A^-1")

    # 3. Validate forward model
    val = validate_forward_model(args.model, np.asarray(data_1d.x, dtype=float), init_params)
    if not val["is_valid"]:
        print(f"[!] Forward model validation failed: {val['issues']}", file=sys.stderr)
        sys.exit(1)
    print("[+] Forward model validated successfully.")

    # 4. Fit primary model
    print("\nFitting primary model...")
    fit_res = fit_model(
        data=data_1d,
        model_name=args.model,
        initial_params=init_params,
        param_bounds=param_bounds,
        fixed_params=fixed_params,
        method=args.method,
        steps=args.steps,
    )
    print(f"[+] Fit completed: status={fit_res.optimizer_message}, reduced Chi2={fit_res.rchisq:.3f}")
    for p in fit_res.free_params:
        val = fit_res.fitted_params[p]
        unc = fit_res.param_uncertainties.get(p, float("nan"))
        print(f"    * {p}: {val:.4g} +/- {unc:.4g}")

    # 5. Q-Resolved Perturbation Sensitivity
    print("\nComputing Q-resolved perturbation sensitivity...")
    sens_report = analyze_q_sensitivity(
        model_name=args.model,
        q=fit_res.q,
        uncertainty=fit_res.di_obs,
        base_params=fit_res.fitted_params,
        perturbations=fit_res.free_params,
        default_relative_step=0.05,
    )
    print(f"[+] Identifiable parameters: {sens_report.identifiable_params}")
    if sens_report.weakly_constrained_params:
        print(f"[!] Weakly constrained parameters: {sens_report.weakly_constrained_params}")

    # 6. Multi-Start Ambiguity Testing
    multistart_res = None
    if args.multistart > 1:
        print(f"\nRunning {args.multistart} multi-start fits to detect structural ambiguity...")
        multistart_res = run_multistart_fits(
            data=data_1d,
            model_name=args.model,
            base_params=fit_res.fitted_params,
            param_bounds=param_bounds,
            fixed_params=fixed_params,
            n_starts=args.multistart,
            method=args.method,
            steps=args.steps,
        )
        if multistart_res.is_structurally_ambiguous:
            print("[!] WARNING: Structural ambiguity detected! Different parameter combinations yield comparable fits.")
        else:
            print("[+] Multi-start solutions converged stably to consistent parameter values.")

    # 7. Optional Profile Fit
    profile_res = None
    profile_param = args.profile_param
    if profile_param and profile_param in fit_res.fitted_params:
        print(f"\nRunning 1D profile scan for parameter: {profile_param}...")
        best_p_val = fit_res.fitted_params[profile_param]
        grid = np.linspace(best_p_val * 0.7, best_p_val * 1.3, 11)
        profile_res = run_profile_fit(
            data=data_1d,
            model_name=args.model,
            base_params=fit_res.fitted_params,
            target_param=profile_param,
            grid_values=grid,
            param_bounds=param_bounds,
            fixed_params=fixed_params,
            method=args.method,
            steps=args.steps // 2,
        )
        print(f"[+] Profile scan complete: 68% CI = [{profile_res.ci_lower_68}, {profile_res.ci_upper_68}]")

    # 8. Optional Model Comparison
    model_comp_report = None
    if args.competing_models:
        print("\nEvaluating competing physical models...")
        candidate_specs = json.loads(args.competing_models)
        model_comp_report = compare_models(
            data=data_1d,
            candidate_specs=candidate_specs,
            method=args.method,
            steps=args.steps,
        )
        print(f"[+] Model comparison complete: Best model is '{model_comp_report.best_model_name}'")

    # 9. Optional Redesign Resolution Assessment
    redesign_assess = None
    if args.simulate_redesign and multistart_res and len(multistart_res.acceptable_solutions) > 1:
        print("\nAssessing proposed experiment redesign resolution...")
        sol_a = multistart_res.acceptable_solutions[0]
        sol_b = multistart_res.acceptable_solutions[1]
        # Simulate higher count time or extended q for redesign
        q_ext = np.geomspace(min(fit_res.q) * 0.5, max(fit_res.q) * 1.5, len(fit_res.q))
        ia = evaluate_forward(args.model, q_ext, sol_a.fitted_params)
        ib = evaluate_forward(args.model, q_ext, sol_b.fitted_params)
        # Reduced measurement uncertainty due to longer exposure
        sig_redesign = 0.015 * ia
        redesign_assess = assess_experiment_resolution(
            q=q_ext,
            intensity_a=ia,
            intensity_b=ib,
            measurement_sigma=sig_redesign,
            candidate_labels=("Solution 1", "Solution 2"),
            systematic_fraction=0.02,
        )
        print(f"[+] Redesign resolution: {redesign_assess.resolves_ambiguity} (Max separation: {redesign_assess.max_separation:.2f} sigma)")

    # 10. Explicit Go/No-Go Decision Evaluation
    decision = evaluate_decision(
        fit_result=fit_res,
        target_quantities=target_quantities,
        sensitivity_report=sens_report,
        multistart_result=multistart_res,
        model_comparison=model_comp_report,
        redesign_assessment=redesign_assess,
    )

    # 11. Print Reliability Card to terminal
    print("\n" + decision.reliability_card + "\n")

    # 12. Export Artifacts (Text + PNGs)
    out_dir = Path(args.output_dir)
    print(f"Exporting full report and PNG figures to: {out_dir.resolve()} ...")
    generated = export_full_reliability_report(decision, out_dir, prefix=args.prefix)
    for key, path in generated.items():
        print(f"  * {key}: {path}")

    print("\nWorkflow complete.")


if __name__ == "__main__":
    main()
