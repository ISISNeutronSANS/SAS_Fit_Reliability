# SAS Fit-Reliability & Experiment Decision Support Workflow

A decision-support layer wrapping around SAS data analysis and simulation (including `Simulate_SANS`), built upon the standard `sasmodels`, `sasdata`, and `bumps` ecosystem.

---

## 1. Scientific Motivation

In Small-Angle Scattering (SAS) modeling, **"the fit is good"** and **"the quantity of interest is identifiable"** are fundamentally different claims:

1. **Local Uncertainty vs. Disconnected Solutions:** A low reduced chi-square ($\chi_r^2 \approx 1$) and small local standard errors ($\pm \sigma$) near the minimum do not rule out distant parameter values or alternative particle morphologies that produce indistinguishable scattering curves.
2. **Standardized Residual Randomness:** Even when $\chi^2$ is low, systematic residual patterns across $q$ indicate unmodeled physics or incorrect structural assumptions.
3. **Parameter Coupling:** Free parameters often trade off against one another (e.g. scale vs. contrast vs. volume fraction, or core radius vs. shell thickness), meaning individual physical parameters may be poorly constrained despite a visually convincing fit.
4. **Experiment Redesign:** When data cannot resolve a structural ambiguity, a candidate follow-up experiment (e.g. contrast variation, extended $q$-range, or reallocation of beam exposure) should be evaluated to determine whether it separates competing solutions above combined counting noise and systematic error.

This package provides automated checks for **fit adequacy**, **parameter identifiability**, and **structural ambiguity**, producing a standardized **"Reliability Card"** with an explicit experimental recommendation:
- **`GO -- CLAIM SUPPORTED`**
- **`CONDITIONAL -- LIMITED CLAIM`**
- **`NO-GO FOR INTENDED CLAIM`**
- **`REDESIGN EXPERIMENT`**

---

## 2. Workflow Overview

The package executes a structured 5-stage workflow:

```
+-----------------------------------------------------------------------------------+
| 1. Forward Model Validation                                                       |
|    - Verify model in sasmodels, ensure positive q-grid, check physical bounds     |
+-----------------------------------------+-----------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
| 2. Fit Primary Model & Residual Diagnostics (Bumps)                               |
|    - Optimize using Amoeba (Simplex) or LM (Levenberg-Marquardt)                  |
|    - Compute standardized residuals r(q) = (I_obs - I_fit) / sigma                |
|    - Wald-Wolfowitz runs test & Durbin-Watson for residual randomness             |
|    - Finite-difference Jacobian -> Covariance & Correlation matrices              |
+-----------------------------------------+-----------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
| 3. Q-Resolved Perturbation Sensitivity                                            |
|    - Evaluate Delta I(q) / sigma(q) under controlled shifts (e.g. +5% radius)     |
|    - Identify peak sensitive q-regions and classify identifiable parameters       |
+-----------------------------------------+-----------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
| 4. Structural Ambiguity & Resolution Assessment                                   |
|    - Multi-start fits: sample across parameter bounds to find alternative minima  |
|    - 1D Profile fits: fix target quantity across a grid and re-optimize           |
|    - Model comparison: compare plausible physical forms via AIC / BIC / runs test|
|    - Check if curve differences exceed measurement & systematic noise             |
+-----------------------------------------+-----------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
| 5. Explicit Go / No-Go Decision & Reliability Card                                |
|    - Synthesize diagnostics against project acceptance criteria                   |
|    - Export compact text Reliability Card + Matplotlib PNG figures                |
+-----------------------------------------------------------------------------------+
```

---

## 3. Installation & Environment

Activate the designated conda environment with `sasmodels`, `bumps`, and `sasdata`:

```bash
conda activate simulate_SANS
```

Set `PYTHONPATH` if running from source:
```powershell
# Windows PowerShell
$env:PYTHONPATH="."

# Linux / macOS Bash
export PYTHONPATH="."
```

Run test suite:
```bash
python -m pytest tests/ -v
```

---

## 4. Quick Start (CLI Runner)

The package provides a ready-to-use CLI workflow runner `run_reliability_workflow.py`.

### A. Run on existing SANS data (Sphere example)

```bash
python run_reliability_workflow.py \
    --data Simulate_SANS/simulated_nonmagnetic_sans.dat \
    --model sphere \
    --params '{"radius": 55.0, "scale": 1.0, "background": 0.0002, "sld": 3.0, "sld_solvent": 1.0}' \
    --bounds '{"radius": [20.0, 100.0]}' \
    --fixed "scale,background,sld,sld_solvent" \
    --target-quantities "radius" \
    --multistart 3 \
    --steps 100 \
    --output-dir demo_sphere_report
```

### B. Run on Cylinder data with multi-model comparison

```bash
python run_reliability_workflow.py \
    --data Simulate_SANS/cylinder_simulated.dat \
    --model cylinder \
    --params '{"radius": 38.0, "length": 210.0, "scale": 1.0, "background": 0.0003, "sld": 4.0, "sld_solvent": 1.0}' \
    --bounds '{"radius": [15.0, 80.0], "length": [100.0, 350.0]}' \
    --fixed "scale,background,sld,sld_solvent" \
    --target-quantities "radius,length" \
    --multistart 3 \
    --competing-models '[{"model_name": "cylinder", "initial_params": {"radius": 38.0, "length": 210.0, "scale": 1.0, "background": 0.0003, "sld": 4.0, "sld_solvent": 1.0}, "param_bounds": {"radius": [15.0, 80.0], "length": [100.0, 350.0]}, "fixed_params": ["scale", "background", "sld", "sld_solvent"]}, {"model_name": "sphere", "initial_params": {"radius": 60.0, "scale": 1.0, "background": 0.0003, "sld": 4.0, "sld_solvent": 1.0}, "fixed_params": ["scale", "background", "sld", "sld_solvent"]}]' \
    --output-dir demo_cylinder_report
```

### C. Run on Synthetic Simulation

If no `--data` argument is provided, the script automatically simulates realistic SANS data with counting statistics:

```bash
python run_reliability_workflow.py \
    --model sphere \
    --params '{"radius": 50.0, "scale": 1.0, "background": 0.0005, "sld": 3.0, "sld_solvent": 1.0}' \
    --bounds '{"radius": [20.0, 90.0]}' \
    --fixed "scale,background,sld,sld_solvent" \
    --target-quantities "radius" \
    --profile-param radius \
    --output-dir demo_synthetic_report
```

---

## 5. The Reliability Card

Every analysis outputs a compact ASCII Reliability Card (both to console and saved as `_card.txt`). An example output:

```text
================================================================================
                            SAS RELIABILITY CARD                                
================================================================================
RECOMMENDATION:  >>> GO -- CLAIM SUPPORTED <<<
--------------------------------------------------------------------------------
Model: sphere (Points: 160, DoF: 159)
Target Quantities: radius

1. FIT ADEQUACY & CONVERGENCE:
   - Optimizer: successful termination (Iterations: 22)
   - Reduced Chi2: 1.109 (Threshold: <= 2.50) -> PASS
   - Residual Mean: -0.0302, Std: 1.0526
   - Runs Test p-value: 0.8724 (Autocorrelation check) -> PASS
   - Durbin-Watson: 2.086 (~2.0 expected for white noise)

2. IDENTIFIABILITY & PARAMETER STATUS:
   - Identifiable Quantities: radius
   - Weakly Constrained:      None

3. AMBIGUITY & STABILITY:
   - Multi-start Stability: STABLE

5. RATIONALE & NEXT STEPS:
   Actionable Recommendations:
     [>] Primary model is validated, residuals are random and normal, and all target quantities are uniquely identified.
================================================================================
```

### Recommendation States

| Decision State | Meaning | Typical Cause | Next Steps |
|---|---|---|---|
| **`GO -- CLAIM SUPPORTED`** | Fit is adequate, residuals are random, target quantities are identifiable and stable. | $\chi_r^2 \le 2.5$, runs test $p \ge 0.01$, identifiable sensitivity $> 2\sigma$, multi-start solutions stable. | Proceed with scientific conclusions and publication. |
| **`CONDITIONAL -- LIMITED CLAIM`** | Overall fit is good, but some reported parameters are weakly constrained or coupled. | Low $\chi^2$, but target quantity sensitivity $< 1\sigma$ or parameter correlation $|r| > 0.95$. | Report identifiable parameters; clearly label coupled parameters as unidentifiable without additional constraints. |
| **`NO-GO FOR INTENDED CLAIM`** | Materially different solutions yield indistinguishable curves within uncertainty. | Multi-start fits find alternative models or parameters with $\Delta \chi^2 \le 4$, differing beyond project tolerance. | Do not claim unique structural morphology; consider contrast variation or broader $q$-range. |
| **`REDESIGN EXPERIMENT`** | Current data cannot distinguish alternatives, but a proposed measurement is predicted to separate them. | Candidate design separates competing predictions by $\ge 3\sigma$ above measurement noise and systematic error. | Proceed with proposed experiment configuration. |

---

## 6. Generated Visual Artifacts

The workflow exports the following publication-quality PNG figures (at 200 DPI):

1. **`*_fit_residuals.png`:**
   - Upper panel: Observed $I(q)$ data points with error bars overlaid with fitted model curve.
   - Lower panel: Standardized residuals $r(q) = (I_{\rm obs} - I_{\rm fit})/\sigma(q)$ across $\log(q)$, with reference lines at $\pm 2\sigma$ and $\pm 3\sigma$.
2. **`*_sensitivity.png`:**
   - Standardized perturbation curves $\Delta I(q)/\sigma(q)$ across $q$ for each free parameter. Shows which parts of the $q$ range constrain each parameter.
3. **`*_multistart.png`:**
   - Overlay of candidate solutions from multi-start optimization and pairwise discrepancy $\Delta I / \sigma$ across $q$.
4. **`*_redesign_resolution.png`:** (when evaluating candidate follow-up experiment)
   - Signal separation ratio $|I_A(q) - I_B(q)| / \sqrt{\sigma_{\rm meas}^2 + (\delta_{\rm sys} I)^2}$ demonstrating whether new measurements resolve the ambiguity above noise.

---

## 7. Python API Reference

You can also use `sas_reliability` as a library in Python scripts or Jupyter notebooks:

```python
import numpy as np
from sas_reliability import (
    load_sans_data,
    fit_model,
    analyze_q_sensitivity,
    run_multistart_fits,
    evaluate_decision,
    export_full_reliability_report,
)

# 1. Load data
data = load_sans_data("Simulate_SANS/simulated_nonmagnetic_sans.dat")

# 2. Fit primary model
fit_res = fit_model(
    data=data,
    model_name="sphere",
    initial_params={"radius": 55.0, "scale": 1.0, "background": 0.0002, "sld": 3.0, "sld_solvent": 1.0},
    param_bounds={"radius": (20.0, 100.0)},
    fixed_params=["scale", "background", "sld", "sld_solvent"],
    method="amoeba",
)

# 3. Q-resolved sensitivity
sens_report = analyze_q_sensitivity(
    model_name="sphere",
    q=fit_res.q,
    uncertainty=fit_res.di_obs,
    base_params=fit_res.fitted_params,
)

# 4. Multi-start ambiguity search
multistart_res = run_multistart_fits(
    data=data,
    model_name="sphere",
    base_params=fit_res.fitted_params,
    param_bounds={"radius": (20.0, 100.0)},
    fixed_params=["scale", "background", "sld", "sld_solvent"],
    n_starts=4,
)

# 5. Evaluate Go/No-Go Decision
decision = evaluate_decision(
    fit_result=fit_res,
    target_quantities=["radius"],
    sensitivity_report=sens_report,
    multistart_result=multistart_res,
)

# Print card
print(decision.reliability_card)

# Export all reports & PNG figures
export_full_reliability_report(decision, output_dir="my_report", prefix="sphere_analysis")
```

---

## 8. Directory Structure

```
C:\Simulate_SANS\
├── README_reliability.md          # Comprehensive workflow documentation
├── run_reliability_workflow.py    # CLI entry point
├── sas_reliability/               # Modular decision-support package
│   ├── __init__.py                # Package exports
│   ├── forward.py                 # Forward model evaluation and data loading
│   ├── fit.py                     # Bumps fitting, residuals, runs test, covariance
│   ├── sensitivity.py             # Q-resolved perturbation analysis
│   ├── ambiguity.py               # Multi-start, profile likelihood, model comparison, resolution
│   ├── decision.py                # Explicit Go/No-go logic and Reliability Card generator
│   └── report.py                  # Matplotlib plotting and report export
├── tests/                         # Pytest test suite (21 unit & integration tests)
│   ├── test_forward.py
│   ├── test_fit.py
│   ├── test_sensitivity.py
│   ├── test_ambiguity.py
│   ├── test_decision.py
│   └── test_integration.py
└── Simulate_SANS/                 # Existing simulation codebase (UNTOUCHED)
    ├── simulate_nonmagnetic_sans_sasview.py
    ├── optimize_sans_experiment_design.py
    └── ...
```

---

## 9. Verification & Testing

To run the complete test suite:

```powershell
$env:PYTHONPATH="."
conda run -n simulate_SANS python -m pytest tests/ -v
```

All 21 unit and end-to-end integration tests verify:
- Forward model evaluation and parameter bounds
- Bumps Amoeba (Simplex) and Levenberg-Marquardt (LM) fitting
- Standardized residuals, Wald-Wolfowitz runs test, and Durbin-Watson statistics
- Q-resolved perturbation curves and identifiability thresholding
- Multi-start optimization and parameter spread detection
- 1D profile likelihood scans and confidence intervals
- Multi-model physical comparison (AIC/BIC selection on sphere vs. cylinder data)
- Proposed experiment signal separation under systematic error
- Explicit Go, Conditional, No-Go, and Redesign decision branches
- Text Reliability Card and PNG plot generation
