"""Reporting and visualization for SAS Fit-Reliability and Decision Support.

Generates the compact text Reliability Card and creates clear publication-quality
Matplotlib PNG figures for fit residuals, q-resolved sensitivity perturbations,
structural ambiguity comparisons, and experiment redesign resolution.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import numpy as np

from sas_reliability.fit import FitResult
from sas_reliability.sensitivity import SensitivityReport
from sas_reliability.ambiguity import MultiStartResult, ResolutionAssessment
from sas_reliability.decision import DecisionReport


def plot_fit_and_residuals(fit_res: FitResult, output_path: str | Path) -> None:
    """Plot observed intensity with model fit and standardized residuals vs q."""
    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(8, 7), sharex=True, gridspec_kw={"height_ratios": [2.5, 1]}
    )

    # Top panel: Data and Model
    ax_top.errorbar(
        fit_res.q,
        fit_res.i_obs,
        yerr=fit_res.di_obs,
        fmt="o",
        color="black",
        markersize=3,
        alpha=0.6,
        label=f"Observed Data ({fit_res.n_points} pts)",
    )
    ax_top.plot(
        fit_res.q,
        fit_res.i_fit,
        color="#1f77b4",
        linewidth=2,
        label=f"Fit: {fit_res.model_name} (red $\\chi^2={fit_res.rchisq:.2f}$)",
    )

    ax_top.set_xscale("log")
    ax_top.set_yscale("log")
    ax_top.set_ylabel(r"Intensity $I(q)$ [cm$^{-1}$]")
    ax_top.set_title(f"SAS Model Fit: {fit_res.model_name}", fontsize=12, fontweight="bold")
    ax_top.legend(loc="best")
    ax_top.grid(True, which="both", linestyle="--", alpha=0.5)

    # Bottom panel: Standardized Residuals
    ax_bot.scatter(fit_res.q, fit_res.residuals, color="#d62728", s=15, alpha=0.8)
    ax_bot.axhline(0, color="gray", linestyle="-", linewidth=1)
    ax_bot.axhline(2, color="orange", linestyle="--", linewidth=1, label=r"$\pm 2\sigma$")
    ax_bot.axhline(-2, color="orange", linestyle="--", linewidth=1)
    ax_bot.axhline(3, color="red", linestyle=":", linewidth=1, label=r"$\pm 3\sigma$")
    ax_bot.axhline(-3, color="red", linestyle=":", linewidth=1)

    ax_bot.set_xscale("log")
    ax_bot.set_xlabel(r"Momentum transfer $q$ [$\AA^{-1}$]")
    ax_bot.set_ylabel(r"Std Residual $(I - I_{\rm fit})/\sigma$")
    ax_bot.grid(True, which="both", linestyle="--", alpha=0.5)
    ax_bot.legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_sensitivity_curves(sens_report: SensitivityReport, output_path: str | Path) -> None:
    """Plot standardized parameter sensitivity Delta I(q) / sigma(q) vs q."""
    fig, ax = plt.subplots(figsize=(8, 5))

    for name, curve in sens_report.curves.items():
        ax.plot(
            curve.q,
            curve.standardized_change,
            linewidth=1.8,
            label=f"{curve.label} (peak: {curve.max_standardized_change:.1f}$\\sigma$)",
        )

    ax.axhline(0, color="gray", linestyle="-", linewidth=0.8)
    ax.axhline(
        sens_report.sensitivity_threshold,
        color="red",
        linestyle="--",
        linewidth=1,
        label=f"Identifiability threshold ({sens_report.sensitivity_threshold:.1f}$\\sigma$)",
    )
    ax.axhline(-sens_report.sensitivity_threshold, color="red", linestyle="--", linewidth=1)

    ax.set_xscale("log")
    ax.set_xlabel(r"Momentum transfer $q$ [$\AA^{-1}$]")
    ax.set_ylabel(r"Standardized Perturbation $\Delta I(q) / \sigma(q)$")
    ax.set_title(f"Q-Resolved Parameter Sensitivity: {sens_report.model_name}", fontsize=12, fontweight="bold")
    ax.grid(True, which="both", linestyle="--", alpha=0.5)
    ax.legend(loc="best", fontsize=9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_multistart_solutions(multistart_res: MultiStartResult, output_path: str | Path) -> None:
    """Plot acceptable solutions from multi-start fitting."""
    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(8, 7), sharex=True, gridspec_kw={"height_ratios": [2.5, 1]}
    )

    best = multistart_res.best_solution
    ax_top.errorbar(
        best.q,
        best.i_obs,
        yerr=best.di_obs,
        fmt="o",
        color="lightgray",
        markersize=3,
        label="Observed Data",
    )

    safe_dy = np.where(best.di_obs > 0, best.di_obs, 1.0)
    for idx, sol in enumerate(multistart_res.acceptable_solutions):
        lbl = f"Solution {idx + 1} ($\\chi^2={sol.chisq:.1f}$)"
        ax_top.plot(sol.q, sol.i_fit, linewidth=1.5, alpha=0.8, label=lbl)

        # Plot discrepancy relative to best fit
        if sol is not best:
            discrepancy = (sol.i_fit - best.i_fit) / safe_dy
            ax_bot.plot(sol.q, discrepancy, linewidth=1.2, label=f"Sol {idx + 1} - Best")

    ax_top.set_xscale("log")
    ax_top.set_yscale("log")
    ax_top.set_ylabel(r"Intensity $I(q)$ [cm$^{-1}$]")
    title_extra = " (AMBIGUITY DETECTED)" if multistart_res.is_structurally_ambiguous else " (STABLE)"
    ax_top.set_title(f"Multi-Start Solutions: {multistart_res.model_name}{title_extra}", fontsize=12, fontweight="bold")
    ax_top.legend(loc="best", fontsize=8)
    ax_top.grid(True, which="both", linestyle="--", alpha=0.5)

    ax_bot.axhline(0, color="black", linestyle="-", linewidth=0.8)
    ax_bot.axhline(2, color="orange", linestyle="--", linewidth=1, label=r"$\pm 2\sigma$")
    ax_bot.axhline(-2, color="orange", linestyle="--", linewidth=1)
    ax_bot.set_xscale("log")
    ax_bot.set_xlabel(r"Momentum transfer $q$ [$\AA^{-1}$]")
    ax_bot.set_ylabel(r"Discrepancy $\Delta I / \sigma$")
    ax_bot.grid(True, which="both", linestyle="--", alpha=0.5)
    ax_bot.legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_experiment_resolution(res_assess: ResolutionAssessment, output_path: str | Path) -> None:
    """Plot candidate solution separation vs q against projected measurement and systematic error."""
    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(8, 7), sharex=True, gridspec_kw={"height_ratios": [2.5, 1]}
    )

    # Top panel: candidate predicted intensities
    ax_top.plot(
        res_assess.q,
        res_assess.intensity_a,
        label=res_assess.candidate_labels[0],
        linewidth=2,
        color="#1f77b4",
    )
    ax_top.plot(
        res_assess.q,
        res_assess.intensity_b,
        label=res_assess.candidate_labels[1],
        linewidth=2,
        color="#ff7f0e",
        linestyle="--",
    )
    ax_top.set_xscale("log")
    ax_top.set_yscale("log")
    ax_top.set_ylabel(r"Intensity $I(q)$ [cm$^{-1}$]")
    ax_top.set_title("Experiment Redesign: Candidate Predictions & Resolution", fontsize=12, fontweight="bold")
    ax_top.legend(loc="best")
    ax_top.grid(True, which="both", linestyle="--", alpha=0.5)

    # Bottom panel: Signal separation in sigma units
    ax_bot.plot(
        res_assess.q,
        res_assess.separation_ratio,
        color="#2ca02c",
        linewidth=2,
        label=r"Separation $|I_A - I_B| / \sigma_{\rm total}$",
    )
    ax_bot.axhline(
        res_assess.threshold_sigma,
        color="red",
        linestyle="--",
        linewidth=1.2,
        label=f"Decision threshold ({res_assess.threshold_sigma:.1f}$\\sigma$)",
    )
    ax_bot.set_xscale("log")
    ax_bot.set_xlabel(r"Momentum transfer $q$ [$\AA^{-1}$]")
    ax_bot.set_ylabel(r"Separation [$\sigma$]")
    ax_bot.grid(True, which="both", linestyle="--", alpha=0.5)
    ax_bot.legend(loc="upper left")

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close(fig)


def export_full_reliability_report(
    decision_report: DecisionReport,
    output_dir: str | Path,
    prefix: str = "sas_reliability",
) -> Dict[str, str]:
    """Export complete text reports and Matplotlib figures to output_dir."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    generated_files: Dict[str, str] = {}

    # 1. Text Reliability Card
    card_file = out_path / f"{prefix}_card.txt"
    with open(card_file, "w", encoding="utf-8") as f:
        f.write(decision_report.reliability_card)
    generated_files["card_txt"] = str(card_file)

    # 2. Detailed Fit & Diagnostics Text
    fit_detail_file = out_path / f"{prefix}_fit_details.txt"
    with open(fit_detail_file, "w", encoding="utf-8") as f:
        f.write(decision_report.fit_result.summary())
        f.write("\n\n")
        if decision_report.sensitivity_report:
            f.write(decision_report.sensitivity_report.summary())
            f.write("\n\n")
        if decision_report.multistart_result:
            f.write(decision_report.multistart_result.summary())
            f.write("\n\n")
        if decision_report.model_comparison:
            f.write(decision_report.model_comparison.summary())
            f.write("\n\n")
        if decision_report.redesign_assessment:
            f.write(decision_report.redesign_assessment.summary())
            f.write("\n")
    generated_files["details_txt"] = str(fit_detail_file)

    # 3. Fit and Residuals PNG
    fit_png = out_path / f"{prefix}_fit_residuals.png"
    plot_fit_and_residuals(decision_report.fit_result, fit_png)
    generated_files["fit_residuals_png"] = str(fit_png)

    # 4. Sensitivity PNG
    if decision_report.sensitivity_report:
        sens_png = out_path / f"{prefix}_sensitivity.png"
        plot_sensitivity_curves(decision_report.sensitivity_report, sens_png)
        generated_files["sensitivity_png"] = str(sens_png)

    # 5. Multi-start PNG
    if decision_report.multistart_result:
        multi_png = out_path / f"{prefix}_multistart.png"
        plot_multistart_solutions(decision_report.multistart_result, multi_png)
        generated_files["multistart_png"] = str(multi_png)

    # 6. Redesign Resolution PNG
    if decision_report.redesign_assessment:
        redesign_png = out_path / f"{prefix}_redesign_resolution.png"
        plot_experiment_resolution(decision_report.redesign_assessment, redesign_png)
        generated_files["redesign_png"] = str(redesign_png)

    return generated_files
