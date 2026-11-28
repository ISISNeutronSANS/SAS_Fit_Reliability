"""SAS Fit-Reliability and Decision Support Package.

A decision-support layer around SANS simulations and data fitting.
Provides model validation, Bumps fitting integration, q-resolved sensitivity,
structural ambiguity testing (multi-start, profile likelihood, model comparison),
and explicit Go / Conditional / No-Go / Redesign recommendations with a compact
Reliability Card report.
"""

__version__ = "0.1.0"

from sas_reliability.forward import (
    ModelSpec,
    evaluate_forward,
    load_sans_data,
    validate_forward_model,
)
from sas_reliability.fit import (
    FitResult,
    calculate_residual_diagnostics,
    compute_parameter_covariance,
    fit_model,
)
from sas_reliability.sensitivity import (
    PerturbationSpec,
    SensitivityCurve,
    SensitivityReport,
    analyze_q_sensitivity,
)
from sas_reliability.ambiguity import (
    MultiStartResult,
    ProfileFitPoint,
    ProfileFitResult,
    ModelCandidateEvaluation,
    ModelComparisonReport,
    ResolutionAssessment,
    assess_experiment_resolution,
    compare_models,
    run_multistart_fits,
    run_profile_fit,
)
from sas_reliability.decision import (
    DecisionReport,
    DecisionState,
    EvaluationCriteria,
    evaluate_decision,
)
from sas_reliability.report import (
    export_full_reliability_report,
    plot_experiment_resolution,
    plot_fit_and_residuals,
    plot_multistart_solutions,
    plot_sensitivity_curves,
)

__all__ = [
    "ModelSpec",
    "evaluate_forward",
    "load_sans_data",
    "validate_forward_model",
    "FitResult",
    "calculate_residual_diagnostics",
    "compute_parameter_covariance",
    "fit_model",
    "PerturbationSpec",
    "SensitivityCurve",
    "SensitivityReport",
    "analyze_q_sensitivity",
    "MultiStartResult",
    "ProfileFitPoint",
    "ProfileFitResult",
    "ModelCandidateEvaluation",
    "ModelComparisonReport",
    "ResolutionAssessment",
    "assess_experiment_resolution",
    "compare_models",
    "run_multistart_fits",
    "run_profile_fit",
    "DecisionReport",
    "DecisionState",
    "EvaluationCriteria",
    "evaluate_decision",
    "export_full_reliability_report",
    "plot_fit_and_residuals",
    "plot_sensitivity_curves",
    "plot_multistart_solutions",
    "plot_experiment_resolution",
]
