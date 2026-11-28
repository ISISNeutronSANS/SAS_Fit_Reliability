"""Forward model management and validation for SAS data.

Wraps sasmodels evaluation and sasdata Data1D structures, providing validation
checks for physical feasibility, parameter consistency, and q-grid applicability.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from sasdata.dataloader.data_info import Data1D
from sasmodels.core import load_model
from sasmodels.data import empty_data1D
from sasmodels.direct_model import DirectModel


@dataclass
class ModelSpec:
    """Specification of a SAS forward model and its parameter assumptions."""

    model_name: str
    params: Dict[str, float]
    param_bounds: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    fixed_params: List[str] = field(default_factory=list)
    description: str = ""

    def get_free_param_names(self) -> List[str]:
        """Return names of parameters marked as free for fitting."""
        return [p for p in self.params if p not in self.fixed_params]


def evaluate_forward(
    model_name: str,
    q: np.ndarray,
    params: Dict[str, float],
    dq: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Evaluate a sasmodels model on a 1D q grid.

    Parameters
    ----------
    model_name : str
        Name of the sasmodels model (e.g. 'sphere', 'cylinder').
    q : np.ndarray
        Array of momentum transfer values [1/A].
    params : Dict[str, float]
        Dictionary of model parameter values.
    dq : Optional[np.ndarray]
        Optional instrument q-resolution array.

    Returns
    -------
    np.ndarray
        Calculated scattering intensity I(q) [1/cm].
    """
    model = load_model(model_name)
    data = empty_data1D(q)
    if dq is not None:
        data.dx = dq
    calculator = DirectModel(data, model)
    intensity = calculator(**params)
    return np.asarray(intensity, dtype=float)


def load_sans_data(
    source: Union[str, Path, Data1D, Tuple[np.ndarray, np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
) -> Data1D:
    """Load and standardize 1D SAS data into a sasdata Data1D object.

    Supports file paths (.dat, .txt, .csv), tuples of arrays (q, I, dI [, dq]),
    or existing sasdata Data1D instances.
    """
    if isinstance(source, Data1D):
        if not hasattr(source, "qmin") or source.qmin is None:
            source.qmin = float(np.min(source.x))
        if not hasattr(source, "qmax") or source.qmax is None:
            source.qmax = float(np.max(source.x))
        return source

    if isinstance(source, (tuple, list)):
        if len(source) == 3:
            q, y, dy = source
            dx = None
        elif len(source) == 4:
            q, y, dy, dx = source
        else:
            raise ValueError("Array tuple must be (q, y, dy) or (q, y, dy, dx)")
        data = Data1D(x=np.asarray(q, dtype=float), y=np.asarray(y, dtype=float), dy=np.asarray(dy, dtype=float))
        if dx is not None:
            data.dx = np.asarray(dx, dtype=float)
        data.qmin = float(np.min(data.x))
        data.qmax = float(np.max(data.x))
        return data

    file_path = Path(source)
    if not file_path.is_file():
        raise FileNotFoundError(f"Data file not found: {file_path}")

    # First attempt reading standard ASCII table with numpy
    try:
        raw = np.loadtxt(file_path, comments="#")
        if raw.ndim == 2 and raw.shape[1] >= 3:
            q = raw[:, 0]
            y = raw[:, 1]
            dy = raw[:, 2]
            data = Data1D(x=q, y=y, dy=dy)
            data.filename = file_path.name
            data.qmin = float(np.min(q))
            data.qmax = float(np.max(q))
            return data
    except Exception:
        pass

    # Fallback to sasdata DataLoader
    from sasdata.dataloader.loader import Loader

    loader = Loader()
    loaded = loader.load(str(file_path))
    data_obj = None
    if isinstance(loaded, list) and len(loaded) > 0 and isinstance(loaded[0], Data1D):
        data_obj = loaded[0]
    elif isinstance(loaded, Data1D):
        data_obj = loaded

    if data_obj is not None:
        if not hasattr(data_obj, "qmin") or data_obj.qmin is None:
            data_obj.qmin = float(np.min(data_obj.x))
        if not hasattr(data_obj, "qmax") or data_obj.qmax is None:
            data_obj.qmax = float(np.max(data_obj.x))
        return data_obj

    raise ValueError(f"Could not parse valid 1D SANS data from: {file_path}")


def validate_forward_model(
    model_name: str,
    q_grid: np.ndarray,
    params: Dict[str, float],
) -> Dict[str, Any]:
    """Validate that the forward model evaluates cleanly without anomalies.

    Performs physical checks:
    - Verifies model loads successfully in sasmodels
    - Verifies q grid is positive and sorted
    - Verifies calculated I(q) is finite, real, and non-negative
    - Warns about non-positive or flat intensity profiles
    """
    issues: List[str] = []

    if q_grid is None or len(q_grid) < 2:
        issues.append("q_grid must have at least 2 points.")
    elif np.any(q_grid <= 0):
        issues.append("q_grid contains non-positive values.")
    elif not np.all(np.diff(q_grid) > 0):
        issues.append("q_grid must be strictly monotonically increasing.")

    try:
        model = load_model(model_name)
    except Exception as exc:
        issues.append(f"Failed to load sasmodel '{model_name}': {exc}")
        return {"is_valid": False, "issues": issues}

    # Verify model evaluation
    intensity = None
    try:
        intensity = evaluate_forward(model_name, q_grid, params)
    except Exception as exc:
        issues.append(f"Model evaluation failed with parameters {params}: {exc}")
        return {"is_valid": False, "issues": issues}

    if not np.all(np.isfinite(intensity)):
        issues.append("Evaluated intensity contains NaN or Inf values.")
    elif np.any(intensity < 0):
        issues.append("Evaluated intensity contains negative values.")
    elif np.all(intensity == 0):
        issues.append("Evaluated intensity is identically zero.")

    is_valid = len(issues) == 0
    min_i = float(np.min(intensity)) if intensity is not None else 0.0
    max_i = float(np.max(intensity)) if intensity is not None else 0.0
    dynamic_range = max_i / max(min_i, 1e-30)

    return {
        "is_valid": is_valid,
        "issues": issues,
        "model_name": model_name,
        "n_points": len(q_grid),
        "q_min": float(q_grid[0]),
        "q_max": float(q_grid[-1]),
        "min_intensity": min_i,
        "max_intensity": max_i,
        "dynamic_range": dynamic_range,
    }
