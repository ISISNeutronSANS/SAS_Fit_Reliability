"""Unit tests for sas_reliability forward model handling."""

from __future__ import annotations

import numpy as np
import pytest
from sasdata.dataloader.data_info import Data1D

from sas_reliability.forward import (
    ModelSpec,
    evaluate_forward,
    load_sans_data,
    validate_forward_model,
)


def test_model_spec():
    spec = ModelSpec(
        model_name="sphere",
        params={"radius": 50.0, "scale": 1.0, "background": 0.001, "sld": 3.0, "sld_solvent": 1.0},
        fixed_params=["sld", "sld_solvent"],
        param_bounds={"radius": (10.0, 100.0)},
    )
    free = spec.get_free_param_names()
    assert "radius" in free
    assert "scale" in free
    assert "background" in free
    assert "sld" not in free
    assert "sld_solvent" not in free


def test_evaluate_forward():
    q = np.geomspace(0.01, 0.3, 25)
    params = {"radius": 50.0, "scale": 1.0, "background": 0.001, "sld": 3.0, "sld_solvent": 1.0}
    intensity = evaluate_forward("sphere", q, params)
    assert len(intensity) == len(q)
    assert np.all(intensity > 0)
    # Sphere intensity should decrease overall from low q to high q
    assert intensity[0] > intensity[-1]


def test_load_sans_data_tuple():
    q = np.geomspace(0.01, 0.3, 20)
    y = np.ones_like(q) * 5.0
    dy = np.ones_like(q) * 0.1
    data = load_sans_data((q, y, dy))
    assert isinstance(data, Data1D)
    assert len(data.x) == 20
    assert np.allclose(data.x, q)
    assert np.allclose(data.y, y)
    assert np.allclose(data.dy, dy)


def test_validate_forward_model():
    q = np.geomspace(0.01, 0.3, 20)
    params = {"radius": 50.0, "scale": 1.0, "background": 0.001, "sld": 3.0, "sld_solvent": 1.0}

    # Valid model
    val = validate_forward_model("sphere", q, params)
    assert val["is_valid"] is True
    assert len(val["issues"]) == 0
    assert val["min_intensity"] > 0

    # Invalid model name
    val_bad = validate_forward_model("non_existent_model_xyz", q, params)
    assert val_bad["is_valid"] is False
    assert len(val_bad["issues"]) > 0
