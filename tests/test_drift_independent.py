"""Synthetic checks for the BSD-free SEM placement and nested LOQO-CV drift gate."""

from __future__ import annotations

import json

import numpy as np
import pytest
from scipy import ndimage as nd

from correlatesafe.drift import (
    CANDIDATE_MODELS,
    _se_only_placement,
    fit_and_validate_drift_from_arrays,
)

NON_RIGID = [m for m in CANDIDATE_MODELS if m != "rigid"]


def _texture(shape, seed):
    rng = np.random.default_rng(seed)
    img = nd.gaussian_filter(rng.standard_normal(shape), 1.5)
    img = (img - img.mean()) / (img.std() + 1e-9)
    return img.astype(np.float32)


def _grad(img):
    return np.hypot(*np.gradient(nd.gaussian_filter(img.astype(np.float32), 2.5))).astype(np.float32)


def test_se_only_placement_recovers_injected_rigid_shift_within_1px():
    ref = _texture((320, 320), seed=7)
    nom_y, nom_x = 90, 90
    true_dy, true_dx = 7, -5  # injected rigid offset relative to the nominal placement
    h, w = 150, 150
    tpl = ref[nom_y + true_dy : nom_y + true_dy + h, nom_x + true_dx : nom_x + true_dx + w].copy()

    pl = _se_only_placement(_grad(ref), _grad(tpl))
    assert abs(pl["y0"] - (nom_y + true_dy)) <= 1
    assert abs(pl["x0"] - (nom_x + true_dx)) <= 1
    assert pl["zncc"] is not None and pl["zncc"] > 0.9


def test_nested_cv_selects_non_rigid_model_on_slow_scan_y_drift_and_is_not_above_optimistic():
    ref = _texture((600, 600), seed=31)
    y0, x0, nh, nw = 100, 100, 360, 360
    yy, xx = np.mgrid[0:nh, 0:nw].astype(np.float64)
    yn = yy / nh * 2.0 - 1.0
    xn = xx / nw * 2.0 - 1.0
    # Known slow-scan y-drift (piezo creep along the slow-scan axis), no fast-scan shift
    true_dy = 1.0 + 6.0 * yn + 2.0 * yn ** 2
    true_dx = 0.0 * xn
    tpl = nd.map_coordinates(ref, [y0 + yy + true_dy, x0 + xx + true_dx], order=1, mode="nearest").astype(np.float32)

    res = fit_and_validate_drift_from_arrays(
        ref=ref, tpl=tpl, y0=y0, x0=x0, pixel_size_um=0.04,
        sample_id="synth_drift", channel_used="synth", scan_duration_min=33.3,
    )
    assert res.non_rigid_accepted is True
    assert res.selected_model in NON_RIGID
    assert res.nested_cv["accepted"] is True
    folds = res.nested_cv["folds"]
    assert len(folds) == 4
    assert all(f["selected_model"] in NON_RIGID for f in folds)
    assert sum(res.nested_cv["selection_counts"].values()) == 4
    assert res.nested_cv["quadrants_improved"] >= 3
    # Nested (out-of-fold selection) score must not exceed the optimistic (same-fold selection) score
    assert res.nested_cv["selected_zncc"] <= res.optimistic["selected_loqo_zncc"] + 1e-3
    # Report must be strict JSON (no NaN)
    json.dumps(res.to_dict(), allow_nan=False)


def test_zero_drift_synthetic_is_not_accepted_by_nested_gate():
    ref = _texture((520, 520), seed=41)
    y0, x0, nh, nw = 90, 90, 320, 320
    tpl = ref[y0 : y0 + nh, x0 : x0 + nw].copy()
    res = fit_and_validate_drift_from_arrays(
        ref=ref, tpl=tpl, y0=y0, x0=x0, pixel_size_um=0.03,
        sample_id="synth_stiff", channel_used="synth",
    )
    assert res.non_rigid_accepted is False
    assert res.selected_model == "rigid"
    assert res.nested_cv["accepted"] is False
    assert len(res.failing_folds) >= 1
