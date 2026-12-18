"""Tests for fully cross-fitted 4Q-BSD height / slope evaluation (bsd_audit.py).

Synthetic surface + synthetic 4-quadrant BSD signals generated from known slopes with noise.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as nd

from correlatesafe.attribution import AlignedStack, _highpass_nan
from correlatesafe.bsd_audit import (
    _CROSSFIT_MIN_N,
    _crossfit_one_split,
    _fit_and_eval_slopes,
    _half_splits,
    audit_bsd_to_afm,
    frankot_chellappa,
)

N = 160
PX_UM = 0.1
HP_SIGMA = 30.0  # non-brass sample_id uses 30 px


def _synthetic_stack(seed: int, noise: float = 0.03) -> AlignedStack:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float64)
    z = np.zeros((N, N))
    for _ in range(6):
        lam = rng.uniform(18.0, 70.0)
        th = rng.uniform(0.0, 2.0 * np.pi)
        amp = rng.uniform(0.02, 0.05)
        ph = rng.uniform(0.0, 2.0 * np.pi)
        k = 2.0 * np.pi / lam
        z += amp * np.sin(k * (np.cos(th) * xx + np.sin(th) * yy) + ph)
    zhp = _highpass_nan(z.astype(np.float32), HP_SIGMA)
    zr = _highpass_nan((z + rng.normal(0.0, 0.005, z.shape)).astype(np.float32), HP_SIGMA)

    gy, gx = np.gradient(nd.gaussian_filter(np.nan_to_num(zhp.astype(np.float64)), 5.0))
    sA = 0.1 * gx / (gx.std() + 1e-12)
    sB = 0.1 * gy / (gy.std() + 1e-12)
    ch = {
        "bsd_ne": 1.0 + sA + sB + rng.normal(0.0, noise, z.shape),
        "bsd_se": 1.0 + sA - sB + rng.normal(0.0, noise, z.shape),
        "bsd_nw": 1.0 - sA + sB + rng.normal(0.0, noise, z.shape),
        "bsd_sw": 1.0 - sA - sB + rng.normal(0.0, noise, z.shape),
        "bsd_comp": rng.normal(0.0, 0.05, z.shape),
        "bsd_height_saved": (zhp + rng.normal(0.0, 0.01, z.shape)).astype(np.float32),
        "afm_topo_hp": zhp,
        "afm_topo_retrace": zr,
    }
    ch = {k: np.asarray(v, dtype=np.float32) for k, v in ch.items()}
    mask = np.ones((N, N), dtype=bool)
    return AlignedStack(
        sample_id="synthetic",
        pixel_size_um=PX_UM,
        width_um=N * PX_UM,
        height_um=N * PX_UM,
        channels=ch,
        masks={"afm": mask},
        channel_status={},
    )


def _ax_ay(stack: AlignedStack):
    ch = stack.channels
    q = {k: np.nan_to_num(ch[k].astype(np.float64)) for k in ("bsd_ne", "bsd_nw", "bsd_se", "bsd_sw")}
    tot = np.where((q["bsd_ne"] + q["bsd_nw"] + q["bsd_se"] + q["bsd_sw"]) > 0,
                   q["bsd_ne"] + q["bsd_nw"] + q["bsd_se"] + q["bsd_sw"], 1.0)
    ax = nd.gaussian_filter((q["bsd_ne"] + q["bsd_se"] - q["bsd_nw"] - q["bsd_sw"]) / tot, 5.0)
    ay = nd.gaussian_filter((q["bsd_ne"] + q["bsd_nw"] - q["bsd_se"] - q["bsd_sw"]) / tot, 5.0)
    return ax, ay


def _insample_fc_rmse_nm(stack: AlignedStack) -> float:
    """Reference: betas, FC integration and affine calibration all fit AND scored on the same overlap."""
    ax, ay = _ax_ay(stack)
    mask = nd.binary_erosion(stack.masks["afm"], iterations=18)
    yy, xx = np.nonzero(mask)
    gt = stack.channels["afm_topo_hp"]
    gy, gx = np.gradient(nd.gaussian_filter(np.nan_to_num(gt.astype(np.float64)), 5.0))
    ys, xs = yy[::5], xx[::5]
    _, bx, by = _fit_and_eval_slopes(ax, ay, gx, gy, (ys, xs), (ys, xs))
    fc = frankot_chellappa(bx[0] * ax + bx[1] * ay + bx[2], by[0] * ax + by[1] * ay + by[2])
    fc_hp = _highpass_nan(np.where(stack.masks["afm"], fc, np.nan), HP_SIGMA)
    p = fc_hp[mask].astype(np.float64)
    g = gt[mask].astype(np.float64)
    a, b = np.polyfit(p, g, 1)
    return float(np.sqrt(np.mean((a * p + b - g) ** 2))) * 1000.0


def test_crossfit_rmse_not_below_insample_over_seeds():
    cf, ins = [], []
    for seed in range(5):
        stack = _synthetic_stack(seed)
        res, _ = audit_bsd_to_afm(stack)
        assert res.has_bsd is True
        assert res.albedo_fc_height_rmse_nm is not None
        cf.append(res.albedo_fc_height_rmse_nm)
        ins.append(_insample_fc_rmse_nm(stack))
        # Honest labelling of in-sample quantities
        d = res.to_dict()
        assert d["slope_r2_aligned_trace_is_in_sample"] is True
        assert d["slope_r2_crossfit_trace"] is not None
        assert d["partial_crossfit_albedo_fc_height_rmse_nm"] is not None
        assert set(d["crossfit_split_status"]) == {"left_to_right", "right_to_left", "top_to_bottom", "bottom_to_top"}
    assert np.mean(cf) >= np.mean(ins) - 1e-6, (cf, ins)


def test_coefficients_never_see_held_out_pixels():
    stack = _synthetic_stack(7)
    ax, ay = _ax_ay(stack)
    mask = nd.binary_erosion(stack.masks["afm"], iterations=18)
    afm_hp = stack.channels["afm_topo_hp"].astype(np.float64)
    saved_hp = _highpass_nan(np.where(stack.masks["afm"], stack.channels["bsd_height_saved"], np.nan), HP_SIGMA)
    gx_full, gy_full = np.gradient(nd.gaussian_filter(np.nan_to_num(afm_hp), 5.0))
    bands = [("full_band", "full", 0.0, 0.0), ("mid_band", "mid", 0.0, 4.0)]
    tr_sel, te_sel = _half_splits(mask)["left_to_right"]

    base = _crossfit_one_split(ax, ay, afm_hp, saved_hp, stack.masks["afm"], tr_sel, te_sel,
                               gx_full, gy_full, bands, HP_SIGMA)
    assert base["status"] == "ok"

    # Corrupt ONLY the held-out half of the AFM ground truth and of the saved height.
    rng = np.random.default_rng(123)
    afm_bad = afm_hp.copy()
    afm_bad[te_sel] = rng.normal(0.0, 5.0, size=int(te_sel.sum()))
    gx_bad = gx_full.copy()
    gy_bad = gy_full.copy()
    gx_bad[te_sel] = 99.0
    gy_bad[te_sel] = -99.0
    bad = _crossfit_one_split(ax, ay, afm_bad, saved_hp, stack.masks["afm"], tr_sel, te_sel,
                              gx_bad, gy_bad, bands, HP_SIGMA)
    assert bad["status"] == "ok"

    # Coefficients are bit-identical.
    assert np.array_equal(np.asarray(base["beta_x"]), np.asarray(bad["beta_x"]))
    assert np.array_equal(np.asarray(base["beta_y"]), np.asarray(bad["beta_y"]))
    # Per-band affine calibrations (fit on train half only) are identical.
    for bname in ("full_band", "mid_band"):
        for kind in ("fc", "saved"):
            assert base["bands"][bname][kind]["affine"] == bad["bands"][bname][kind]["affine"]
    # Only the held-out scores may move.
    assert base["bands"]["full_band"]["fc"]["rmse_nm"] != bad["bands"]["full_band"]["fc"]["rmse_nm"]


def test_small_split_returns_null_not_in_sample():
    stack = _synthetic_stack(3)
    ax, ay = _ax_ay(stack)
    mask = nd.binary_erosion(stack.masks["afm"], iterations=18)
    afm_hp = stack.channels["afm_topo_hp"].astype(np.float64)
    saved_hp = _highpass_nan(np.where(stack.masks["afm"], stack.channels["bsd_height_saved"], np.nan), HP_SIGMA)
    gx_full, gy_full = np.gradient(nd.gaussian_filter(np.nan_to_num(afm_hp), 5.0))

    # Training region far too small: should be null with a reason and no coefficients / scores.
    tr_sel = np.zeros_like(mask)
    tr_sel[60:62, 60:70] = True
    te_sel = mask & ~tr_sel
    out = _crossfit_one_split(ax, ay, afm_hp, saved_hp, stack.masks["afm"], tr_sel, te_sel,
                              gx_full, gy_full, [("full_band", "full", 0.0, 0.0)], HP_SIGMA)
    assert out["status"] == "null"
    assert "too small" in out["reason"]
    assert "bands" not in out and "slope_r2" not in out and "beta_x" not in out

    # Held-out region too small (in-sample would be the only alternative): also null.
    tr_big = mask.copy()
    tr_big[:, :] &= True
    te_tiny = np.zeros_like(mask)
    te_tiny[80:82, 80:90] = True
    tr_big &= ~te_tiny
    out2 = _crossfit_one_split(ax, ay, afm_hp, saved_hp, stack.masks["afm"], tr_big, te_tiny,
                               gx_full, gy_full, [("full_band", "full", 0.0, 0.0)], HP_SIGMA)
    assert out2["status"] == "null"
    assert out2["n_test"] < _CROSSFIT_MIN_N
