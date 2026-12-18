"""Pillar 4 + Milestone 2 — 4Q-BSD Photometric Stereo 3D Reconstruction,
Spatial-Frequency Band-Pass Analysis & Physical Error-Budget Audit.

Quantitatively audits how well four-quadrant backscattered electron (4Q-BSD)
shading reconstructs real AFM surface slopes and 3D height across Brass,
Polymer Fine, and Polymer Broad (while explicitly reporting Wire = N/A).

Upgrades over basic slope regression:
  1. Nominal -> Rigid -> LOQO-CV Non-Rigid Drift alignment comparison
  2. Independent retrace validation + AFM trace-retrace hysteresis floor (nm),
     reported both as RMS(trace - retrace) and per-trace RMS/sqrt(2), through
     the same band filters as the height comparison
  3. FULLY cross-fitted evaluation over four spatial splits (L->R, R->L, T->B,
     B->T): slope betas, affine height calibration and band-specific
     calibration are all fitted on the training half only and scored on the
     held-out half. The legacy full-overlap-beta numbers are kept under
     ``partial_crossfit_*`` keys for transparency.
  4. Frankot-Chellappa FFT Poisson 3D height integration vs. FusionScope saved
     BSD height decomposed across 3 physical spatial-frequency bands:
     fine (<1 um), mid (1-5 um), and coarse (>5 um), plus the full band.
  5. Physical error-budget attribution (Z-contrast bleed-through |grad BSD_comp|,
     steep-slope shadowing, AFM hysteresis) + pure-BSD pixelwise uncertainty map
     calibrated against out-of-fold AFM error.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy import ndimage as nd

from .alignment import AlignmentResult
from .attribution import AlignedStack, _highpass_nan

# Minimum number of pixels (train or held-out) for a cross-fit split to count.
_CROSSFIT_MIN_N = 50
# Training / slope-evaluation subsampling stride (matches the legacy fits).
_SUBSAMPLE = 5
# Gaussian scale used for gradient targets (matches the legacy gradients).
_GRAD_SIGMA = 5.0

# Slope R^2 keys that are fitted AND scored on the same pixels (in-sample).
_SLOPE_R2_IN_SAMPLE_KEYS = [
    "slope_r2_nominal_trace",
    "slope_r2_rigid_trace",
    "slope_r2_aligned_trace",
    "slope_r2_nominal_retrace",
    "slope_r2_aligned_retrace",
]


def _rnd(v: Optional[float], d: int = 4) -> Optional[float]:
    if v is None:
        return None
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return None
    return None if not np.isfinite(fv) else round(fv, d)


def _fmt(v: Optional[float], spec: str) -> str:
    if v is None or not np.isfinite(v):
        return "n/a"
    return format(float(v), spec)


def _mean_valid(vals) -> Tuple[Optional[float], int]:
    v = [float(x) for x in vals if x is not None and np.isfinite(x)]
    return (float(np.mean(v)) if v else None), len(v)


@dataclass
class BSDAuditResult:
    sample_id: str
    has_bsd: bool
    n_valid_pixels: int = 0
    # In-sample slope R^2 (betas fit and scored on the same overlap pixels)
    slope_r2_nominal_trace: Optional[float] = None
    slope_r2_rigid_trace: Optional[float] = None
    slope_r2_aligned_trace: Optional[float] = None
    slope_r2_nominal_retrace: Optional[float] = None
    slope_r2_aligned_retrace: Optional[float] = None
    # Fully cross-fitted slope R^2 (betas from training half, scored on held-out half)
    slope_r2_crossfit_trace: Optional[float] = None
    slope_r2_crossfit_trace_by_split: Dict[str, Optional[float]] = field(default_factory=dict)
    crossfit_split_status: Dict[str, str] = field(default_factory=dict)
    # Legacy partial half-image CV (betas fit on train half with full-field gradient targets)
    half_image_cv_r2: Dict[str, float] = field(default_factory=dict)
    half_image_cv_min: Optional[float] = None
    half_image_cv_max: Optional[float] = None
    # PRIMARY: fully cross-fitted full-band height metrics (mean over 4 splits)
    saved_bsd_height_corr_r: Optional[float] = None
    saved_bsd_height_rmse_nm: Optional[float] = None
    albedo_fc_height_corr_r: Optional[float] = None
    albedo_fc_height_rmse_nm: Optional[float] = None
    # LEGACY partial cross-fit (full-overlap betas; affine cross-fit only)
    partial_crossfit_saved_bsd_height_corr_r: Optional[float] = None
    partial_crossfit_saved_bsd_height_rmse_nm: Optional[float] = None
    partial_crossfit_albedo_fc_height_corr_r: Optional[float] = None
    partial_crossfit_albedo_fc_height_rmse_nm: Optional[float] = None
    afm_hysteresis_rmse_nm: Optional[float] = None
    afm_hysteresis_floor_rmse_nm: Optional[float] = None
    frequency_bands: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    error_budget: Dict[str, Optional[float]] = field(default_factory=dict)
    circularity_note: str = ""
    honest_verdict: str = ""

    def to_dict(self) -> Dict[str, object]:
        return {
            "sample_id": self.sample_id,
            "has_bsd": self.has_bsd,
            "n_valid_pixels": self.n_valid_pixels,
            "slope_r2_nominal_trace": _rnd(self.slope_r2_nominal_trace),
            "slope_r2_rigid_trace": _rnd(self.slope_r2_rigid_trace),
            "slope_r2_aligned_trace": _rnd(self.slope_r2_aligned_trace),
            "slope_r2_aligned_trace_is_in_sample": True,
            "slope_r2_is_in_sample_keys": list(_SLOPE_R2_IN_SAMPLE_KEYS),
            "slope_r2_nominal_retrace": _rnd(self.slope_r2_nominal_retrace),
            "slope_r2_aligned_retrace": _rnd(self.slope_r2_aligned_retrace),
            "slope_r2_crossfit_trace": _rnd(self.slope_r2_crossfit_trace),
            "slope_r2_crossfit_trace_by_split": {k: _rnd(v) for k, v in self.slope_r2_crossfit_trace_by_split.items()},
            "crossfit_split_status": dict(self.crossfit_split_status),
            "half_image_cv_r2": {k: round(v, 4) for k, v in self.half_image_cv_r2.items()},
            "half_image_cv_is_partial_crossfit": True,
            "half_image_cv_min": _rnd(self.half_image_cv_min),
            "half_image_cv_max": _rnd(self.half_image_cv_max),
            "saved_bsd_height_corr_r": _rnd(self.saved_bsd_height_corr_r),
            "saved_bsd_height_rmse_nm": _rnd(self.saved_bsd_height_rmse_nm, 2),
            "albedo_fc_height_corr_r": _rnd(self.albedo_fc_height_corr_r),
            "albedo_fc_height_rmse_nm": _rnd(self.albedo_fc_height_rmse_nm, 2),
            "partial_crossfit_saved_bsd_height_corr_r": _rnd(self.partial_crossfit_saved_bsd_height_corr_r),
            "partial_crossfit_saved_bsd_height_rmse_nm": _rnd(self.partial_crossfit_saved_bsd_height_rmse_nm, 2),
            "partial_crossfit_albedo_fc_height_corr_r": _rnd(self.partial_crossfit_albedo_fc_height_corr_r),
            "partial_crossfit_albedo_fc_height_rmse_nm": _rnd(self.partial_crossfit_albedo_fc_height_rmse_nm, 2),
            "afm_hysteresis_rmse_nm": _rnd(self.afm_hysteresis_rmse_nm, 2),
            "afm_hysteresis_floor_rmse_nm": _rnd(self.afm_hysteresis_floor_rmse_nm, 2),
            "frequency_bands": self.frequency_bands,
            "error_budget": self.error_budget,
            "circularity_note": self.circularity_note,
            "honest_verdict": self.honest_verdict,
        }


def frankot_chellappa(gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    """Integrate 2D gradient field (gx = dz/dx, gy = dz/dy) via periodic FFT Poisson solver."""
    H, W = gx.shape
    fx = np.fft.fftfreq(W)[None, :] * 2.0 * np.pi
    fy = np.fft.fftfreq(H)[:, None] * 2.0 * np.pi
    denom = fx ** 2 + fy ** 2
    denom[0, 0] = 1.0
    Gx = np.fft.fft2(gx)
    Gy = np.fft.fft2(gy)
    Z = (-1j * fx * Gx - 1j * fy * Gy) / denom
    Z[0, 0] = 0.0
    return np.real(np.fft.ifft2(Z)).astype(np.float32)


# Backwards-compatible alias
_frankot_chellappa = frankot_chellappa


def _fit_and_eval_slopes(
    ax: np.ndarray,
    ay: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    tr_idx: Tuple[np.ndarray, np.ndarray],
    te_idx: Tuple[np.ndarray, np.ndarray],
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Fit linear mapping from albedo-normalized BSD differences (ax, ay) -> AFM slopes (gx, gy)."""
    X_tr = np.stack([ax[tr_idx], ay[tr_idx], np.ones(len(tr_idx[0]))], axis=1)
    X_te = np.stack([ax[te_idx], ay[te_idx], np.ones(len(te_idx[0]))], axis=1)
    r2s = []
    betas = []
    for g in (gx, gy):
        y_tr = g[tr_idx]
        y_te = g[te_idx]
        beta, *_ = np.linalg.lstsq(X_tr, y_tr, rcond=None)
        pred = X_te @ beta
        r2 = 1.0 - float(np.mean((y_te - pred) ** 2)) / (float(np.var(y_te)) + 1e-12)
        r2s.append(r2)
        betas.append(beta)
    return 0.5 * (r2s[0] + r2s[1]), betas[0], betas[1]


def _height_corr_and_oos_rmse_nm(pred_hp: np.ndarray, gt_hp: np.ndarray, mask: np.ndarray) -> Tuple[float, float]:
    """LEGACY partial metric: Pearson r on the full mask and an affine calibration cross-fit
    left->right / right->left. Betas upstream of ``pred_hp`` are still fit on the full overlap,
    so this is only a partial cross-fit. No in-sample fallback: returns NaN RMSE if no half-split
    has enough pixels.
    """
    yy, xx = np.nonzero(mask)
    if yy.size < 60:
        return float("nan"), float("nan")
    p = pred_hp[yy, xx].astype(np.float64)
    g = gt_hp[yy, xx].astype(np.float64)
    ok = np.isfinite(p) & np.isfinite(g)
    p, g, xx_ok = p[ok], g[ok], xx[ok]
    if p.size < 60 or p.std() < 1e-12 or g.std() < 1e-12:
        return float("nan"), float("nan")
    r = float(np.corrcoef(p, g)[0, 1])

    xmid = float(np.median(xx_ok))
    left = xx_ok < xmid
    right = ~left
    sq_errs = []
    for tr, te in ((left, right), (right, left)):
        if tr.sum() >= 25 and te.sum() >= 25 and p[tr].std() > 1e-12:
            a, b = np.polyfit(p[tr], g[tr], 1)
            sq_errs.append(np.mean((a * p[te] + b - g[te]) ** 2))
    if not sq_errs:
        return r, float("nan")
    rmse_um = float(np.sqrt(np.mean(sq_errs)))
    return r, rmse_um * 1000.0


def _gauss_nan(arr: np.ndarray, sigma: float) -> np.ndarray:
    """NaN-aware normalized Gaussian smoothing (zero edge zero-fill inflation)."""
    m = np.isfinite(arr)
    if not np.any(m):
        return np.full_like(arr, np.nan, dtype=np.float32)
    w = nd.gaussian_filter(m.astype(np.float64), sigma)
    num = nd.gaussian_filter(np.where(m, arr.astype(np.float64), 0.0), sigma)
    out = np.full_like(arr, np.nan, dtype=np.float32)
    ok = m & (w > 1e-6)
    out[ok] = (num[ok] / w[ok]).astype(np.float32)
    return out


def _bandpass_nan(arr: np.ndarray, sigma_lo: float, sigma_hi: float) -> np.ndarray:
    """NaN-aware spatial band-pass filter between Gaussian scales sigma_lo and sigma_hi."""
    lo = _gauss_nan(arr, sigma_lo) if sigma_lo > 0 else arr.astype(np.float32)
    if sigma_hi > 0:
        hi = _gauss_nan(arr, sigma_hi)
        return (lo - hi).astype(np.float32)
    return lo


def _half_splits(mask: np.ndarray) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Four spatial half-splits of the overlap mask: (train_region, test_region) boolean maps."""
    rr, cc = np.nonzero(mask)
    xmid = float(np.median(cc))
    ymid = float(np.median(rr))
    H, W = mask.shape
    col = np.arange(W)[None, :]
    row = np.arange(H)[:, None]
    lt = mask & (col < xmid)
    rt = mask & (col >= xmid)
    tp = mask & (row < ymid)
    bt = mask & (row >= ymid)
    return {
        "left_to_right": (lt, rt),
        "right_to_left": (rt, lt),
        "top_to_bottom": (tp, bt),
        "bottom_to_top": (bt, tp),
    }


def _gradients_from_region(afm_hp: np.ndarray, region: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """AFM gradient targets computed ONLY from pixels inside ``region``.

    Pixels outside the region are NaN before smoothing, and the NaN-aware Gaussian uses only
    finite values, so no target depends on held-out-half AFM data.
    """
    filled = _gauss_nan(np.where(region, afm_hp, np.nan).astype(np.float32), _GRAD_SIGMA)
    f = np.nan_to_num(filled.astype(np.float64))
    gy, gx = np.gradient(f)
    return gx, gy


def _lstsq_betas(ax: np.ndarray, ay: np.ndarray, y: np.ndarray, idx: Tuple[np.ndarray, np.ndarray]):
    """Least squares y ~ beta0*ax + beta1*ay + beta2 over idx (finite pixels only)."""
    ok = np.isfinite(y[idx]) & np.isfinite(ax[idx]) & np.isfinite(ay[idx])
    idx = (idx[0][ok], idx[1][ok])
    X = np.stack([ax[idx], ay[idx], np.ones(len(idx[0]))], axis=1)
    beta, *_ = np.linalg.lstsq(X, y[idx], rcond=None)
    return beta, int(len(idx[0]))


def _r2_on(ax: np.ndarray, ay: np.ndarray, y: np.ndarray, beta: np.ndarray, idx: Tuple[np.ndarray, np.ndarray]) -> float:
    yt = y[idx].astype(np.float64)
    pred = beta[0] * ax[idx] + beta[1] * ay[idx] + beta[2]
    return 1.0 - float(np.mean((yt - pred) ** 2)) / (float(np.var(yt)) + 1e-12)


def _crossfit_one_split(
    ax: np.ndarray,
    ay: np.ndarray,
    afm_hp: np.ndarray,
    saved_hp: np.ndarray,
    stack_mask: np.ndarray,
    tr_sel: np.ndarray,
    te_sel: np.ndarray,
    gx_full: np.ndarray,
    gy_full: np.ndarray,
    band_specs,
    hp_sigma: float,
) -> Dict[str, Any]:
    """Fully cross-fitted reconstruction for one split.

    Every fitted coefficient (slope betas, per-band affine calibrations) uses only train-region
    pixels. Test-region pixels enter only as inputs (BSD signals) and as ground truth for scoring.
    """
    n_train = int(tr_sel.sum())
    n_test = int(te_sel.sum())
    out: Dict[str, Any] = {"status": "ok", "reason": None, "n_train": n_train, "n_test": n_test}

    tr_all = np.nonzero(tr_sel)
    tr_sub = (tr_all[0][::_SUBSAMPLE], tr_all[1][::_SUBSAMPLE])
    te_all = np.nonzero(te_sel)
    te_sub = (te_all[0][::_SUBSAMPLE], te_all[1][::_SUBSAMPLE])
    if len(tr_sub[0]) < _CROSSFIT_MIN_N or n_test < _CROSSFIT_MIN_N:
        out["status"] = "null"
        out["reason"] = (
            f"split too small for cross-fit (train subsample {len(tr_sub[0])}, held-out {n_test}; "
            f"minimum {_CROSSFIT_MIN_N}); reported as null, no in-sample fallback"
        )
        return out

    gx_tr, gy_tr = _gradients_from_region(afm_hp, tr_sel)
    beta_x, n_fit_x = _lstsq_betas(ax, ay, gx_tr, tr_sub)
    beta_y, n_fit_y = _lstsq_betas(ax, ay, gy_tr, tr_sub)
    if min(n_fit_x, n_fit_y) < _CROSSFIT_MIN_N:
        out["status"] = "null"
        out["reason"] = f"too few finite training targets ({min(n_fit_x, n_fit_y)})"
        return out

    out["slope_r2"] = 0.5 * (
        _r2_on(ax, ay, gx_full, beta_x, te_sub) + _r2_on(ax, ay, gy_full, beta_y, te_sub)
    )

    pred_gx = beta_x[0] * ax + beta_x[1] * ay + beta_x[2]
    pred_gy = beta_y[0] * ax + beta_y[1] * ay + beta_y[2]
    fc_height = frankot_chellappa(pred_gx, pred_gy)
    fc_hp = _highpass_nan(np.where(stack_mask, fc_height, np.nan), hp_sigma)
    out["fc_hp"] = fc_hp
    out["beta_x"] = [float(v) for v in beta_x]
    out["beta_y"] = [float(v) for v in beta_y]

    bands: Dict[str, Dict[str, Any]] = {}
    for bname, _blbl, slo, shi in band_specs:
        gt_full = _bandpass_nan(afm_hp, slo, shi)
        gt_train = _bandpass_nan(np.where(tr_sel, afm_hp, np.nan), slo, shi)
        preds = {
            "fc": _bandpass_nan(fc_hp, slo, shi),
            "saved": _bandpass_nan(saved_hp, slo, shi),
        }
        bands[bname] = {}
        for kind, pred in preds.items():
            entry: Dict[str, Any] = {"corr_r": None, "rmse_nm": None, "affine": None}
            cal = tr_sel & np.isfinite(pred) & np.isfinite(gt_train)
            if cal.sum() < _CROSSFIT_MIN_N or float(pred[cal].std()) < 1e-12:
                entry["reason"] = "calibration set too small or degenerate"
                bands[bname][kind] = entry
                continue
            a, b = np.polyfit(pred[cal].astype(np.float64), gt_train[cal].astype(np.float64), 1)
            te = te_sel & np.isfinite(pred) & np.isfinite(gt_full)
            if int(te.sum()) < _CROSSFIT_MIN_N:
                entry["reason"] = "held-out set too small"
                bands[bname][kind] = entry
                continue
            p = pred[te].astype(np.float64)
            g = gt_full[te].astype(np.float64)
            r = float(np.corrcoef(p, g)[0, 1]) if p.std() > 1e-12 and g.std() > 1e-12 else float("nan")
            rmse_nm = float(np.sqrt(np.mean((a * p + b - g) ** 2))) * 1000.0
            entry["corr_r"] = _rnd(r, 6)
            entry["rmse_nm"] = _rnd(rmse_nm, 6)
            entry["affine"] = (float(a), float(b))
            bands[bname][kind] = entry
    out["bands"] = bands
    return out


def _error_budget(
    err_map_nm: Optional[np.ndarray],
    comp_grad: np.ndarray,
    true_slope: np.ndarray,
    hyst_diff_nm: np.ndarray,
    unc_map: np.ndarray,
    mask: np.ndarray,
) -> Dict[str, Optional[float]]:
    keys = [
        "err_corr_z_contrast_grad",
        "err_corr_steep_slope",
        "err_corr_afm_hysteresis",
        "bsd_only_uncertainty_top20_err_nm",
        "bsd_only_uncertainty_bot20_err_nm",
        "bsd_only_uncertainty_enrichment_x",
    ]
    if err_map_nm is None:
        return {k: None for k in keys}
    e_v = err_map_nm[mask]
    u_v = unc_map[mask]
    if e_v.size == 0 or not np.all(np.isfinite(e_v)) or e_v.std() <= 1e-9:
        return {k: None for k in keys}
    r_zgrad = float(np.corrcoef(e_v, comp_grad[mask])[0, 1])
    r_slope = float(np.corrcoef(e_v, true_slope[mask])[0, 1])
    r_hyst = float(np.corrcoef(e_v, hyst_diff_nm[mask])[0, 1])
    hi_err = float(np.mean(e_v[u_v >= np.percentile(u_v, 80)]))
    lo_err = float(np.mean(e_v[u_v <= np.percentile(u_v, 20)]))
    enrichment = hi_err / max(lo_err, 1e-6)
    return {
        "err_corr_z_contrast_grad": _rnd(r_zgrad, 4),
        "err_corr_steep_slope": _rnd(r_slope, 4),
        "err_corr_afm_hysteresis": _rnd(r_hyst, 4),
        "bsd_only_uncertainty_top20_err_nm": _rnd(hi_err, 2),
        "bsd_only_uncertainty_bot20_err_nm": _rnd(lo_err, 2),
        "bsd_only_uncertainty_enrichment_x": _rnd(enrichment, 2),
    }


def audit_bsd_to_afm(
    stack: AlignedStack,
    alignment: Optional[AlignmentResult] = None,
    nominal_afm_trace: Optional[np.ndarray] = None,
    nominal_afm_retrace: Optional[np.ndarray] = None,
) -> Tuple[BSDAuditResult, Dict[str, np.ndarray]]:
    """Run honest BSD-to-AFM slope, 3D Poisson height, band-pass & error-budget audit."""
    if "bsd_ne" not in stack.channels:
        return (
            BSDAuditResult(
                sample_id=stack.sample_id,
                has_bsd=False,
                honest_verdict="No BSD detector channels in Wire dataset; AFM topography is the sole direct height modality.",
            ),
            {},
        )

    ch = stack.channels
    mask = nd.binary_erosion(stack.masks["afm"], iterations=18)
    yy, xx = np.nonzero(mask)
    if yy.size < 200:
        return (
            BSDAuditResult(sample_id=stack.sample_id, has_bsd=True, honest_verdict="Insufficient AFM/BSD overlap."),
            {},
        )

    hp_sigma = 40.0 if stack.sample_id == "brass" else 30.0
    px_um = stack.pixel_size_um

    # Albedo-normalized 4-quadrant BSD differences (cancels uniform Z-contrast gain)
    q_ne = np.nan_to_num(ch["bsd_ne"].astype(np.float64))
    q_nw = np.nan_to_num(ch["bsd_nw"].astype(np.float64))
    q_se = np.nan_to_num(ch["bsd_se"].astype(np.float64))
    q_sw = np.nan_to_num(ch["bsd_sw"].astype(np.float64))
    tot = np.where((q_ne + q_nw + q_se + q_sw) > 0, q_ne + q_nw + q_se + q_sw, 1.0)
    ax = nd.gaussian_filter((q_ne + q_se - q_nw - q_sw) / tot, 5.0)
    ay = nd.gaussian_filter((q_ne + q_nw - q_se - q_sw) / tot, 5.0)

    afm_t_hp = ch["afm_topo_hp"]
    afm_r_hp = _highpass_nan(ch["afm_topo_retrace"], hp_sigma)
    gy_t, gx_t = np.gradient(nd.gaussian_filter(np.nan_to_num(afm_t_hp), _GRAD_SIGMA))
    gy_r, gx_r = np.gradient(nd.gaussian_filter(np.nan_to_num(afm_r_hp), _GRAD_SIGMA))

    # AFM trace-retrace hysteresis (RMS of the difference; per-trace floor = RMS/sqrt(2))
    hyst_diff_nm = np.abs(afm_t_hp - afm_r_hp) * 1000.0
    afm_hyst_rmse_nm = float(np.sqrt(np.nanmean((hyst_diff_nm[mask]) ** 2)))
    afm_hyst_floor_nm = afm_hyst_rmse_nm / np.sqrt(2.0)

    ys, xs = yy[::5], xx[::5]
    # IN-SAMPLE slope fits (betas fit and scored on the same overlap pixels)
    r2_aln_t, beta_x, beta_y = _fit_and_eval_slopes(ax, ay, gx_t, gy_t, (ys, xs), (ys, xs))
    r2_aln_r, _, _ = _fit_and_eval_slopes(ax, ay, gx_r, gy_r, (ys, xs), (ys, xs))

    r2_rigid_t = r2_aln_t
    if "afm_topo_rigid" in ch:
        rig_m = nd.binary_erosion(np.isfinite(ch["afm_topo_rigid"]), iterations=18)
        yyr, xxr = np.nonzero(rig_m)
        if yyr.size >= 200:
            rig_hp = _highpass_nan(ch["afm_topo_rigid"], hp_sigma)
            gy_rig, gx_rig = np.gradient(nd.gaussian_filter(np.nan_to_num(rig_hp), _GRAD_SIGMA))
            r2_rigid_t, _, _ = _fit_and_eval_slopes(ax, ay, gx_rig, gy_rig, (yyr[::5], xxr[::5]), (yyr[::5], xxr[::5]))

    r2_nom_t = float("nan")
    r2_nom_r = float("nan")
    if nominal_afm_trace is not None:
        m_n = nd.binary_erosion(np.isfinite(nominal_afm_trace) & (nominal_afm_trace != 0), iterations=18)
        yyn, xxn = np.nonzero(m_n)
        if yyn.size >= 200:
            yn, xn = yyn[::5], xxn[::5]
            nt_hp = _highpass_nan(nominal_afm_trace, hp_sigma)
            gyn, gxn = np.gradient(nd.gaussian_filter(np.nan_to_num(nt_hp), _GRAD_SIGMA))
            r2_nom_t, _, _ = _fit_and_eval_slopes(ax, ay, gxn, gyn, (yn, xn), (yn, xn))
            if nominal_afm_retrace is not None:
                nr_hp = _highpass_nan(nominal_afm_retrace, hp_sigma)
                gynr, gxnr = np.gradient(nd.gaussian_filter(np.nan_to_num(nr_hp), _GRAD_SIGMA))
                r2_nom_r, _, _ = _fit_and_eval_slopes(ax, ay, gxnr, gynr, (yn, xn), (yn, xn))

    # LEGACY partial half-image CV (betas from train half; gradient targets from full field)
    ymid = float(np.median(ys))
    xmid = float(np.median(xs))
    legacy_splits = {
        "left_to_right": (xs < xmid, xs >= xmid),
        "right_to_left": (xs >= xmid, xs < xmid),
        "top_to_bottom": (ys < ymid, ys >= ymid),
        "bottom_to_top": (ys >= ymid, ys < ymid),
    }
    cv_scores: Dict[str, float] = {}
    for sname, (tr_m, te_m) in legacy_splits.items():
        if tr_m.sum() >= 50 and te_m.sum() >= 50:
            cv_r2, _, _ = _fit_and_eval_slopes(ax, ay, gx_t, gy_t, (ys[tr_m], xs[tr_m]), (ys[te_m], xs[te_m]))
            cv_scores[sname] = float(cv_r2)
    cv_vals = list(cv_scores.values())
    cv_min = min(cv_vals) if cv_vals else float("nan")
    cv_max = max(cv_vals) if cv_vals else float("nan")

    # ---- Band definitions (physical spatial wavelengths) ----
    # 50%-amplitude cutoff of a 2D Gaussian with sigma: lambda_c = pi*sqrt(2/ln2)*sigma ~= 5.336*sigma.
    s_1um = 1.0 / (5.336 * max(px_um, 1e-4))
    s_5um = 5.0 / (5.336 * max(px_um, 1e-4))
    band_specs = [
        ("fine_band", "<1.0 um", 0.0, s_1um),
        ("mid_band", "1.0-5.0 um", s_1um, s_5um),
        ("coarse_band", ">5.0 um", s_5um, 0.0),
    ]
    all_bands = [("full_band", "unfiltered (full band)", 0.0, 0.0)] + band_specs

    # ---- LEGACY partial height path: betas fit on the full overlap ----
    pred_gx_p = beta_x[0] * ax + beta_x[1] * ay + beta_x[2]
    pred_gy_p = beta_y[0] * ax + beta_y[1] * ay + beta_y[2]
    fc_height_partial = frankot_chellappa(pred_gx_p, pred_gy_p)
    fc_hp_partial = _highpass_nan(np.where(stack.masks["afm"], fc_height_partial, np.nan), hp_sigma)
    saved_hp = _highpass_nan(np.where(stack.masks["afm"], ch["bsd_height_saved"], np.nan), hp_sigma)

    partial_bands: Dict[str, Dict[str, float]] = {}
    for bname, _blbl, slo, shi in all_bands:
        gt_b = _bandpass_nan(afm_t_hp, slo, shi)
        re_b = _bandpass_nan(afm_r_hp, slo, shi)
        fc_b = _bandpass_nan(fc_hp_partial, slo, shi)
        sv_b = _bandpass_nan(saved_hp, slo, shi)
        r_fc_p, e_fc_p = _height_corr_and_oos_rmse_nm(fc_b, gt_b, mask)
        r_sv_p, e_sv_p = _height_corr_and_oos_rmse_nm(sv_b, gt_b, mask)
        partial_bands[bname] = {"fc_r": r_fc_p, "fc_e": e_fc_p, "sv_r": r_sv_p, "sv_e": e_sv_p}

    # ---- PRIMARY: fully cross-fitted four-split evaluation ----
    splits = _half_splits(mask)
    cross: Dict[str, Dict[str, Any]] = {
        s: _crossfit_one_split(
            ax, ay, afm_t_hp, saved_hp, stack.masks["afm"], tr_sel, te_sel, gx_t, gy_t, all_bands, hp_sigma
        )
        for s, (tr_sel, te_sel) in splits.items()
    }

    def _cross_metric(bname: str, kind: str, key: str):
        vals = [
            res["bands"][bname][kind][key]
            for res in cross.values()
            if res["status"] == "ok" and res["bands"][bname][kind].get(key) is not None
        ]
        return _mean_valid(vals)

    def _per_split(res: Dict[str, Any], bname: str) -> Dict[str, Any]:
        if res["status"] != "ok":
            return {"status": "null", "reason": res["reason"], "n_train": res["n_train"], "n_test": res["n_test"]}
        b = res["bands"][bname]
        return {
            "status": "ok",
            "n_train": res["n_train"],
            "n_test": res["n_test"],
            "fc_corr_r": _rnd(b["fc"]["corr_r"]),
            "fc_rmse_nm": _rnd(b["fc"]["rmse_nm"], 2),
            "saved_corr_r": _rnd(b["saved"]["corr_r"]),
            "saved_rmse_nm": _rnd(b["saved"]["rmse_nm"], 2),
        }

    freq_bands: Dict[str, Dict[str, Any]] = {}
    for bname, blbl, slo, shi in all_bands:
        fc_r, fc_n = _cross_metric(bname, "fc", "corr_r")
        fc_e, _ = _cross_metric(bname, "fc", "rmse_nm")
        sv_r, _ = _cross_metric(bname, "saved", "corr_r")
        sv_e, _ = _cross_metric(bname, "saved", "rmse_nm")
        gt_b = _bandpass_nan(afm_t_hp, slo, shi)
        re_b = _bandpass_nan(afm_r_hp, slo, shi)
        hyst_raw = float(np.sqrt(np.nanmean(((gt_b[mask] - re_b[mask]) * 1000.0) ** 2)))
        pb = partial_bands[bname]
        freq_bands[bname] = {
            "wavelength_label": blbl,
            "n_valid_splits": fc_n,
            "fc_corr_r": _rnd(fc_r),
            "fc_rmse_nm": _rnd(fc_e, 2),
            "saved_corr_r": _rnd(sv_r),
            "saved_rmse_nm": _rnd(sv_e, 2),
            "afm_hysteresis_rmse_nm": round(hyst_raw, 2),
            "afm_hysteresis_floor_rmse_nm": round(hyst_raw / float(np.sqrt(2.0)), 2),
            "partial_crossfit_fc_corr_r": _rnd(pb["fc_r"]),
            "partial_crossfit_fc_rmse_nm": _rnd(pb["fc_e"], 2),
            "partial_crossfit_saved_corr_r": _rnd(pb["sv_r"]),
            "partial_crossfit_saved_rmse_nm": _rnd(pb["sv_e"], 2),
            "per_split": {s: _per_split(cross[s], bname) for s in splits},
        }

    full_b = freq_bands["full_band"]
    slope_cf_mean, _ = _mean_valid([res.get("slope_r2") for res in cross.values() if res["status"] == "ok"])
    slope_cf_by_split = {
        s: (_rnd(res["slope_r2"]) if res["status"] == "ok" else None) for s, res in cross.items()
    }
    split_status = {s: ("ok" if res["status"] == "ok" else res["reason"]) for s, res in cross.items()}

    # ---- Out-of-fold error map (left/right two-fold; each pixel scored by the model that did not train on it) ----
    err_oof_nm: Optional[np.ndarray] = None
    fc_oof_nm: Optional[np.ndarray] = None
    oof_ok = all(
        cross[s]["status"] == "ok" and cross[s]["bands"]["full_band"]["fc"]["affine"] is not None
        for s in ("left_to_right", "right_to_left")
    )
    if oof_ok:
        err_oof_nm = np.full_like(afm_t_hp, np.nan, dtype=np.float32)
        fc_oof_nm = np.full_like(afm_t_hp, np.nan, dtype=np.float32)
        for s in ("left_to_right", "right_to_left"):
            a_f, b_f = cross[s]["bands"]["full_band"]["fc"]["affine"]
            te_sel = splits[s][1]
            pred_nm = (a_f * cross[s]["fc_hp"][te_sel] + b_f) * 1000.0
            fc_oof_nm[te_sel] = pred_nm
            err_oof_nm[te_sel] = np.abs(pred_nm - afm_t_hp[te_sel] * 1000.0)

    # LEGACY partial error map (full-overlap betas; left/right affine cross-fit)
    fc_scaled_partial_nm = np.full_like(afm_t_hp, np.nan, dtype=np.float32)
    xmid_px = float(np.median(xx))
    left_m = mask & (np.arange(afm_t_hp.shape[1])[None, :] < xmid_px)
    right_m = mask & (~left_m)
    for tr_m, te_m in ((left_m, right_m), (right_m, left_m)):
        pv, gv = fc_hp_partial[tr_m], afm_t_hp[tr_m]
        ok = np.isfinite(pv) & np.isfinite(gv)
        if ok.sum() > 25 and pv[ok].std() > 1e-12:
            a_f, b_f = np.polyfit(pv[ok], gv[ok], 1)
        else:
            a_f, b_f = 1.0, 0.0
        fc_scaled_partial_nm[te_m] = (a_f * fc_hp_partial[te_m] + b_f) * 1000.0
    err_partial_nm = np.full_like(afm_t_hp, np.nan, dtype=np.float32)
    err_partial_nm[mask] = np.abs(fc_scaled_partial_nm[mask] - afm_t_hp[mask] * 1000.0)

    comp_grad = np.hypot(*np.gradient(nd.gaussian_filter(np.nan_to_num(ch["bsd_comp"].astype(np.float64)), 3.0)))
    true_slope = np.hypot(gx_t, gy_t)
    # BSD-only slope magnitude (no AFM pixels, no fitted scalars)
    raw_bsd_slope = np.hypot(ax, ay)
    u_comp = comp_grad / (float(comp_grad[mask].std()) + 1e-9)
    u_slope = raw_bsd_slope / (float(raw_bsd_slope[mask].std()) + 1e-9)
    unc_map = (0.5 * u_comp + 0.5 * u_slope).astype(np.float32)

    eb_primary = _error_budget(err_oof_nm, comp_grad, true_slope, hyst_diff_nm, unc_map, mask)
    eb_partial = _error_budget(err_partial_nm, comp_grad, true_slope, hyst_diff_nm, unc_map, mask)
    error_budget: Dict[str, Optional[float]] = dict(eb_primary)
    for k, v in eb_partial.items():
        error_budget[f"partial_crossfit_{k}"] = v
    error_budget["error_map_is_out_of_fold"] = oof_ok

    circ_note = (
        "CIRCULARITY CAVEAT: Brass alignment optimizes BSD-slope R^2 on the full overlap, so in-sample R^2 keys "
        "are upper bounds; the fully cross-fitted (slope_r2_crossfit_trace, freq-band fc/saved metrics) are the honest "
        "generalization metrics. Filters (high-pass baselines, band-pass Gaussians, FC integration) run on the full field "
        "as parameter-free preprocessing; only fitted coefficients are restricted to training halves."
        if stack.sample_id == "brass"
        else "CIRCULARITY CAVEAT: Polymer placement and drift use BSD height as reference, so BSD-vs-AFM agreement is "
        "partially coupled; see drift.independent_sem_check and the fully cross-fitted split metrics for independent verification. "
        "Filters run on the full field as parameter-free preprocessing; only fitted coefficients are split-restricted."
    )

    mid_b = freq_bands["mid_band"]
    fine_b = freq_bands["fine_band"]
    verdict = (
        f"In-sample aligned BSD-slope R^2 {_fmt(r2_nom_t, '.3f')} -> {_fmt(r2_aln_t, '.3f')} (trace; betas fit and scored on the same overlap). "
        f"Fully cross-fitted slope R^2 (betas from training halves, scored on held-out halves, mean of {len(slope_cf_by_split)} splits) = {_fmt(slope_cf_mean, '.3f')}. "
        f"Full-band cross-fitted FC r={_fmt(full_b['fc_corr_r'], '.2f')} (RMSE {_fmt(full_b['fc_rmse_nm'], '.1f')} nm) vs legacy partial "
        f"{_fmt(full_b['partial_crossfit_fc_rmse_nm'], '.1f')} nm. "
        f"Mid-band (1.0-5.0 um) cross-fitted FC r={_fmt(mid_b['fc_corr_r'], '.2f')} (RMSE {_fmt(mid_b['fc_rmse_nm'], '.1f')} nm), "
        f"saved BSD r={_fmt(mid_b['saved_corr_r'], '.2f')} ({_fmt(mid_b['saved_rmse_nm'], '.1f')} nm), against a like-for-like per-trace AFM "
        f"mid-band floor of {_fmt(mid_b['afm_hysteresis_floor_rmse_nm'], '.1f')} nm (RMS(trace-retrace)/sqrt2 through the same band filter; raw {_fmt(mid_b['afm_hysteresis_rmse_nm'], '.1f')} nm). "
        f"Fine-band (<1.0 um) cross-fitted FC r={_fmt(fine_b['fc_corr_r'], '.2f')}; legacy half-image CV (partial) spans [{_fmt(cv_min, '.2f')}, {_fmt(cv_max, '.2f')}]. "
        f"Out-of-fold BSD-only uncertainty flags {_fmt(error_budget.get('bsd_only_uncertainty_enrichment_x'), '.2f')}x higher AFM error "
        f"({_fmt(error_budget.get('bsd_only_uncertainty_top20_err_nm'), '.1f')} vs {_fmt(error_budget.get('bsd_only_uncertainty_bot20_err_nm'), '.1f')} nm)."
    )

    res = BSDAuditResult(
        sample_id=stack.sample_id,
        has_bsd=True,
        n_valid_pixels=int(mask.sum()),
        slope_r2_nominal_trace=r2_nom_t,
        slope_r2_rigid_trace=r2_rigid_t,
        slope_r2_aligned_trace=r2_aln_t,
        slope_r2_nominal_retrace=r2_nom_r,
        slope_r2_aligned_retrace=r2_aln_r,
        slope_r2_crossfit_trace=slope_cf_mean,
        slope_r2_crossfit_trace_by_split=slope_cf_by_split,
        crossfit_split_status=split_status,
        half_image_cv_r2=cv_scores,
        half_image_cv_min=cv_min,
        half_image_cv_max=cv_max,
        saved_bsd_height_corr_r=full_b["saved_corr_r"],
        saved_bsd_height_rmse_nm=full_b["saved_rmse_nm"],
        albedo_fc_height_corr_r=full_b["fc_corr_r"],
        albedo_fc_height_rmse_nm=full_b["fc_rmse_nm"],
        partial_crossfit_saved_bsd_height_corr_r=full_b["partial_crossfit_saved_corr_r"],
        partial_crossfit_saved_bsd_height_rmse_nm=full_b["partial_crossfit_saved_rmse_nm"],
        partial_crossfit_albedo_fc_height_corr_r=full_b["partial_crossfit_fc_corr_r"],
        partial_crossfit_albedo_fc_height_rmse_nm=full_b["partial_crossfit_fc_rmse_nm"],
        afm_hysteresis_rmse_nm=afm_hyst_rmse_nm,
        afm_hysteresis_floor_rmse_nm=afm_hyst_floor_nm,
        frequency_bands=freq_bands,
        error_budget=error_budget,
        circularity_note=circ_note,
        honest_verdict=verdict,
    )
    maps = {
        "fc_height_hp": fc_hp_partial,
        # legacy partial calibrated map (full-overlap betas), kept for consumers of the 3D grid
        "fc_height_nm": fc_scaled_partial_nm,
        "fc_height_nm_crossfit": fc_oof_nm if fc_oof_nm is not None else np.full_like(afm_t_hp, np.nan, dtype=np.float32),
        "saved_bsd_hp": saved_hp,
        "bsd_error_nm": err_oof_nm if err_oof_nm is not None else np.full_like(afm_t_hp, np.nan, dtype=np.float32),
        "bsd_error_nm_partial": err_partial_nm,
        "bsd_uncertainty_map": np.where(mask, unc_map, np.nan).astype(np.float32),
    }
    return res, maps
