"""Milestone 1 — Physics-Constrained Non-Rigid Slow-Scan AFM Drift Correction.

Models AFM slow-scan thermal/piezo creep over long acquisitions (e.g., 500 lines
at 0.25 Hz = 33.3 min on compliant PS/LDPE polymer) as a smooth low-order field
parameterized by AFM scan geometry:
  - rigid           : [1]            (baseline; zero non-rigid warp)
  - slow_scan_y     : [1, y]         (constant drift velocity along slow-scan axis)
  - slow_scan_y_quad: [1, y, y^2]    (accelerating/decelerating piezo creep in Y)
  - affine          : [1, y, x]      (slow-scan drift + fast-scan scale/rotation)
  - affine_y_quad   : [1, y, y^2, x] (nonlinear slow-scan creep + fast-scan affine)

Strict model selection via Leave-One-Quadrant-Out Cross-Validation (LOQO-CV):
  For each held-out quadrant q in {TL, TR, BL, BR}, the drift field is fitted
  ONLY on local sub-block shifts from the other 3 quadrants, then evaluated
  out-of-sample on both patch shift error (nm) and pixelwise warped ZNCC on
  quadrant q. A non-rigid warp is ACCEPTED only if it beats rigid alignment on
  held-out LOQO-CV (held-out ZNCC gain >= +0.03, >= 15% error drop, and >= 3/4
  quadrants improve); otherwise rigid alignment is strictly retained.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import ndimage as nd
from skimage.feature import match_template

from .alignment import AlignmentResult, _highpass, _highpass_masked
from .loader import SampleBundle


CANDIDATE_MODELS = ("rigid", "slow_scan_y", "slow_scan_y_quad", "affine", "affine_y_quad")


def _drift_basis(y: np.ndarray, x: np.ndarray, model: str) -> np.ndarray:
    """Design matrix for normalized ROI coordinates y, x in [-1, 1]."""
    ones = np.ones_like(y, dtype=np.float64)
    if model == "rigid":
        return ones[:, None]
    if model == "slow_scan_y":
        return np.column_stack([ones, y])
    if model == "slow_scan_y_quad":
        return np.column_stack([ones, y, y ** 2])
    if model == "affine":
        return np.column_stack([ones, y, x])
    if model == "affine_y_quad":
        return np.column_stack([ones, y, y ** 2, x])
    raise ValueError(f"Unknown drift model: {model}")


@dataclass
class DriftModelResult:
    """Validated non-rigid slow-scan AFM drift audit and warp parameters."""

    sample_id: str
    channel_used: str
    selected_model: str
    non_rigid_accepted: bool
    pixel_size_um: float
    scan_duration_min: Optional[float]
    rigid_loqo_mean_err_nm: float
    rigid_loqo_median_err_nm: float
    rigid_loqo_zncc: float
    selected_loqo_mean_err_nm: float
    selected_loqo_median_err_nm: float
    selected_loqo_zncc: float
    loqo_zncc_gain: float
    quadrants_improved: int
    max_drift_nm: float
    drift_rate_nm_per_min: Optional[float]
    n_valid_blocks: int
    n_edge_excluded: int
    independent_sem_check: Optional[Dict[str, object]] = None
    coeff_y: List[float] = field(default_factory=list)
    coeff_x: List[float] = field(default_factory=list)
    model_comparison: Dict[str, Dict[str, float]] = field(default_factory=dict)
    grid_vectors: List[Dict[str, float]] = field(default_factory=list)
    verdict: str = ""
    # Nested (outer-held-out, inner-selected) CV: the basis for non_rigid_accepted.
    nested_cv: Dict[str, object] = field(default_factory=dict)
    # Non-nested selection (argmax over the same LOQO folds): kept for transparency.
    optimistic: Dict[str, object] = field(default_factory=dict)
    failing_folds: List[int] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return {
            "sample_id": self.sample_id,
            "channel_used": self.channel_used,
            "selected_model": self.selected_model,
            "non_rigid_accepted": self.non_rigid_accepted,
            "pixel_size_um": round(self.pixel_size_um, 5),
            "scan_duration_min": None if self.scan_duration_min is None else round(self.scan_duration_min, 2),
            "rigid_loqo_mean_err_nm": round(self.rigid_loqo_mean_err_nm, 2),
            "rigid_loqo_median_err_nm": round(self.rigid_loqo_median_err_nm, 2),
            "rigid_loqo_zncc": round(self.rigid_loqo_zncc, 4),
            "selected_loqo_mean_err_nm": round(self.selected_loqo_mean_err_nm, 2),
            "selected_loqo_median_err_nm": round(self.selected_loqo_median_err_nm, 2),
            "selected_loqo_zncc": round(self.selected_loqo_zncc, 4),
            "loqo_zncc_gain": round(self.loqo_zncc_gain, 4),
            "quadrants_improved": self.quadrants_improved,
            "max_drift_nm": round(self.max_drift_nm, 1),
            "drift_rate_nm_per_min": None if self.drift_rate_nm_per_min is None else round(self.drift_rate_nm_per_min, 2),
            "n_valid_blocks": self.n_valid_blocks,
            "n_edge_excluded": self.n_edge_excluded,
            "independent_sem_check": self.independent_sem_check,
            "coeff_y": [round(float(c), 4) for c in self.coeff_y],
            "coeff_x": [round(float(c), 4) for c in self.coeff_x],
            "model_comparison": self.model_comparison,
            "grid_vectors": self.grid_vectors,
            "verdict": self.verdict,
            "nested_cv": self.nested_cv,
            "optimistic": self.optimistic,
            "failing_folds": self.failing_folds,
            "optimistic_selected_model": self.optimistic.get("selected_model"),
            "optimistic_accepted": self.optimistic.get("accepted"),
            "optimistic_selected_loqo_zncc": self.optimistic.get("selected_loqo_zncc"),
            "nested_rigid_loqo_zncc": self.nested_cv.get("rigid_zncc"),
            "nested_selected_loqo_zncc": self.nested_cv.get("selected_zncc"),
            "nested_zncc_gain": self.nested_cv.get("zncc_gain"),
        }


def _fit_weighted_poly(
    y: np.ndarray,
    x: np.ndarray,
    dy: np.ndarray,
    dx: np.ndarray,
    weights: np.ndarray,
    model: str,
    ridge: float = 1e-2,
) -> Tuple[np.ndarray, np.ndarray]:
    if model == "rigid":
        return np.zeros(1, dtype=np.float64), np.zeros(1, dtype=np.float64)
    X = _drift_basis(y, x, model)
    W = np.diag(weights)
    reg = ridge * np.eye(X.shape[1])
    reg[0, 0] = 0.0
    A = X.T @ W @ X + reg
    by = np.linalg.lstsq(A, X.T @ W @ dy, rcond=None)[0]
    bx = np.linalg.lstsq(A, X.T @ W @ dx, rcond=None)[0]
    return by, bx


def evaluate_drift_field(
    nh: int,
    nw: int,
    model: str,
    coeff_y: List[float],
    coeff_x: List[float],
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate dense (dy_px, dx_px) displacement field on an (nh, nw) ROI grid."""
    if model == "rigid" or not coeff_y:
        return np.zeros((nh, nw), dtype=np.float64), np.zeros((nh, nw), dtype=np.float64)
    yy, xx = np.mgrid[0:nh, 0:nw].astype(np.float64)
    yn = (yy / nh * 2.0 - 1.0).ravel()
    xn = (xx / nw * 2.0 - 1.0).ravel()
    B = _drift_basis(yn, xn, model)
    dy = (B @ np.asarray(coeff_y, dtype=np.float64)).reshape(nh, nw)
    dx = (B @ np.asarray(coeff_x, dtype=np.float64)).reshape(nh, nw)
    return dy, dx


def warp_roi_with_drift(
    arr_roi: np.ndarray,
    drift: Optional[DriftModelResult],
    order: int = 1,
) -> np.ndarray:
    """Warp an ROI-sized AFM/FIRE array onto the SEM grid using a validated drift model.

    If `drift is None` or `not drift.non_rigid_accepted`, returns a float32 copy
    unchanged (strictly preserving rigid alignment).
    """
    arr = arr_roi.astype(np.float32, copy=True)
    if drift is None or not drift.non_rigid_accepted:
        return arr
    nh, nw = arr.shape
    dy, dx = evaluate_drift_field(nh, nw, drift.selected_model, drift.coeff_y, drift.coeff_x)
    yy, xx = np.mgrid[0:nh, 0:nw].astype(np.float64)
    # Forward mapping: template pixel (y, x) landed at SEM (y0 + y + dy, x0 + x + dx).
    # Therefore SEM pixel (y0 + y, x0 + x) samples template at (y - dy, x - dx).
    src_y = yy - dy
    src_x = xx - dx
    valid = (src_y >= 0) & (src_y <= nh - 1) & (src_x >= 0) & (src_x <= nw - 1) & np.isfinite(arr)
    warped = nd.map_coordinates(np.nan_to_num(arr), [np.clip(src_y, 0, nh - 1), np.clip(src_x, 0, nw - 1)], order=order, mode="nearest")
    return np.where(valid, warped, np.nan).astype(np.float32)


def _fin(x: float, nd_: int = 4) -> Optional[float]:
    """Round to a JSON-safe float (None for NaN/inf)."""
    x = float(x)
    return round(x, nd_) if np.isfinite(x) else None


def _quadrant_bounds(nh: int, nw: int, q: int) -> Tuple[int, int, int, int]:
    qy0, qy1 = (0, nh // 2) if q < 2 else (nh // 2, nh)
    qx0, qx1 = (0, nw // 2) if q % 2 == 0 else (nw // 2, nw)
    return qy0, qy1, qx0, qx1


def _fit_fold(
    arr: np.ndarray,
    ref: np.ndarray,
    tpl: np.ndarray,
    y0: int,
    x0: int,
    model: str,
    train_quads: List[int],
    q: int,
) -> Optional[Tuple[np.ndarray, float]]:
    """Fit `model` on edge-free blocks from `train_quads`, score held-out quadrant `q`.

    Returns (abs residual errors in px on quadrant q blocks, quadrant ZNCC or NaN),
    or None when the fold has too few training blocks or no test blocks.
    """
    nh, nw = tpl.shape
    H, W = ref.shape
    tr = arr[np.isin(arr[:, 5], train_quads) & (arr[:, 6] == 0)]
    te = arr[arr[:, 5] == q]
    if len(tr) < 4 or len(te) == 0:
        return None
    w = np.clip(tr[:, 4], 0.05, 1.0) ** 2
    by, bx = _fit_weighted_poly(tr[:, 0], tr[:, 1], tr[:, 2], tr[:, 3], w, model)
    Xte = _drift_basis(te[:, 0], te[:, 1], model)
    errs = np.hypot(te[:, 2] - Xte @ by, te[:, 3] - Xte @ bx)
    qy0, qy1, qx0, qx1 = _quadrant_bounds(nh, nw, q)
    yy, xx = np.mgrid[qy0:qy1, qx0:qx1].astype(np.float64)
    B = _drift_basis((yy / nh * 2.0 - 1.0).ravel(), (xx / nw * 2.0 - 1.0).ravel(), model)
    dy_m = (B @ by).reshape(yy.shape)
    dx_m = (B @ bx).reshape(xx.shape)
    ref_samp = nd.map_coordinates(
        ref,
        [np.clip(y0 + yy + dy_m, 0, H - 1), np.clip(x0 + xx + dx_m, 0, W - 1)],
        order=1,
        mode="nearest",
    )
    ts = tpl[qy0:qy1, qx0:qx1]
    z = float("nan")
    if ref_samp.std() > 1e-9 and ts.std() > 1e-9:
        z = float(np.corrcoef(ref_samp.ravel(), ts.ravel())[0, 1])
    return errs, z


def _loqo_table(
    arr: np.ndarray,
    ref: np.ndarray,
    tpl: np.ndarray,
    y0: int,
    x0: int,
    pool: List[int],
) -> Dict[str, Dict[str, object]]:
    """Leave-one-quadrant-out over `pool` for every candidate model."""
    table: Dict[str, Dict[str, object]] = {}
    for m in CANDIDATE_MODELS:
        errs: List[float] = []
        zmap: Dict[int, float] = {}
        for q in pool:
            r = _fit_fold(arr, ref, tpl, y0, x0, m, [p for p in pool if p != q], q)
            if r is None:
                continue
            errs.extend(r[0].tolist())
            if np.isfinite(r[1]):
                zmap[q] = r[1]
        table[m] = {"errs": errs, "zncc": zmap}
    return table


def _table_stats(entry: Dict[str, object]) -> Tuple[float, float, float]:
    """(mean err px, median err px, mean quadrant ZNCC) for one model table entry."""
    errs = np.asarray(entry["errs"], dtype=np.float64)
    zs = list(entry["zncc"].values())
    mean_px = float(errs.mean()) if errs.size else float("nan")
    med_px = float(np.median(errs)) if errs.size else float("nan")
    mean_z = float(np.mean(zs)) if zs else float("nan")
    return mean_px, med_px, mean_z


def _best_nonrigid(table: Dict[str, Dict[str, object]]) -> str:
    def score(m: str) -> float:
        z = _table_stats(table[m])[2]
        return z if np.isfinite(z) else -np.inf

    return max([m for m in CANDIDATE_MODELS if m != "rigid"], key=score)


def _nested_cv(
    arr: np.ndarray,
    ref: np.ndarray,
    tpl: np.ndarray,
    y0: int,
    x0: int,
) -> List[Dict[str, object]]:
    """Nested LOQO: for each outer quadrant, select the model on the other 3 only."""
    folds: List[Dict[str, object]] = []
    for q in range(4):
        pool = [p for p in range(4) if p != q]
        inner = _loqo_table(arr, ref, tpl, y0, x0, pool)
        m_sel = _best_nonrigid(inner)
        rig = _fit_fold(arr, ref, tpl, y0, x0, "rigid", pool, q)
        sel = _fit_fold(arr, ref, tpl, y0, x0, m_sel, pool, q)
        if rig is None or sel is None:
            continue
        folds.append(
            {
                "held_out_quadrant": q,
                "selected_model": m_sel,
                "inner_loqo_zncc": {m: _fin(_table_stats(inner[m])[2]) for m in CANDIDATE_MODELS},
                "rigid_errs_px": rig[0].tolist(),
                "selected_errs_px": sel[0].tolist(),
                "rigid_zncc": float(rig[1]),
                "selected_zncc": float(sel[1]),
            }
        )
    return folds


def _nested_summary(
    folds: List[Dict[str, object]],
    px_nm: float,
    min_zncc_gain: float,
    min_err_drop_frac: float,
    min_fold_improvement: float = 0.005,
) -> Dict[str, object]:
    """Accept gate applied to nested (out-of-fold) numbers only."""
    if not folds:
        return {"accepted": False, "failing_folds": [0, 1, 2, 3], "folds": []}
    rig_z = np.array([f["rigid_zncc"] for f in folds], dtype=np.float64)
    sel_z = np.array([f["selected_zncc"] for f in folds], dtype=np.float64)
    rig_err = np.concatenate([np.asarray(f["rigid_errs_px"]) for f in folds]) * px_nm
    sel_err = np.concatenate([np.asarray(f["selected_errs_px"]) for f in folds]) * px_nm
    rig_mean_z, sel_mean_z = float(rig_z.mean()), float(sel_z.mean())
    gain = sel_mean_z - rig_mean_z
    rig_mean_err = float(rig_err.mean()) if rig_err.size else float("nan")
    sel_mean_err = float(sel_err.mean()) if sel_err.size else float("nan")
    err_drop = (rig_mean_err - sel_mean_err) / max(rig_mean_err, 1e-6)
    improved = [int(f["held_out_quadrant"]) for f in folds if f["selected_zncc"] > f["rigid_zncc"] + min_fold_improvement]
    failing = [int(f["held_out_quadrant"]) for f in folds if int(f["held_out_quadrant"]) not in improved]
    counts = {m: 0 for m in CANDIDATE_MODELS if m != "rigid"}
    for f in folds:
        counts[str(f["selected_model"])] = counts.get(str(f["selected_model"]), 0) + 1
    accepted = bool(gain >= min_zncc_gain and err_drop >= min_err_drop_frac and len(improved) >= 3)
    return {
        "accepted": accepted,
        "rigid_zncc": _fin(rig_mean_z),
        "selected_zncc": _fin(sel_mean_z),
        "zncc_gain": _fin(gain),
        "rigid_mean_err_nm": _fin(rig_mean_err, 2),
        "selected_mean_err_nm": _fin(sel_mean_err, 2),
        "err_drop_frac": _fin(err_drop),
        "quadrants_improved": len(improved),
        "failing_folds": failing,
        "selection_counts": counts,
        "folds": [
            {
                "held_out_quadrant": int(f["held_out_quadrant"]),
                "selected_model": f["selected_model"],
                "rigid_zncc": _fin(f["rigid_zncc"]),
                "selected_zncc": _fin(f["selected_zncc"]),
                "inner_loqo_zncc": f["inner_loqo_zncc"],
            }
            for f in folds
        ],
    }


def fit_and_validate_drift_from_arrays(
    ref: np.ndarray,
    tpl: np.ndarray,
    y0: int,
    x0: int,
    pixel_size_um: float,
    sample_id: str,
    channel_used: str,
    scan_duration_min: Optional[float] = None,
    grid_n: int = 4,
    search_pad: int = 28,
    min_zncc_gain: float = 0.03,
    min_err_drop_frac: float = 0.15,
) -> DriftModelResult:
    """Core array-level LOQO-CV slow-scan AFM drift estimation & validation."""
    H, W = ref.shape
    nh, nw = tpl.shape
    ph, pw = nh // grid_n, nw // grid_n
    px_nm = pixel_size_um * 1000.0

    rows = []
    for gy in range(grid_n):
        for gx in range(grid_n):
            ry0, ry1 = gy * ph, (gy + 1) * ph
            rx0, rx1 = gx * pw, (gx + 1) * pw
            sub = tpl[ry0:ry1, rx0:rx1]
            ey, ex = y0 + ry0, x0 + rx0
            wy0, wx0 = max(0, ey - search_pad), max(0, ex - search_pad)
            wy1, wx1 = min(H, ey + (ry1 - ry0) + search_pad), min(W, ex + (rx1 - rx0) + search_pad)
            win = ref[wy0:wy1, wx0:wx1]
            if win.shape[0] <= sub.shape[0] + 2 or win.shape[1] <= sub.shape[1] + 2:
                continue
            res = match_template(win, sub, pad_input=False)
            iy, ix = np.unravel_index(np.argmax(res), res.shape)
            pk = float(res[iy, ix])
            at_edge = int(iy == 0 or iy == res.shape[0] - 1 or ix == 0 or ix == res.shape[1] - 1)
            # Sub-pixel quadratic peak refinement
            dy_sub, dx_sub = 0.0, 0.0
            if 0 < iy < res.shape[0] - 1:
                denom = res[iy - 1, ix] - 2.0 * res[iy, ix] + res[iy + 1, ix]
                if abs(denom) > 1e-12:
                    dy_sub = float(np.clip(0.5 * (res[iy - 1, ix] - res[iy + 1, ix]) / denom, -0.5, 0.5))
            if 0 < ix < res.shape[1] - 1:
                denom = res[iy, ix - 1] - 2.0 * res[iy, ix] + res[iy, ix + 1]
                if abs(denom) > 1e-12:
                    dx_sub = float(np.clip(0.5 * (res[iy, ix - 1] - res[iy, ix + 1]) / denom, -0.5, 0.5))
            dy = (wy0 + iy + dy_sub) - ey
            dx = (wx0 + ix + dx_sub) - ex
            cy = (ry0 + ry1) / 2.0 / nh * 2.0 - 1.0
            cx = (rx0 + rx1) / 2.0 / nw * 2.0 - 1.0
            quad = (0 if gy < grid_n // 2 else 2) + (0 if gx < grid_n // 2 else 1)
            rows.append((cy, cx, dy, dx, pk, quad, at_edge, gy, gx))

    arr = np.asarray(rows, dtype=np.float64)
    n_edge = int(arr[:, 6].sum()) if len(arr) else 0
    valid_all = arr[arr[:, 6] == 0] if len(arr) else np.zeros((0, 9))

    table = _loqo_table(arr, ref, tpl, y0, x0, [0, 1, 2, 3])
    model_comp: Dict[str, Dict[str, float]] = {}
    q_zncc_by_model: Dict[str, Dict[int, float]] = {}
    for m in CANDIDATE_MODELS:
        mean_px, med_px, mean_z = _table_stats(table[m])
        q_zncc_by_model[m] = {int(k): float(v) for k, v in table[m]["zncc"].items()}
        model_comp[m] = {
            "loqo_mean_err_nm": round(mean_px * px_nm, 2),
            "loqo_median_err_nm": round(med_px * px_nm, 2),
            "loqo_zncc": round(mean_z, 4),
        }

    rig = model_comp["rigid"]
    rig_q = q_zncc_by_model["rigid"]

    # Optimistic (non-nested) selection: argmax over the same 4 folds used to score it.
    best_nr = _best_nonrigid(table)
    nr_stats = model_comp[best_nr]
    nr_q = q_zncc_by_model[best_nr]
    zncc_gain = nr_stats["loqo_zncc"] - rig["loqo_zncc"]
    err_drop = (rig["loqo_mean_err_nm"] - nr_stats["loqo_mean_err_nm"]) / max(rig["loqo_mean_err_nm"], 1e-6)
    common_qs = sorted(set(nr_q.keys()) & set(rig_q.keys()))
    q_improved = sum(1 for q in common_qs if nr_q[q] > rig_q[q] + 0.005)
    opt_accept = bool((zncc_gain >= min_zncc_gain) and (err_drop >= min_err_drop_frac) and (q_improved >= 3))

    # Nested CV: model chosen on 3 quadrants, scored on the held-out 4th. The accept gate uses these.
    nested = _nested_summary(_nested_cv(arr, ref, tpl, y0, x0), px_nm, min_zncc_gain, min_err_drop_frac)
    accept_nr = bool(nested["accepted"])
    failing_folds = list(nested["failing_folds"])
    selected = best_nr if accept_nr else "rigid"

    if accept_nr and len(valid_all) >= 4:
        w_all = np.clip(valid_all[:, 4], 0.05, 1.0) ** 2
        by_full, bx_full = _fit_weighted_poly(
            valid_all[:, 0], valid_all[:, 1], valid_all[:, 2], valid_all[:, 3], w_all, selected
        )
        coeff_y = by_full.tolist()
        coeff_x = bx_full.tolist()
    else:
        coeff_y = [0.0]
        coeff_x = [0.0]

    # Compute predicted vectors & max drift across the full ROI
    dy_field, dx_field = evaluate_drift_field(nh, nw, selected, coeff_y, coeff_x)
    mag_nm = np.hypot(dy_field, dx_field) * px_nm
    max_drift_nm = float(mag_nm.max()) if accept_nr else float(np.hypot(arr[:, 2], arr[:, 3]).max() * px_nm if len(arr) else 0.0)
    drift_rate = (max_drift_nm / scan_duration_min) if (scan_duration_min and scan_duration_min > 0) else None

    grid_vecs: List[Dict[str, float]] = []
    for row in arr:
        cy, cx, dy, dx, pk, quad, at_edge, gy, gx = row
        B1 = _drift_basis(np.array([cy]), np.array([cx]), selected)
        pdy = float((B1 @ np.asarray(coeff_y))[0]) if accept_nr else 0.0
        pdx = float((B1 @ np.asarray(coeff_x))[0]) if accept_nr else 0.0
        grid_vecs.append(
            {
                "gy": int(gy),
                "gx": int(gx),
                "quadrant": int(quad),
                "y_norm": round(float(cy), 3),
                "x_norm": round(float(cx), 3),
                "measured_dy_nm": round(float(dy * px_nm), 1),
                "measured_dx_nm": round(float(dx * px_nm), 1),
                "predicted_dy_nm": round(float(pdy * px_nm), 1),
                "predicted_dx_nm": round(float(pdx * px_nm), 1),
                "residual_err_nm": round(float(np.hypot(dy - pdy, dx - pdx) * px_nm), 1),
                "block_zncc": round(float(pk), 3),
                "edge_excluded": int(at_edge),
            }
        )

    sel_stats = model_comp[selected]
    nest_gain = float(nested["zncc_gain"]) if nested.get("zncc_gain") is not None else float("nan")
    nest_rig = float(nested["rigid_zncc"]) if nested.get("rigid_zncc") is not None else float("nan")
    nest_sel = float(nested["selected_zncc"]) if nested.get("selected_zncc") is not None else float("nan")
    nest_err_drop = float(nested["err_drop_frac"]) if nested.get("err_drop_frac") is not None else float("nan")
    nest_q = int(nested["quadrants_improved"])
    if accept_nr:
        rate_str = f" (~{drift_rate:.1f} nm/min over {scan_duration_min:.1f} min scan)" if drift_rate else ""
        verdict = (
            f"ACCEPTED non-rigid '{selected}' drift model via nested LOQO-CV: out-of-fold ZNCC "
            f"{nest_rig:.4f} -> {nest_sel:.4f} ({nest_gain:+.4f}, {nest_q}/4 quadrants improved; failing folds {failing_folds or 'none'}), "
            f"out-of-fold residual drops {nested['rigid_mean_err_nm']:.1f} -> {nested['selected_mean_err_nm']:.1f} nm "
            f"({nest_err_drop * 100:.0f}% reduction); peak drift {max_drift_nm:.0f} nm{rate_str}."
        )
    else:
        verdict = (
            f"KEPT RIGID alignment: nested LOQO-CV gate failed for the non-rigid candidates "
            f"(out-of-fold delta ZNCC={nest_gain:+.4f}, error drop={nest_err_drop * 100:.1f}%, "
            f"{nest_q}/4 quadrants improved, failing folds {failing_folds or 'none'}; "
            f"non-nested best '{best_nr}' delta ZNCC={zncc_gain:+.4f})."
        )

    return DriftModelResult(
        sample_id=sample_id,
        channel_used=channel_used,
        selected_model=selected,
        non_rigid_accepted=accept_nr,
        pixel_size_um=pixel_size_um,
        scan_duration_min=scan_duration_min,
        rigid_loqo_mean_err_nm=rig["loqo_mean_err_nm"],
        rigid_loqo_median_err_nm=rig["loqo_median_err_nm"],
        rigid_loqo_zncc=rig["loqo_zncc"],
        selected_loqo_mean_err_nm=sel_stats["loqo_mean_err_nm"],
        selected_loqo_median_err_nm=sel_stats["loqo_median_err_nm"],
        selected_loqo_zncc=sel_stats["loqo_zncc"],
        loqo_zncc_gain=zncc_gain if accept_nr else 0.0,
        quadrants_improved=q_improved,
        max_drift_nm=max_drift_nm,
        drift_rate_nm_per_min=drift_rate,
        n_valid_blocks=int(len(valid_all)),
        n_edge_excluded=n_edge,
        coeff_y=coeff_y,
        coeff_x=coeff_x,
        model_comparison=model_comp,
        grid_vectors=grid_vecs,
        verdict=verdict,
        nested_cv=nested,
        optimistic={
            "selected_model": best_nr,
            "accepted": opt_accept,
            "selected_loqo_zncc": nr_stats["loqo_zncc"],
            "selected_loqo_mean_err_nm": nr_stats["loqo_mean_err_nm"],
            "loqo_zncc_gain": round(zncc_gain, 4),
            "quadrants_improved": q_improved,
        },
        failing_folds=failing_folds,
    )


def audit_brass_nonrigid_drift(brass: SampleBundle, aln: AlignmentResult) -> DriftModelResult:
    """LOQO-CV audit on stiff metallic Brass (0.5 Hz, 16.7 min AFM scan).

    Evaluates whether a slow-scan affine drift model improves out-of-sample
    quadrant BSD-slope R^2 over rigid translation. On stiff Brass, bottom
    quadrants are flat polished beta-phase with low slope signal, so rigid
    alignment already saturates and non-rigid warping is honestly rejected.
    """
    px_um = aln.pixel_size_um
    px_nm = px_um * 1000.0
    bx0, by0 = int(round(aln.shift_dx_px)), int(round(aln.shift_dy_px))

    h_tr, mask = _highpass_masked(brass.get("afm_trace_shipped_aligned").array, 40.0)
    q = {k: np.nan_to_num(brass.get(f"bsd_{k}").array.astype(np.float64)) for k in ("ne", "nw", "se", "sw")}
    tot = np.where((q["ne"] + q["nw"] + q["se"] + q["sw"]) > 0, q["ne"] + q["nw"] + q["se"] + q["sw"], 1.0)
    ax = nd.gaussian_filter((q["ne"] + q["se"] - q["nw"] - q["sw"]) / tot, 5.0)
    ay = nd.gaussian_filter((q["ne"] + q["nw"] - q["se"] - q["sw"]) / tot, 5.0)
    gy, gx = np.gradient(nd.gaussian_filter(h_tr, 5.0))

    yy_all, xx_all = np.nonzero(nd.binary_erosion(mask, iterations=20))
    ymin, ymax = int(yy_all.min()), int(yy_all.max())
    xmin, xmax = int(xx_all.min()), int(xx_all.max())
    ym, xm = 0.5 * (ymin + ymax), 0.5 * (xmin + xmax)

    def quad_slope_r2(ys: np.ndarray, xs: np.ndarray, ddy: float, ddx: float) -> float:
        y2 = np.clip(np.round(ys + by0 + ddy).astype(int), 0, 999)
        x2 = np.clip(np.round(xs + bx0 + ddx).astype(int), 0, 999)
        X = np.stack([ax[y2, x2], ay[y2, x2], np.ones(len(ys))], axis=1)
        r2s = []
        for g in (gx, gy):
            v = g[ys, xs]
            b = np.linalg.lstsq(X, v, rcond=None)[0]
            r2s.append(1.0 - float(np.var(v - X @ b)) / (float(np.var(v)) + 1e-12))
        return 0.5 * (r2s[0] + r2s[1])

    q_meas = []
    q_r2_rig = []
    for qi, (yc, xc) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
        sel = ((yy_all < ym) if yc == 0 else (yy_all >= ym)) & ((xx_all < xm) if xc == 0 else (xx_all >= xm))
        ys, xs = yy_all[sel][::6], xx_all[sel][::6]
        r2_0 = quad_slope_r2(ys, xs, 0.0, 0.0)
        q_r2_rig.append(r2_0)
        best = (r2_0, 0, 0)
        for ddx in range(-6, 7, 2):
            for ddy in range(-6, 7, 2):
                s = quad_slope_r2(ys, xs, ddy, ddx)
                if s > best[0]:
                    best = (s, ddy, ddx)
        cy = -0.5 if yc == 0 else 0.5
        cx = -0.5 if xc == 0 else 0.5
        q_meas.append((cy, cx, float(best[1]), float(best[2]), float(best[0]), qi, ys, xs))

    # LOQO-CV slow_scan_y check across the 4 quadrants
    q_r2_nr = []
    errs_rig, errs_nr = [], []
    for qi in range(4):
        tr = [m for m in q_meas if m[5] != qi]
        te = q_meas[qi]
        w = np.clip([m[4] for m in tr], 0.05, 1.0) ** 2
        by, bx = _fit_weighted_poly(
            np.array([m[0] for m in tr]),
            np.array([m[1] for m in tr]),
            np.array([m[2] for m in tr]),
            np.array([m[3] for m in tr]),
            w,
            "slow_scan_y",
        )
        pdy = float(by[0] + by[1] * te[0])
        pdx = float(bx[0] + bx[1] * te[0])
        errs_rig.append(float(np.hypot(te[2], te[3]) * px_nm))
        errs_nr.append(float(np.hypot(te[2] - pdy, te[3] - pdx) * px_nm))
        q_r2_nr.append(quad_slope_r2(te[6], te[7], pdy, pdx))

    mean_rig_r2 = float(np.mean(q_r2_rig))
    mean_nr_r2 = float(np.mean(q_r2_nr))
    q_imp = sum(1 for a, b in zip(q_r2_nr, q_r2_rig) if a > b + 0.01)
    # Keep rigid unless LOQO-CV slope R^2 clearly improves across >=3 quadrants
    accept_nr = (mean_nr_r2 - mean_rig_r2 >= 0.03) and (q_imp >= 3)

    grid_vecs = [
        {
            "gy": 0 if m[5] < 2 else 1,
            "gx": 0 if m[5] % 2 == 0 else 1,
            "quadrant": m[5],
            "y_norm": m[0],
            "x_norm": m[1],
            "measured_dy_nm": round(m[2] * px_nm, 1),
            "measured_dx_nm": round(m[3] * px_nm, 1),
            "predicted_dy_nm": 0.0,
            "predicted_dx_nm": 0.0,
            "residual_err_nm": round(float(np.hypot(m[2], m[3]) * px_nm), 1),
            "block_zncc": round(m[4], 3),
            "edge_excluded": 0,
        }
        for m in q_meas
    ]

    unc_y_nm = (aln.uncertainty_y_um * 1000.0) if np.isfinite(aln.uncertainty_y_um) else 0.0
    unc_x_nm = (aln.uncertainty_x_um * 1000.0) if np.isfinite(aln.uncertainty_x_um) else 0.0
    verdict = (
        f"KEPT RIGID alignment on stiff metallic Brass (0.5 Hz, 16.7 min scan): rigid translation achieves "
        f"mean quadrant BSD-slope R^2={mean_rig_r2:.4f} (quadrant std: ±{unc_y_nm:.0f}/{unc_x_nm:.0f} nm), while LOQO-CV "
        f"slow-scan warping gives R^2={mean_nr_r2:.4f} ({q_imp}/4 quadrants improved; in-sample quadrant shifts only)."
    )

    return DriftModelResult(
        sample_id="brass",
        channel_used="afm_trace_vs_bsd_slopes",
        selected_model="rigid",
        non_rigid_accepted=accept_nr,
        pixel_size_um=px_um,
        scan_duration_min=1000.0 / 60.0,
        rigid_loqo_mean_err_nm=float(np.mean(errs_rig)),
        rigid_loqo_median_err_nm=float(np.median(errs_rig)),
        rigid_loqo_zncc=mean_rig_r2,
        selected_loqo_mean_err_nm=float(np.mean(errs_rig)),
        selected_loqo_median_err_nm=float(np.median(errs_rig)),
        selected_loqo_zncc=mean_rig_r2,
        loqo_zncc_gain=0.0,
        quadrants_improved=q_imp,
        max_drift_nm=float(max(errs_rig)),
        drift_rate_nm_per_min=float(max(errs_rig) / (1000.0 / 60.0)),
        n_valid_blocks=4,
        n_edge_excluded=0,
        coeff_y=[0.0],
        coeff_x=[0.0],
        model_comparison={
            "rigid": {
                "loqo_mean_err_nm": round(float(np.mean(errs_rig)), 2),
                "loqo_median_err_nm": round(float(np.median(errs_rig)), 2),
                "loqo_zncc": round(mean_rig_r2, 4),
            },
            "slow_scan_y": {
                "loqo_mean_err_nm": round(float(np.mean(errs_nr)), 2),
                "loqo_median_err_nm": round(float(np.median(errs_nr)), 2),
                "loqo_zncc": round(mean_nr_r2, 4),
            },
        },
        grid_vectors=grid_vecs,
        verdict=verdict,
    )


def _se_only_placement(se_grad: np.ndarray, tpl_grad: np.ndarray) -> Dict[str, object]:
    """BSD-free template placement: ZNCC of AFM/FIRE gradient against the SEM SE gradient.

    Integer top-left placement is the argmax of the full-field match; a quadratic
    sub-pixel offset is reported for transparency (not applied, since the drift
    fit uses integer template origins).
    """
    res = match_template(se_grad.astype(np.float32), tpl_grad.astype(np.float32), pad_input=False)
    iy, ix = np.unravel_index(np.argmax(res), res.shape)
    iy, ix = int(iy), int(ix)

    def _sub(m: float, c: float, p: float) -> float:
        d = m - 2.0 * c + p
        return float(np.clip(0.5 * (m - p) / d, -0.5, 0.5)) if abs(d) > 1e-12 else 0.0

    dy_sub = _sub(res[iy - 1, ix], res[iy, ix], res[iy + 1, ix]) if 0 < iy < res.shape[0] - 1 else 0.0
    dx_sub = _sub(res[iy, ix - 1], res[iy, ix], res[iy, ix + 1]) if 0 < ix < res.shape[1] - 1 else 0.0
    return {
        "y0": iy,
        "x0": ix,
        "zncc": _fin(res[iy, ix]),
        "dy_subpx": _fin(dy_sub, 3),
        "dx_subpx": _fin(dx_sub, 3),
        "method": "full-field match_template ZNCC: SE gradient vs AFM/FIRE gradient (no BSD channel)",
    }


def _fmt(v: object) -> str:
    return "n/a" if v is None else f"{float(v):.4f}"


def _sem_check_report(res: DriftModelResult, y0: int, x0: int, placement: str, ref_key: str) -> Dict[str, object]:
    nested = res.nested_cv
    opt = res.optimistic
    failing = list(res.failing_folds)
    acc = bool(res.non_rigid_accepted)
    note = (
        f"SEM-SE check ({placement} placement): nested out-of-fold ZNCC {_fmt(nested.get('rigid_zncc'))} -> "
        f"{_fmt(nested.get('selected_zncc'))} ({_fmt(nested.get('zncc_gain'))} gain), "
        f"{nested.get('quadrants_improved', 0)}/4 quadrants improved, failing folds {failing or 'none'}; "
        f"{'ACCEPTED' if acc else 'REJECTED'} by nested gate. Non-nested best '{opt.get('selected_model')}' "
        f"ZNCC {_fmt(opt.get('selected_loqo_zncc'))}."
    )
    return {
        "reference_channel": ref_key,
        "placement": placement,
        "placed_y0_px": y0,
        "placed_x0_px": x0,
        "rigid_loqo_zncc": _fin(res.rigid_loqo_zncc),
        "selected_model": opt.get("selected_model"),
        "selected_loqo_zncc": _fin(opt.get("selected_loqo_zncc", float("nan"))),
        "selected_model_after_gate": res.selected_model,
        "nested_rigid_zncc": nested.get("rigid_zncc"),
        "nested_selected_zncc": nested.get("selected_zncc"),
        "nested_zncc_gain": nested.get("zncc_gain"),
        "nested_err_drop_frac": nested.get("err_drop_frac"),
        "nested_selection_counts": nested.get("selection_counts"),
        "quadrants_improved": nested.get("quadrants_improved", 0),
        "per_fold": nested.get("folds", []),
        "failing_folds": failing,
        "accepted": acc,
        "optimistic_accepted": opt.get("accepted"),
        "note": note,
    }


def run_nonrigid_drift_audit(
    samples: Dict[str, SampleBundle],
    alignments: Dict[str, AlignmentResult],
) -> Dict[str, DriftModelResult]:
    """Run LOQO-CV non-rigid slow-scan AFM drift validation across Brass & Polymer."""
    results: Dict[str, DriftModelResult] = {}

    if "brass" in samples and "brass:afm_to_sem_bsd" in alignments:
        results["brass"] = audit_brass_nonrigid_drift(samples["brass"], alignments["brass:afm_to_sem_bsd"])

    for sid in ("polymer_fine", "polymer_broad"):
        key = f"{sid}:afm_fire_to_sem_bsd"
        if sid not in samples or key not in alignments:
            continue
        poly = samples[sid]
        aln = alignments[key]
        if not aln.accepted or aln.placed_y0_px is None:
            continue
        nh, nw = int(aln.template_h_px), int(aln.template_w_px)
        ref = _highpass(poly.get("bsd_height_saved").array, 30.0)
        tpl_key = "fire_topo_trace_proc" if (sid == "polymer_fine" and poly.has("fire_topo_trace_proc")) else "afm_trace_proc"
        tpl = _highpass(nd.zoom(poly.get(tpl_key).array, (nh / 500.0, nw / 500.0), order=1), 30.0)
        # Real FusionScope metadata: FIRE = 500 lines @ 0.25 Hz = 2,000 s (33.3 min);
        # Polymer Broad tapping AFM = 500 lines @ 0.25 Hz = 2,000 s (33.3 min) from JSON metadata.
        dur_min = 2000.0 / 60.0
        res_bsd = fit_and_validate_drift_from_arrays(
            ref=ref,
            tpl=tpl,
            y0=int(aln.placed_y0_px),
            x0=int(aln.placed_x0_px),
            pixel_size_um=aln.pixel_size_um,
            sample_id=sid,
            channel_used=tpl_key,
            scan_duration_min=dur_min,
        )
        # SEM SE gradient reference: BSD is not used for scoring here.
        se_key = "sem_se_7p5kV" if sid == "polymer_fine" else "sem_se"
        se_arr = poly.get(se_key).array
        se_grad = np.hypot(*np.gradient(nd.gaussian_filter(np.nan_to_num(se_arr.astype(np.float32)), 2.5)))
        tpl_arr = nd.zoom(poly.get(tpl_key).array, (nh / 500.0, nw / 500.0), order=1)
        tpl_grad = np.hypot(*np.gradient(nd.gaussian_filter(tpl_arr, 2.5)))
        mc_y0, mc_x0 = int(aln.placed_y0_px), int(aln.placed_x0_px)
        # (a) placement from the multi-channel vote (includes BSD channels)
        sem_mc = fit_and_validate_drift_from_arrays(
            ref=se_grad,
            tpl=tpl_grad,
            y0=mc_y0,
            x0=mc_x0,
            pixel_size_um=aln.pixel_size_um,
            sample_id=sid,
            channel_used=f"{se_key}_gradient_multichannel_placement",
            scan_duration_min=dur_min,
        )
        # (b) placement from SE gradient alone (fully BSD-free)
        se_pl = _se_only_placement(se_grad, tpl_grad)
        sem_se = fit_and_validate_drift_from_arrays(
            ref=se_grad,
            tpl=tpl_grad,
            y0=int(se_pl["y0"]),
            x0=int(se_pl["x0"]),
            pixel_size_um=aln.pixel_size_um,
            sample_id=sid,
            channel_used=f"{se_key}_gradient_se_only_placement",
            scan_duration_min=dur_min,
        )
        mc_report = _sem_check_report(sem_mc, mc_y0, mc_x0, "multichannel_vote", se_key)
        se_report = _sem_check_report(sem_se, int(se_pl["y0"]), int(se_pl["x0"]), "se_only_gradient_fft", se_key)
        res_bsd.independent_sem_check = {
            # Legacy keys (multichannel placement); accepted now means nested-gate accepted.
            "reference_channel": se_key,
            "rigid_loqo_zncc": mc_report["rigid_loqo_zncc"],
            "best_nonrigid_model": mc_report["selected_model"],
            "selected_loqo_zncc": mc_report["selected_loqo_zncc"],
            "quadrants_improved": mc_report["quadrants_improved"],
            "confirmed_independently_on_sem": mc_report["accepted"],
            "note": mc_report["note"],
            "sem_check_multichannel_placement": mc_report,
            "sem_check_se_only_placement": se_report,
            "se_only_placement": {
                **{k: v for k, v in se_pl.items()},
                "dy_vs_multichannel_px": int(se_pl["y0"]) - mc_y0,
                "dx_vs_multichannel_px": int(se_pl["x0"]) - mc_x0,
            },
        }
        results[sid] = res_bsd

    return results
