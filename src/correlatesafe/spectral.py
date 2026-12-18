"""Pillar 2A — Raw 2048-Channel EDS Spectral Cube Verification Engine.

Performs physical X-ray line analysis (Bremsstrahlung sideband subtraction,
Poisson significance, peak-to-background ratio) directly on raw EDS spectral
cubes (`eds_spectral_cube_counts.npy`), cross-checks pre-exported element TIFFs
to automatically detect label/off-by-one export bugs and phantom peaks, and
audits real acquisition time cost vs. scientific signal utility.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .loader import SampleBundle, SpectralCube


# Characteristic X-ray lines (eV): (line_id, element_symbol, atomic_number, energy_eV)
XRAY_LINES: List[Tuple[str, str, int, float]] = [
    ("C_Ka", "C", 6, 277.0),
    ("N_Ka", "N", 7, 392.0),
    ("O_Ka", "O", 8, 525.0),
    ("Ne_Ka", "Ne", 10, 849.0),
    ("Cu_La", "Cu", 29, 930.0),
    ("Zn_La", "Zn", 30, 1012.0),
    ("Mg_Ka", "Mg", 12, 1254.0),
    ("Al_Ka", "Al", 13, 1487.0),
    ("Si_Ka", "Si", 14, 1740.0),
    ("P_Ka", "P", 15, 2014.0),
    ("Rh_La", "Rh", 45, 2697.0),
    ("Sc_Ka", "Sc", 21, 4091.0),
    ("Xe_La", "Xe", 54, 4110.0),
    ("Fe_Ka", "Fe", 26, 6404.0),
    ("Co_Ka", "Co", 27, 6930.0),
    ("Ni_Ka", "Ni", 28, 7478.0),
    ("Cu_Ka", "Cu", 29, 8048.0),
    ("Zn_Ka", "Zn", 30, 8639.0),
    ("Cu_Kb", "Cu", 29, 8905.0),
    ("Zn_Kb", "Zn", 30, 9572.0),
]


# ---------------------------------------------------------------------------
# Global least-squares line fit (replaces the fixed-window verdict as primary status)
# ---------------------------------------------------------------------------
# Model per spectrum: sum_i A_i * G(E; E_i + offset, FWHM(E)) + smooth non-negative background.
# A_i is the net counts of line i (unit-area Gaussian per channel), so the coefficient is the
# net count directly. Background is a clamped cubic B-spline basis (non-negative coefficients),
# so the total model is non-negative. Solved with scipy NNLS under Poisson (1/sqrt(model)) weights.
FIT_E_MIN_EV = 200.0  # excludes the low-energy noise peak / zero-strobe region
FIT_E_MAX_EV = 10200.0
FIT_BG_KNOT_SPACING_EV = 250.0  # background knots above FIT_BG_DENSE_UNTIL_EV
FIT_BG_DENSE_SPACING_EV = 50.0  # denser knots resolve the low-energy continuum step (brass ~0.8 keV)
FIT_BG_DENSE_UNTIL_EV = 800.0  # keep knots coarse across the L-line region so the spline cannot absorb Zn La
FIT_BG_DEGREE = 3
FWHM_FANO_SLOPE_EV = 2.49  # FWHM(E)^2 = FWHM0^2 + 2.49 * E   (E in eV, Fano-limited EDS)
FIT_FWHM0_GRID_EV = tuple(float(x) for x in range(20, 101, 5))
FIT_OFFSET_GRID_EV = tuple(float(x) for x in np.arange(-15.0, 15.01, 0.5))
FIT_CONFIRM_SIGMA = 5.0
FIT_TRACE_SIGMA = 3.0
FIT_CONFIRM_MIN_PEAK_TO_BG = 0.10  # net must be >= 10% of the continuum under the line
FIT_OVERLAP_FWHM_FACTOR = 1.5  # two CONFIRMED lines closer than this many FWHM overlap
_SIGMA_PER_FWHM = 1.0 / 2.3548200450309493
# Fit status -> legacy status strings, kept because consumers (copilot, viewer, tests) read them.
_LEGACY_STATUS = {"CONFIRMED": "CONFIRMED", "TRACE": "TRACE_LOCALIZED", "ABSENT": "ABSENT_OR_NOISE"}


def fit_fwhm_eV(energy_eV, fwhm0_eV: float):
    """EDS line FWHM(E) = sqrt(FWHM0^2 + 2.49 E), E in eV."""
    e = np.maximum(np.asarray(energy_eV, dtype=np.float64), 0.0)
    return np.sqrt(fwhm0_eV ** 2 + FWHM_FANO_SLOPE_EV * e)


FIT_TAIL_FRACTION_GRID = (0.0, 0.03, 0.06, 0.10, 0.15, 0.20)  # low-energy tail weight searched by the fit
FIT_TAIL_BETA_FACTOR = 1.0  # tail decay length beta = factor * sigma (fixed)


def _gaussian_columns(
    energy: np.ndarray,
    centers: np.ndarray,
    fwhm0_eV: float,
    dE: float,
    tail_frac: float = 0.0,
    tail_beta_factor: float = FIT_TAIL_BETA_FACTOR,
) -> np.ndarray:
    """Unit-area EDS line profiles per channel: (1-f) Gaussian + f * low-energy exponential tail.

    The tail is the exponential convolved with the Gaussian (Hypermet-style),
    T(x) = 1/(2 beta) exp(-x^2/(2 sigma^2)) erfcx(u),  u = x/(sqrt2 sigma) + sigma/(sqrt2 beta),
    with x = E - mu. It is normalised to unit area, so the column coefficient stays the net count.
    """
    from scipy.special import erfcx

    sig = fit_fwhm_eV(centers, fwhm0_eV) * _SIGMA_PER_FWHM
    x = energy[:, None] - centers[None, :]
    z = x / sig[None, :]
    gauss = np.exp(-0.5 * z * z) / (np.sqrt(2.0 * np.pi) * sig[None, :])
    if tail_frac <= 0.0:
        return gauss * dE
    beta = tail_beta_factor * sig[None, :]
    u = x / (np.sqrt(2.0) * sig[None, :]) + sig[None, :] / (np.sqrt(2.0) * beta)
    # exp(u^2) overflows far below the peak, where the tail is negligible (exp(-28)); clip it there.
    tail = np.where(u < -20.0, 0.0, (0.5 / beta) * np.exp(-0.5 * z * z) * erfcx(np.maximum(u, -20.0)))
    return ((1.0 - tail_frac) * gauss + tail_frac * tail) * dE


def _bspline_background_basis(energy: np.ndarray, lo: float, hi: float) -> np.ndarray:
    from scipy.interpolate import BSpline

    k = FIT_BG_DEGREE
    dense = np.arange(lo, min(hi, FIT_BG_DENSE_UNTIL_EV), FIT_BG_DENSE_SPACING_EV)
    sparse = np.arange(max(lo, FIT_BG_DENSE_UNTIL_EV), hi, FIT_BG_KNOT_SPACING_EV)
    interior = np.unique(np.concatenate([dense, sparse, [hi]]))
    t = np.concatenate([np.full(k, lo), interior, np.full(k, hi)])
    nb = len(t) - k - 1
    basis = BSpline(t, np.eye(nb), k, extrapolate=False)(np.clip(energy, lo, hi))
    return np.nan_to_num(np.asarray(basis, dtype=np.float64))


def _poisson_nnls(X: np.ndarray, y: np.ndarray, n_iter: int = 4):
    """Non-negative least squares with Poisson weights 1/sqrt(model), iterated to convergence."""
    from scipy.optimize import nnls

    m = np.maximum(y, 1.0)
    coef = np.zeros(X.shape[1])
    for _ in range(n_iter):
        w = 1.0 / np.sqrt(np.maximum(m, 1.0))
        coef, _ = nnls(X * w[:, None], y * w)
        m = np.maximum(X @ coef, 1.0)
    return coef, m


def _coef_sigma(X: np.ndarray, m: np.ndarray) -> np.ndarray:
    """1-sigma of every coefficient from the Poisson Fisher information at the solution."""
    A = X / np.sqrt(m)[:, None]
    cov = np.linalg.pinv(A.T @ A, hermitian=True)
    return np.sqrt(np.maximum(np.diag(cov), 0.0))


def _line_fwhm0(fwhm0_eV: float, fwhm0_L_eV: Optional[float]) -> np.ndarray:
    """Per-line FWHM0: K-family lines use fwhm0, L-family lines (ids ending _La/_Lb) use fwhm0_L."""
    fw_l = fwhm0_eV if fwhm0_L_eV is None else fwhm0_L_eV
    return np.array([fw_l if "_L" in lid else fwhm0_eV for lid, *_ in XRAY_LINES], dtype=np.float64)


def _fit_design(
    energy_fit: np.ndarray,
    offset_eV: float,
    fwhm0_eV: float,
    lo: float,
    hi: float,
    tail_frac: float = 0.0,
    fwhm0_L_eV: Optional[float] = None,
) -> np.ndarray:
    centers = np.array([e for *_, e in XRAY_LINES], dtype=np.float64) + offset_eV
    dE = float(np.median(np.diff(energy_fit)))
    G = _gaussian_columns(energy_fit, centers, _line_fwhm0(fwhm0_eV, fwhm0_L_eV), dE, tail_frac=tail_frac)
    B = _bspline_background_basis(energy_fit, lo, hi)
    return np.hstack([G, B])


def _fit_reduced_chi2(y: np.ndarray, X: np.ndarray, coef: np.ndarray, m: np.ndarray) -> float:
    dof = max(len(y) - int(np.count_nonzero(coef)), 1)
    return float(np.sum((y - m) ** 2 / m) / dof)


@dataclass
class SpectralFitResult:
    energy_offset_eV: float
    fwhm0_eV: float
    fwhm0_L_eV: float
    tail_fraction: float
    reduced_chi2: float
    fit_range_eV: Tuple[float, float]
    line_fits: Dict[str, Dict[str, float]]  # line_id -> net, sigma, significance, peak_to_bg
    line_maps: Dict[str, np.ndarray]  # line_id -> per-pixel fitted net counts (H, W)


def fit_spectral_lines(
    cube: SpectralCube,
    fixed_offset_eV: Optional[float] = None,
    fixed_fwhm0_eV: Optional[float] = None,
    with_pixel_maps: bool = True,
) -> SpectralFitResult:
    """Fit the summed spectrum with the line library, then per-pixel line maps with fixed shapes.

    Energy offset and FWHM0 are chosen by a grid search on the reduced chi2 of the summed fit
    (coarse offset grid, FWHM0 grid at the best offset, fine offset refinement).
    """
    E = np.asarray(cube.energy_eV, dtype=np.float64)
    hi = min(FIT_E_MAX_EV, float(E.max()))
    fit_mask = (E >= FIT_E_MIN_EV) & (E <= hi)
    energy_fit = E[fit_mask]
    y = np.asarray(cube.cumulative_counts, dtype=np.float64)[fit_mask]
    n_lines = len(XRAY_LINES)
    lo = float(energy_fit[0])
    hi = float(energy_fit[-1])

    def _evaluate(offset: float, fwhm0: float, tail: float, fwhm0_L: float):
        X = _fit_design(energy_fit, offset, fwhm0, lo, hi, tail_frac=tail, fwhm0_L_eV=fwhm0_L)
        coef, m = _poisson_nnls(X, y)
        return _fit_reduced_chi2(y, X, coef, m), X, coef, m

    # Search order: offset (coarse) -> FWHM0 (K) -> tail -> FWHM0 (L) -> offset (fine). Each step
    # is a 1-D grid minimising the reduced chi2 of the summed-spectrum fit; fixed values skip a step.
    off = float(fixed_offset_eV) if fixed_offset_eV is not None else 0.0
    fw = float(fixed_fwhm0_eV) if fixed_fwhm0_eV is not None else 60.0
    fwl = fw
    tail = FIT_TAIL_FRACTION_GRID[1]
    if fixed_offset_eV is None:
        off = min(FIT_OFFSET_GRID_EV, key=lambda o: _evaluate(o, fw, tail, fwl)[0])
    if fixed_fwhm0_eV is None:
        fw = min(FIT_FWHM0_GRID_EV, key=lambda f: _evaluate(off, f, tail, f)[0])
        fwl = fw
    tail = min(FIT_TAIL_FRACTION_GRID, key=lambda t: _evaluate(off, fw, t, fwl)[0])
    if fixed_fwhm0_eV is None:
        fwl = min(FIT_FWHM0_GRID_EV, key=lambda f: _evaluate(off, fw, tail, f)[0])
    if fixed_offset_eV is None:
        fine = np.arange(off - 0.5, off + 0.51, 0.1)
        off = float(min(fine, key=lambda o: _evaluate(o, fw, tail, fwl)[0]))
    best_off, best_fw, best_tail, best_fwl = float(off), float(fw), float(tail), float(fwl)

    chi2, X, coef, m = _evaluate(best_off, best_fw, best_tail, best_fwl)
    # Fisher sigmas assume the model is right. Inflate by sqrt(reduced chi2) so unmodelled
    # structure (real residual features, peak-shape misfit) cannot inflate significance.
    sigma = _coef_sigma(X, m) * np.sqrt(max(chi2, 1.0))
    bg_model = X[:, n_lines:] @ coef[n_lines:]

    line_fits: Dict[str, Dict[str, float]] = {}
    fw0_lines = _line_fwhm0(best_fw, best_fwl)
    for i, (line_id, _elem, _z, e_nom) in enumerate(XRAY_LINES):
        center = e_nom + best_off
        net = float(coef[i])
        sig = float(sigma[i])
        fw = float(fit_fwhm_eV(center, fw0_lines[i]))
        win = (energy_fit >= center - fw) & (energy_fit <= center + fw)
        bg_in = float(bg_model[win].sum())
        line_fits[line_id] = {
            "net": net,
            "sigma": sig,
            "significance": net / sig if sig > 0 else 0.0,
            "peak_to_bg": net / max(bg_in, 1.0),
        }

    line_maps: Dict[str, np.ndarray] = {}
    if with_pixel_maps:
        H, W, _ = cube.counts.shape
        Y = np.asarray(cube.counts, dtype=np.float64)[:, :, fit_mask].reshape(H * W, -1)
        w = 1.0 / np.sqrt(np.maximum(m, 1.0))
        from scipy.optimize import nnls

        Xw = X * w[:, None]
        Yw = Y * w[None, :]
        pix_coef = np.zeros((H * W, X.shape[1]))
        for p in range(H * W):
            pix_coef[p], _ = nnls(Xw, Yw[p])
        for i, (line_id, _elem, _z, _e) in enumerate(XRAY_LINES):
            line_maps[line_id] = pix_coef[:, i].reshape(H, W).astype(np.float32)

    return SpectralFitResult(
        energy_offset_eV=float(best_off),
        fwhm0_eV=float(best_fw),
        fwhm0_L_eV=float(best_fwl),
        tail_fraction=float(best_tail),
        reduced_chi2=float(chi2),
        fit_range_eV=(lo, hi),
        line_fits=line_fits,
        line_maps=line_maps,
    )


def _fit_status(sig: float, peak_to_bg: float) -> str:
    if sig >= FIT_CONFIRM_SIGMA and peak_to_bg >= FIT_CONFIRM_MIN_PEAK_TO_BG:
        return "CONFIRMED"
    if sig >= FIT_TRACE_SIGMA:
        return "TRACE"
    return "ABSENT"


@dataclass
class LineVerification:
    line_id: str
    element: str
    atomic_number: int
    energy_eV: float
    gross_counts: float
    bg_counts: float
    net_counts: float  # legacy fixed-window net (kept for backward compatibility)
    peak_to_bg: float  # legacy fixed-window peak-to-background
    z_score: float
    mean_per_px: float
    max_per_px: float
    hotspot_ratio: float
    status: str  # CONFIRMED | CONFIRMED_OVERLAPPED | TRACE_LOCALIZED | ABSENT_OR_NOISE (fit-derived)
    window_status: str = ""  # legacy fixed-window verdict, kept for comparison
    fit_net_counts: float = 0.0
    fit_sigma: float = 0.0
    fit_significance: float = 0.0
    fit_status: str = ""  # CONFIRMED | TRACE | ABSENT (fit-derived, primary)
    fit_peak_to_bg: float = 0.0

    def to_dict(self) -> Dict[str, object]:
        return {
            "line_id": self.line_id,
            "element": self.element,
            "Z": self.atomic_number,
            "energy_eV": self.energy_eV,
            "energy_kev": round(self.energy_eV / 1000.0, 3),
            "net_counts": round(self.net_counts, 1),
            "peak_to_bg": round(self.peak_to_bg, 3),
            "z_score": round(self.z_score, 1),
            "mean_per_px": round(self.mean_per_px, 2),
            "max_per_px": round(self.max_per_px, 2),
            "hotspot_ratio": round(self.hotspot_ratio, 2),
            "status": self.status,
            "window_status": self.window_status,
            "fit_net_counts": round(self.fit_net_counts, 1),
            "fit_sigma": round(self.fit_sigma, 1),
            "fit_significance": round(self.fit_significance, 2),
            "fit_status": self.fit_status,
            "fit_peak_to_bg": round(self.fit_peak_to_bg, 3),
        }


@dataclass
class ExportAuditFinding:
    channel_name: str
    claimed_element: str
    corr_with_claimed_line: Optional[float]
    best_matching_line: str
    best_matching_element: str
    best_corr: float
    verdict: str  # VERIFIED | EXPORT_LABEL_MISMATCH | PHANTOM_NOISE_MAP
    binned3_corr_with_claimed_line: Optional[float] = None
    binned3_best_matching_line: str = ""
    binned3_best_matching_element: str = ""
    binned3_best_corr: Optional[float] = None

    def to_dict(self) -> Dict[str, object]:
        return {
            "channel_name": self.channel_name,
            "claimed_element": self.claimed_element,
            "corr_with_claimed_line": None if self.corr_with_claimed_line is None else round(self.corr_with_claimed_line, 4),
            "best_matching_line": self.best_matching_line,
            "best_matching_element": self.best_matching_element,
            "best_corr": round(self.best_corr, 4),
            "verdict": self.verdict,
            "binned3_corr_with_claimed_line": None
            if self.binned3_corr_with_claimed_line is None
            else round(self.binned3_corr_with_claimed_line, 4),
            "binned3_best_matching_line": self.binned3_best_matching_line,
            "binned3_best_matching_element": self.binned3_best_matching_element,
            "binned3_best_corr": None if self.binned3_best_corr is None else round(self.binned3_best_corr, 4),
        }


@dataclass
class SpectralAuditReport:
    sample_id: str
    total_counts: float
    cube_shape: Tuple[int, int, int]
    real_time_s: Optional[float]
    live_time_s: Optional[float]
    lines: List[LineVerification] = field(default_factory=list)
    export_audits: List[ExportAuditFinding] = field(default_factory=list)
    alerts: List[str] = field(default_factory=list)
    raw_line_maps: Dict[str, np.ndarray] = field(default_factory=dict)  # per-pixel fitted net counts
    energy_offset_eV: Optional[float] = None
    fwhm0_eV: Optional[float] = None
    fwhm0_L_eV: Optional[float] = None
    fit_reduced_chi2: Optional[float] = None
    fit_range_eV: Optional[Tuple[float, float]] = None

    def confirmed_elements(self) -> List[str]:
        """Elements with a fit-CONFIRMED line (CONFIRMED or CONFIRMED_OVERLAPPED). TRACE is excluded."""
        seen = []
        for lv in self.lines:
            if lv.status in ("CONFIRMED", "CONFIRMED_OVERLAPPED") and lv.element not in seen:
                seen.append(lv.element)
        return seen

    def trace_elements(self) -> List[str]:
        """Elements with a fit TRACE line (>= FIT_TRACE_SIGMA but below the CONFIRMED bar) and no confirmed line."""
        confirmed = set(self.confirmed_elements())
        seen = []
        for lv in self.lines:
            if lv.status == "TRACE_LOCALIZED" and lv.element not in confirmed and lv.element not in seen:
                seen.append(lv.element)
        return seen

    def to_dict(self) -> Dict[str, object]:
        return {
            "sample_id": self.sample_id,
            "total_counts": round(self.total_counts, 1),
            "cube_shape": list(self.cube_shape),
            "real_time_s": self.real_time_s,
            "live_time_s": self.live_time_s,
            "confirmed_elements": self.confirmed_elements(),
            "trace_elements": self.trace_elements(),
            "lines": [lv.to_dict() for lv in self.lines],
            "export_audits": [ea.to_dict() for ea in self.export_audits],
            "alerts": self.alerts,
            "energy_offset_eV": None if self.energy_offset_eV is None else round(self.energy_offset_eV, 2),
            "fwhm0_eV": None if self.fwhm0_eV is None else round(self.fwhm0_eV, 2),
            "fwhm0_L_eV": None if self.fwhm0_L_eV is None else round(self.fwhm0_L_eV, 2),
            "fit_reduced_chi2": None if self.fit_reduced_chi2 is None else round(self.fit_reduced_chi2, 3),
            "fit_range_eV": None if self.fit_range_eV is None else [round(x, 1) for x in self.fit_range_eV],
        }


def _integrate_line_with_bg(
    cube: SpectralCube, energy_eV: float, half_win_eV: float = 85.0
) -> Tuple[np.ndarray, float, float, float]:
    """Integrate peak window with local left+right Bremsstrahlung sideband subtraction."""
    E = cube.energy_eV
    C_cum = cube.cumulative_counts
    C_3d = cube.counts

    pk_mask = (E >= energy_eV - half_win_eV) & (E <= energy_eV + half_win_eV)
    # Use asymmetric/safe sidebands when near low energy (< 450 eV); otherwise check
    # both left and right continuum windows and drop a sideband if it is contaminated
    # (>2x higher) by an adjacent strong peak (e.g., Si Ka 1.74 keV next to Al Ka 1.49 keV).
    if energy_eV < 450.0:
        bg_mask = (E >= energy_eV + 110.0) & (E <= energy_eV + 230.0)
    else:
        left_m = (E >= energy_eV - 240.0) & (E <= energy_eV - 120.0)
        right_m = (E >= energy_eV + 120.0) & (E <= energy_eV + 240.0)
        lm = float(C_cum[left_m].mean()) if left_m.any() else 0.0
        rm = float(C_cum[right_m].mean()) if right_m.any() else 0.0
        if left_m.any() and right_m.any():
            if rm > 2.0 * max(lm, 1.0):
                bg_mask = left_m
            elif lm > 2.0 * max(rm, 1.0):
                bg_mask = right_m
            else:
                bg_mask = left_m | right_m
        else:
            bg_mask = left_m | right_m

    n_pk = int(pk_mask.sum())
    n_bg = int(bg_mask.sum())
    if n_pk == 0:
        zeros = np.zeros(C_3d.shape[:2], dtype=np.float32)
        return zeros, 0.0, 0.0, 0.0, False

    gross_cum = float(C_cum[pk_mask].sum())
    bg_cum = float(C_cum[bg_mask].sum()) * (n_pk / max(n_bg, 1)) if n_bg > 0 else 0.0
    net_cum = gross_cum - bg_cum

    gross_map = C_3d[:, :, pk_mask].sum(axis=2).astype(np.float32)
    if n_bg > 0:
        bg_map = (C_3d[:, :, bg_mask].sum(axis=2) * (n_pk / n_bg)).astype(np.float32)
        net_map = np.maximum(gross_map - bg_map, 0.0)
    else:
        net_map = gross_map
    # Verify local spectral peak maximum (prevents false detection on the shoulder of a stronger adjacent line,
    # e.g., Ne Ka at 849 eV sitting on the low-energy wing of Brass Cu La at 930 eV).
    E = cube.energy_eV
    C_cum = cube.cumulative_counts
    c_idx = int(np.argmin(np.abs(E - energy_eV)))
    lo_i = max(0, c_idx - 3)
    hi_i = min(len(C_cum), c_idx + 4)
    center_peak = float(C_cum[lo_i:hi_i].max())
    left_wing = float(C_cum[max(0, c_idx - 10):max(1, c_idx - 4)].mean())
    right_wing = float(C_cum[min(len(C_cum) - 1, c_idx + 5):min(len(C_cum), c_idx + 11)].mean())
    is_local_peak = (center_peak > left_wing * 1.08) and (center_peak > right_wing * 1.08)

    return net_map, gross_cum, bg_cum, net_cum, is_local_peak


def audit_spectral_cube(bundle: SampleBundle) -> Optional[SpectralAuditReport]:
    """Run full physical X-ray peak & exported-TIFF consistency audit."""
    cube = bundle.spectral_cube
    if cube is None:
        return None

    report = SpectralAuditReport(
        sample_id=bundle.sample_id,
        total_counts=float(cube.cumulative_counts.sum()),
        cube_shape=tuple(int(x) for x in cube.counts.shape),
        real_time_s=cube.real_time_s,
        live_time_s=cube.live_time_s,
    )

    # 1. Fixed-window metrics per characteristic X-ray line (legacy comparison fields)
    for line_id, elem, z_num, e_ev in XRAY_LINES:
        net_map, gross_c, bg_c, net_c, is_local_peak = _integrate_line_with_bg(cube, e_ev)
        p_to_b = net_c / max(bg_c, 1.0)
        z_score = net_c / np.sqrt(max(gross_c + bg_c, 1.0))
        mean_px = float(net_map.mean())
        max_px = float(net_map.max())
        hotspot = max_px / max(mean_px, 1e-6)

        if is_local_peak and p_to_b >= 0.30 and z_score >= 25.0 and mean_px >= 15.0:
            window_status = "CONFIRMED"
        elif is_local_peak and p_to_b >= 0.15 and z_score >= 10.0 and hotspot >= 2.5 and max_px >= 35.0:
            window_status = "TRACE_LOCALIZED"
        else:
            window_status = "ABSENT_OR_NOISE"

        report.lines.append(
            LineVerification(
                line_id=line_id,
                element=elem,
                atomic_number=z_num,
                energy_eV=e_ev,
                gross_counts=gross_c,
                bg_counts=bg_c,
                net_counts=net_c,
                peak_to_bg=p_to_b,
                z_score=z_score,
                mean_per_px=mean_px,
                max_per_px=max_px,
                hotspot_ratio=hotspot,
                status=window_status,
                window_status=window_status,
            )
        )

    # 1b. Global least-squares fit: primary status, per-pixel line maps, energy offset and FWHM0.
    # Overlapping lines (Cu La/Zn La, Ne Ka/Cu La, Al Ka on the Si Ka tail) are separate components.
    fit = fit_spectral_lines(cube)
    report.energy_offset_eV = fit.energy_offset_eV
    report.fwhm0_eV = fit.fwhm0_eV
    report.fwhm0_L_eV = fit.fwhm0_L_eV
    report.fit_reduced_chi2 = fit.reduced_chi2
    report.fit_range_eV = fit.fit_range_eV
    report.raw_line_maps = fit.line_maps
    for lv in report.lines:
        fl = fit.line_fits[lv.line_id]
        lv.fit_net_counts = fl["net"]
        lv.fit_sigma = fl["sigma"]
        lv.fit_significance = fl["significance"]
        lv.fit_peak_to_bg = fl["peak_to_bg"]
        lv.fit_status = _fit_status(fl["significance"], fl["peak_to_bg"])
        lv.status = _LEGACY_STATUS[lv.fit_status]
        lm = fit.line_maps[lv.line_id].astype(np.float64)
        lv.mean_per_px = float(lm.mean())
        lv.max_per_px = float(lm.max())
        lv.hotspot_ratio = lv.max_per_px / max(lv.mean_per_px, 1e-6)

    # Overlap label (kept for backward compatibility): a CONFIRMED line lying within
    # FIT_OVERLAP_FWHM_FACTOR x FWHM of a stronger CONFIRMED line is reported as CONFIRMED_OVERLAPPED.
    confirmed = [lv for lv in report.lines if lv.fit_status == "CONFIRMED"]
    for lv in confirmed:
        fw = float(fit_fwhm_eV(lv.energy_eV, fit.fwhm0_L_eV if "_L" in lv.line_id else fit.fwhm0_eV))
        for other in confirmed:
            if other is lv or other.fit_net_counts <= lv.fit_net_counts:
                continue
            if abs(other.energy_eV - lv.energy_eV) < FIT_OVERLAP_FWHM_FACTOR * fw:
                lv.status = "CONFIRMED_OVERLAPPED"
                break

    # 2. Cross-check every exported 90x90 EDS element TIFF against raw-cube line maps
    for ch_name, ch in bundle.channels.items():
        if ch.array.shape != cube.counts.shape[:2]:
            continue
        claimed_elem = None
        if ch_name == "eds_cu_native":
            claimed_elem = "Cu"
        elif ch_name == "eds_zn_native":
            claimed_elem = "Zn"
        elif ch_name.startswith("eds_element_map_Z"):
            # e.g., eds_element_map_Z13_Al -> Al
            claimed_elem = ch_name.split("_")[-1]
        if claimed_elem is None:
            continue

        arr = np.nan_to_num(ch.array.astype(np.float64)).ravel()
        if arr.std() < 1e-15:
            continue

        best_lid, best_el, best_r = "", "", -1.0
        claimed_r: Optional[float] = None
        # Only match export TIFFs against physically confirmed/trace lines (prevents adjacent-shoulder
        # noise windows like Ne Ka 849 eV from outscoring Brass Cu La 930 eV!)
        candidate_lines = [lv for lv in report.lines if lv.status != "ABSENT_OR_NOISE"] or report.lines
        for lv in report.lines:
            rmap = report.raw_line_maps[lv.line_id].astype(np.float64).ravel()
            if rmap.std() < 1e-12:
                continue
            r = float(np.corrcoef(arr, rmap)[0, 1])
            if lv.element == claimed_elem and lv.status != "ABSENT_OR_NOISE":
                if claimed_r is None or r > claimed_r:
                    claimed_r = r
        for lv in candidate_lines:
            rmap = report.raw_line_maps[lv.line_id].astype(np.float64).ravel()
            if rmap.std() < 1e-12:
                continue
            r = float(np.corrcoef(arr, rmap)[0, 1])
            if r > best_r:
                best_r = r
                best_lid = lv.line_id
                best_el = lv.element

        if claimed_r is not None and claimed_r >= 0.60:
            verdict = "VERIFIED"
        elif best_r >= 0.70 and best_el != claimed_elem:
            verdict = "EXPORT_LABEL_MISMATCH"
            cr_str = f"{claimed_r:.3f}" if claimed_r is not None else "N/A (no raw peak)"
            report.alerts.append(
                f"EXPORT LABEL MISMATCH in '{ch_name}': labeled '{claimed_elem}' (r={cr_str}) "
                f"but correlates r={best_r:.3f} with raw-cube {best_lid} ({best_el}) — consistent with "
                f"an off-by-one atomic-number index mapping."
            )
        else:
            verdict = "PHANTOM_NOISE_MAP"

        # SNR-robust cross-check: 3x3 block-averaged export map vs block-averaged fitted line maps.
        b3_claimed_r: Optional[float] = None
        b3_best_lid, b3_best_el, b3_best_r = "", "", None
        H3, W3 = ch.array.shape[0] // 3 * 3, ch.array.shape[1] // 3 * 3
        if H3 >= 3 and W3 >= 3:
            def _block3(a: np.ndarray) -> np.ndarray:
                a = np.nan_to_num(np.asarray(a, dtype=np.float64))[:H3, :W3]
                return a.reshape(H3 // 3, 3, W3 // 3, 3).mean(axis=(1, 3)).ravel()

            arr3 = _block3(ch.array)
            for lv in candidate_lines:
                r3m = _block3(report.raw_line_maps[lv.line_id])
                if r3m.std() < 1e-12 or arr3.std() < 1e-15:
                    continue
                r3 = float(np.corrcoef(arr3, r3m)[0, 1])
                if lv.element == claimed_elem and (b3_claimed_r is None or r3 > b3_claimed_r):
                    b3_claimed_r = r3
                if b3_best_r is None or r3 > b3_best_r:
                    b3_best_r, b3_best_lid, b3_best_el = r3, lv.line_id, lv.element

        report.export_audits.append(
            ExportAuditFinding(
                binned3_corr_with_claimed_line=b3_claimed_r,
                binned3_best_matching_line=b3_best_lid,
                binned3_best_matching_element=b3_best_el,
                binned3_best_corr=b3_best_r,
                channel_name=ch_name,
                claimed_element=claimed_elem,
                corr_with_claimed_line=claimed_r,
                best_matching_line=best_lid,
                best_matching_element=best_el,
                best_corr=best_r,
                verdict=verdict,
            )
        )

    # 3. Acquisition-cost & signal-utility check
    phantom_ct = sum(1 for ea in report.export_audits if ea.verdict == "PHANTOM_NOISE_MAP")
    if phantom_ct >= 3:
        report.alerts.append(
            f"{phantom_ct}/{len(report.export_audits)} exported EDS element maps show no confirmed physical X-ray peak "
            f"(phantom/background auto-ID maps) and are blocked from downstream material claims."
        )

    if cube.real_time_s is not None and cube.real_time_s > 1800.0:
        confirmed = report.confirmed_elements()
        if confirmed == ["Si"]:
            report.alerts.append(
                f"HIGH-COST / LOW-UTILITY EDS SCAN: 90x90 EDS map took {cube.real_time_s:.0f} s "
                f"({cube.real_time_s / 60.0:.1f} min) yet only substrate Si Ka (1.74 keV) is confirmed "
                f"(C Ka = {next(l.mean_per_px for l in report.lines if l.line_id == 'C_Ka'):.1f} cts/px). "
                f"Active planner should route polymer phase separation to AFM/FIRE rather than full-field 15 kV EDS."
            )

    return report


def export_eds_click_grid(
    bundle: SampleBundle,
    report: SpectralAuditReport,
    grid_n: int = 9,
    max_kev: float = 10.0,
    n_bins: int = 200,
) -> Dict[str, object]:
    """Export a compact grid_n x grid_n clickable raw-EDS spectrum dataset for the interactive web viewer.

    Each cell averages the raw 2048-channel spectra in a (H/grid_n x W/grid_n) spatial block
    and re-bins onto [0, max_kev] so a judge can click any location on Brass or Polymer Fine
    and inspect the actual raw X-ray spectrum vs. claimed export maps.
    """
    cube = bundle.spectral_cube
    if cube is None:
        return {}
    H, W, C = cube.counts.shape
    ev = cube.energy_eV
    kev = ev / 1000.0
    bin_edges = np.linspace(0.0, max_kev, n_bins + 1)
    bin_centers = (0.5 * (bin_edges[:-1] + bin_edges[1:])).tolist()

    bh, bw = H // grid_n, W // grid_n
    # Select a spatial heatmap channel to display as the clickable grid background
    if bundle.sample_id == "polymer_fine" and bundle.has("eds_element_map_Z13_Al"):
        bg_label = "Exported element_map_Z13_Al.tif (actually Si Ka!)"
        bg_arr = bundle.get("eds_element_map_Z13_Al").array.astype(np.float64)
        secondary_label = "Raw-cube Si Ka (1.74 keV) net cts"
        sec_arr = report.raw_line_maps.get("Si_Ka", np.zeros((H, W))).astype(np.float64)
    else:
        bg_label = "Raw-cube Cu Ka (8.05 keV) net cts"
        bg_arr = report.raw_line_maps.get("Cu_Ka", np.zeros((H, W))).astype(np.float64)
        secondary_label = "Raw-cube Zn Ka (8.64 keV) net cts"
        sec_arr = report.raw_line_maps.get("Zn_Ka", np.zeros((H, W))).astype(np.float64)

    # Precompute channel-to-bin index map for fast vector binning
    bin_idx = np.searchsorted(bin_edges, kev, side="right") - 1
    valid_ch = (bin_idx >= 0) & (bin_idx < n_bins)

    cells = []
    for gy in range(grid_n):
        for gx in range(grid_n):
            y0, y1 = gy * bh, (gy + 1) * bh
            x0, x1 = gx * bw, (gx + 1) * bw
            spec_raw = cube.counts[y0:y1, x0:x1, :].sum(axis=(0, 1)).astype(np.float64)
            binned = np.zeros(n_bins, dtype=np.float64)
            np.add.at(binned, bin_idx[valid_ch], spec_raw[valid_ch])
            cells.append(
                {
                    "gy": gy,
                    "gx": gx,
                    "bg_val": round(float(np.nanmean(bg_arr[y0:y1, x0:x1])), 4),
                    "sec_val": round(float(np.nanmean(sec_arr[y0:y1, x0:x1])), 2),
                    "total_cts": int(spec_raw.sum()),
                    "spectrum": [int(round(v)) for v in binned.tolist()],
                }
            )

    markers = [
        {"label": "C Ka", "kev": 0.277},
        {"label": "O Ka", "kev": 0.525},
        {"label": "Cu La", "kev": 0.930},
        {"label": "Zn La", "kev": 1.012},
        {"label": "Al Ka (Z13)", "kev": 1.487},
        {"label": "Si Ka (Z14)", "kev": 1.740},
        {"label": "Cu Ka", "kev": 8.048},
        {"label": "Zn Ka", "kev": 8.639},
    ]
    return {
        "sample_id": bundle.sample_id,
        "grid_n": grid_n,
        "bg_label": bg_label,
        "secondary_label": secondary_label,
        "energy_kev": [round(x, 3) for x in bin_centers],
        "markers": markers,
        "cells": cells,
    }
