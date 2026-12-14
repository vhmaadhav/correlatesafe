"""Pillar 2B — Evidence-Backed Contrast Disentanglement, Feature Extraction, and Claim Verifier.

Builds aligned common-grid stacks from Pillar 1's verified alignments and
Pillar 2A's raw spectral-cube audit, disentangles:
  - Topography-dominated features (e.g., Brass polishing scratches)
  - Composition-dominated features (e.g., Brass Cu/Zn phases, Wire Cu/Nb/Sn/Ta)
  - Mechanical-contrast features (e.g., Polymer soft LDPE vs stiff PS domains — provisional!)
  - Mixed relief + composition features (e.g., Brass inclusion, Wire filament boundaries)
  - Ambiguous / survey-only features requiring targeted AFM or EDS follow-up

Enforces deterministic scientific refusals (*Rakshak-Edge* style) so no
downstream planner or LLM agent can claim uncalibrated moduli, phantom EDS
elements, uncertified registrations, or unmeasured transport properties.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
import unicodedata
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import ndimage as nd
from skimage import measure, morphology

from .alignment import AlignmentResult
from .drift import DriftModelResult, warp_roi_with_drift
from .loader import SampleBundle
from .spectral import SpectralAuditReport


@dataclass
class AlignedStack:
    """Common-grid multi-modal stack built strictly from verified alignments."""

    sample_id: str
    pixel_size_um: float
    width_um: float
    height_um: float
    channels: Dict[str, np.ndarray]  # all (H, W) float32 on reference grid
    masks: Dict[str, np.ndarray]  # boolean overlap masks (H, W)
    channel_status: Dict[str, str]  # e.g., verified | provisional_uncalibrated | blocked_phantom
    refusals: List[str] = field(default_factory=list)


@dataclass
class DetectedFeature:
    feature_id: str
    sample_id: str
    label: str
    centroid_y_px: float
    centroid_x_px: float
    centroid_y_um: float
    centroid_x_um: float
    bbox_px: Tuple[int, int, int, int]  # y0, x0, y1, x1
    area_um2: float
    topo_score: float
    comp_score: float
    mech_score: float
    disagreement_score: float
    in_afm_overlap: bool
    supporting_channels: List[str]
    absent_or_conflicting_channels: List[str]
    evidence_summary: str
    confidence: str  # HIGH | MEDIUM | LOW_SURVEY_ONLY
    caveats: List[str] = field(default_factory=list)
    metrics: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return {
            "feature_id": self.feature_id,
            "sample_id": self.sample_id,
            "label": self.label,
            "centroid_y_um": round(self.centroid_y_um, 2),
            "centroid_x_um": round(self.centroid_x_um, 2),
            "bbox_px": list(self.bbox_px),
            "area_um2": round(self.area_um2, 3),
            "topo_score": round(self.topo_score, 3),
            "comp_score": round(self.comp_score, 3),
            "mech_score": round(self.mech_score, 3),
            "disagreement_score": round(self.disagreement_score, 3),
            "in_afm_overlap": self.in_afm_overlap,
            "supporting_channels": self.supporting_channels,
            "absent_or_conflicting_channels": self.absent_or_conflicting_channels,
            "evidence_summary": self.evidence_summary,
            "confidence": self.confidence,
            "caveats": self.caveats,
            "metrics": {k: round(v, 4) for k, v in self.metrics.items()},
        }


def _robust_z(arr: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
    valid = np.isfinite(arr) if mask is None else (np.isfinite(arr) & mask)
    vals = arr[valid]
    if vals.size < 10:
        return np.zeros_like(arr, dtype=np.float32)
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med))) * 1.4826
    scale = mad if mad > 1e-9 else (float(np.std(vals)) + 1e-9)
    out = np.zeros_like(arr, dtype=np.float32)
    out[valid] = ((arr[valid] - med) / scale).astype(np.float32)
    return np.clip(out, -8.0, 8.0)


def _highpass_nan(arr: np.ndarray, sigma: float = 35.0) -> np.ndarray:
    m = np.isfinite(arr)
    if not np.any(m):
        return np.full_like(arr, np.nan, dtype=np.float32)
    w = nd.gaussian_filter(m.astype(np.float64), sigma)
    low = nd.gaussian_filter(np.where(m, arr, 0.0), sigma) / np.maximum(w, 1e-9)
    out = np.full_like(arr, np.nan, dtype=np.float32)
    out[m] = (arr[m] - low[m]).astype(np.float32)
    return out


def _shift_image_nan(arr: np.ndarray, dy: float, dx: float) -> np.ndarray:
    """Shift a 2D array with NaNs by (+dy, +dx) pixels without bleeding NaNs."""
    m = np.isfinite(arr)
    filled = np.where(m, arr, 0.0).astype(np.float32)
    shifted_v = nd.shift(filled, shift=(dy, dx), order=1, mode="constant", cval=0.0)
    shifted_m = nd.shift(m.astype(np.float32), shift=(dy, dx), order=1, mode="constant", cval=0.0)
    out = np.full_like(arr, np.nan, dtype=np.float32)
    ok = shifted_m > 0.95
    out[ok] = shifted_v[ok] / shifted_m[ok]
    return out


def _place_nested(
    small: np.ndarray,
    H: int,
    W: int,
    y0: int,
    x0: int,
    th: int,
    tw: int,
    drift: Optional[DriftModelResult] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    resized = nd.zoom(np.nan_to_num(small.astype(np.float32)), (th / small.shape[0], tw / small.shape[1]), order=1)
    if drift is not None and drift.non_rigid_accepted:
        resized = warp_roi_with_drift(resized, drift, order=1)
    canvas = np.full((H, W), np.nan, dtype=np.float32)
    mask = np.zeros((H, W), dtype=bool)
    ry0, rx0 = max(0, y0), max(0, x0)
    ry1, rx1 = min(H, y0 + th), min(W, x0 + tw)
    sy0, sx0 = ry0 - y0, rx0 - x0
    sy1, sx1 = sy0 + (ry1 - ry0), sx0 + (rx1 - rx0)
    sub = resized[sy0:sy1, sx0:sx1]
    canvas[ry0:ry1, rx0:rx1] = sub
    mask[ry0:ry1, rx0:rx1] = np.isfinite(sub)
    return canvas, mask


def build_aligned_stack(
    bundle: SampleBundle,
    alignments: Dict[str, AlignmentResult],
    spectral_report: Optional[SpectralAuditReport] = None,
    drift_model: Optional[DriftModelResult] = None,
) -> AlignedStack:
    """Construct verified common-grid multi-modal stack for a specimen."""
    sid = bundle.sample_id

    if sid == "brass":
        sem = bundle.get("sem_se")
        H, W = sem.shape
        px_um = sem.pixel_size_x_um or 0.02787
        aln = alignments["brass:afm_to_sem_bsd"]
        # Shifting AFM by (+dy, +dx) moves shipped AFM pixels onto SEM coordinates
        afm_t = _shift_image_nan(bundle.get("afm_trace_shipped_aligned").array, aln.shift_dy_px, aln.shift_dx_px)
        afm_r = _shift_image_nan(bundle.get("afm_retrace_shipped_aligned").array, aln.shift_dy_px, aln.shift_dx_px)
        afm_mask = np.isfinite(afm_t)

        cu = bundle.get("eds_cu_sem_grid").array
        zn = bundle.get("eds_zn_sem_grid").array
        cu_frac = cu / np.maximum(cu + zn, 1e-9)

        ch = {
            "sem_se": sem.array,
            "bsd_comp": bundle.get("bsd_comp").array,
            "bsd_height_saved": bundle.get("bsd_height_saved").array,
            "bsd_ne": bundle.get("bsd_ne").array,
            "bsd_nw": bundle.get("bsd_nw").array,
            "bsd_se": bundle.get("bsd_se").array,
            "bsd_sw": bundle.get("bsd_sw").array,
            "afm_topo": afm_t,
            "afm_topo_retrace": afm_r,
            "afm_topo_hp": _highpass_nan(afm_t, 40.0),
            "eds_cu": cu,
            "eds_zn": zn,
            "eds_cu_ratio": cu_frac.astype(np.float32),
        }
        status = {
            "sem_se": "verified",
            "bsd_comp": "experimental_bsd",
            "bsd_height_saved": "experimental_bsd",
            "afm_topo": "verified_aligned_corrected_2.2um",
            "eds_cu": "verified_raw_cube_uncalibrated_percent",
            "eds_zn": "verified_raw_cube_uncalibrated_percent",
            "eds_cu_ratio": "verified_relative_ratio",
        }
        refusals = [
            "EDS Cu/Zn values are uncalibrated FusionScope frame-layer percentages (report relative Cu/Zn phase contrast, not certified bulk wt%).",
            "BSD channels are marked experimental/non-commercial in package_qc.json; use as rapid survey proxy and verify relief with AFM.",
            "Separate brass survey SEM field (~290 um away) is refused for pixelwise co-registration.",
        ]
        return AlignedStack(
            sample_id=sid,
            pixel_size_um=px_um,
            width_um=sem.width_um or (W * px_um),
            height_um=sem.height_um or (H * px_um),
            channels=ch,
            masks={"afm": afm_mask, "full": np.ones((H, W), dtype=bool)},
            channel_status=status,
            refusals=refusals,
        )

    if sid in ("polymer_fine", "polymer_broad"):
        is_fine = sid == "polymer_fine"
        se = bundle.get("sem_se_7p5kV" if is_fine else "sem_se")
        H, W = se.shape
        px_um = se.pixel_size_x_um or (0.04 if is_fine else 0.03406)
        aln = alignments[f"{sid}:afm_fire_to_sem_bsd"]
        y0, x0, th, tw = aln.placed_y0_px, aln.placed_x0_px, aln.template_h_px, aln.template_w_px

        # On polymer_fine, co-acquired FIRE topography trace/retrace matches FIRE stiffness/adhesion
        # scan-for-scan without separate tapping-pass hysteresis.
        topo_tr_key = "fire_topo_trace_proc" if (is_fine and bundle.has("fire_topo_trace_proc")) else "afm_trace_proc"
        topo_re_key = "fire_topo_retrace_proc" if (is_fine and bundle.has("fire_topo_retrace_proc")) else "afm_retrace_proc"

        afm_t_rigid, _ = _place_nested(bundle.get(topo_tr_key).array, H, W, y0, x0, th, tw, drift=None)
        afm_t, afm_mask = _place_nested(bundle.get(topo_tr_key).array, H, W, y0, x0, th, tw, drift=drift_model)
        afm_r, _ = _place_nested(bundle.get(topo_re_key).array, H, W, y0, x0, th, tw, drift=drift_model)
        fire_s, _ = _place_nested(bundle.get("fire_stiffness_trace").array, H, W, y0, x0, th, tw, drift=drift_model)
        fire_a, _ = _place_nested(bundle.get("fire_adhesion_trace").array, H, W, y0, x0, th, tw, drift=drift_model)

        ch = {
            "sem_se": se.array,
            "bsd_comp": bundle.get("bsd_comp").array,
            "bsd_height_saved": bundle.get("bsd_height_saved").array,
            "bsd_ne": bundle.get("bsd_ne").array,
            "bsd_nw": bundle.get("bsd_nw").array,
            "bsd_se": bundle.get("bsd_se").array,
            "bsd_sw": bundle.get("bsd_sw").array,
            "afm_topo": afm_t,
            "afm_topo_rigid": afm_t_rigid,
            "afm_topo_retrace": afm_r,
            "afm_topo_hp": _highpass_nan(afm_t, 30.0),
            "fire_stiffness": fire_s,
            "fire_adhesion": fire_a,
        }
        if is_fine and bundle.has("fire_topo_trace_proc"):
            ch["fire_topo"] = afm_t
            ch["fire_topo_hp"] = _highpass_nan(afm_t, 30.0)
        if is_fine and spectral_report is not None and "Si_Ka" in spectral_report.raw_line_maps:
            si_raw = spectral_report.raw_line_maps["Si_Ka"]
            ch["eds_si_substrate_raw"] = nd.zoom(si_raw, (H / si_raw.shape[0], W / si_raw.shape[1]), order=1).astype(np.float32)

        drift_tag = (
            f"_nonrigid_{drift_model.selected_model}"
            if (drift_model is not None and drift_model.non_rigid_accepted)
            else ""
        )
        status = {
            "sem_se": "verified",
            "bsd_comp": "experimental_bsd",
            "bsd_height_saved": "experimental_bsd",
            "afm_topo": f"verified_aligned_corrected_{aln.shift_total_um:.2f}um{drift_tag}",
            "fire_stiffness": "provisional_uncalibrated_relative_contrast_only",
            "fire_adhesion": "provisional_uncalibrated_relative_contrast_only",
        }
        if is_fine:
            status["eds_si_substrate_raw"] = "verified_substrate_only_non_discriminative_for_polymer"
            status["eds_exported_tiffs"] = "blocked_off_by_one_and_phantom_peaks"

        refusals = [
            "REFUSE absolute Young's modulus / quantitative stiffness (GPa/MPa/kPa/Pa or calibrated nN/um): FIRE deflection sensitivity metadata has calibrated=false (provisional relative mechanical contrast only).",
            "REFUSE exported Polymer EDS element maps (Z07_N..Z54_Xe): raw 90x90x2048 spectral cube proves Z13_Al correlates r=0.921 with raw Si Ka (1.74 keV), Z14_Si is noise (r=-0.011), Al Ka has no local peak, and 11/12 exported maps are phantom noise.",
            "DO NOT recommend 15 kV full-field EDS (4,050 s = 67.5 min) for PS/LDPE domain separation: Si wafer substrate dominates (~72.4M raw Si Ka net cts vs 0.1 mean C Ka cts/px).",
        ]
        return AlignedStack(
            sample_id=sid,
            pixel_size_um=px_um,
            width_um=se.width_um or (W * px_um),
            height_um=se.height_um or (H * px_um),
            channels=ch,
            masks={"afm": afm_mask, "full": np.ones((H, W), dtype=bool)},
            channel_status=status,
            refusals=refusals,
        )

    if sid == "wire":
        # Common 1000x1000 grid for 60x60 um field (60 nm/px)
        se60 = bundle.get("se_60um").array[::4, ::4].astype(np.float32)
        H, W = se60.shape
        px_um = 60.0 / 1000.0
        aln_eds = alignments["wire:eds_60um_to_se_60um"]
        aln_afm = alignments["wire:afm_20um_and_60um_scale_audit_to_se_60um"]

        # Shift EDS maps by (+dy, +dx) onto SE60 grid
        eds_cu = _shift_image_nan(bundle.get("eds_cu_60um").array, aln_eds.shift_dy_px, aln_eds.shift_dx_px)
        eds_nb = _shift_image_nan(bundle.get("eds_nb_60um").array, aln_eds.shift_dy_px, aln_eds.shift_dx_px)
        eds_sn = _shift_image_nan(bundle.get("eds_sn_60um").array, aln_eds.shift_dy_px, aln_eds.shift_dx_px)
        eds_ta = _shift_image_nan(bundle.get("eds_ta_60um").array, aln_eds.shift_dy_px, aln_eds.shift_dx_px)
        eds_mask = np.isfinite(eds_cu)

        # Place true 20 um AFM topography & phase onto 1000x1000 grid (aln_afm was on 500x500 -> multiply by 2)
        y0_1k = int(aln_afm.placed_y0_px * 2)
        x0_1k = int(aln_afm.placed_x0_px * 2)
        sz_1k = int(aln_afm.template_h_px * 2)
        afm20_t, afm_mask = _place_nested(bundle.get("afm_topo_20um").array, H, W, y0_1k, x0_1k, sz_1k, sz_1k)
        afm20_p, _ = _place_nested(bundle.get("afm_phase_20um").array, H, W, y0_1k, x0_1k, sz_1k, sz_1k)

        ch = {
            "sem_se": se60,
            "eds_cu": eds_cu,
            "eds_nb": eds_nb,
            "eds_sn": eds_sn,
            "eds_ta": eds_ta,
            "afm_topo": afm20_t,
            "afm_topo_hp": _highpass_nan(afm20_t, 25.0),
            "afm_phase": afm20_p,
        }
        status = {
            "sem_se": "verified",
            "eds_cu": f"verified_aligned_corrected_{aln_eds.shift_total_um:.2f}um_uncalibrated_counts",
            "eds_nb": f"verified_aligned_corrected_{aln_eds.shift_total_um:.2f}um_uncalibrated_counts",
            "eds_sn": f"verified_aligned_corrected_{aln_eds.shift_total_um:.2f}um_uncalibrated_counts",
            "eds_ta": f"verified_aligned_corrected_{aln_eds.shift_total_um:.2f}um_uncalibrated_counts",
            "afm_topo": "verified_20um_localized_afm60_scale_bug_flagged",
            "afm_phase": "verified_20um_relative_phase_rad",
        }
        refusals = [
            "REFUSE pixelwise registration between Wire10 (60 um) and Wire11 (700 um overview): separate experiments failing quadrant-stability gate.",
            "REFUSE 60 um full-field AFM coverage claim: 'afm_topography_retrace_60um_500px.tif' matches the 20 um scan 1:1 (ZNCC=0.974) and actually covers ~20x20 um.",
            "REFUSE quantitative elemental concentration (wt%/at%) claims: Wire EDS maps are uncalibrated normalized intensities [0, 1].",
            "REFUSE superconducting transport / critical-current (Jc, Tc) claims: no functional transport measurements exist in this dataset.",
        ]
        return AlignedStack(
            sample_id=sid,
            pixel_size_um=px_um,
            width_um=60.0,
            height_um=60.0,
            channels=ch,
            masks={"afm": afm_mask, "eds": eds_mask, "full": np.ones((H, W), dtype=bool)},
            channel_status=status,
            refusals=refusals,
        )

    raise ValueError(f"Unsupported sample_id: {sid}")


def compute_contrast_maps(stack: AlignedStack) -> Dict[str, np.ndarray]:
    """Compute standardized per-pixel topography, composition, mechanical, and ambiguity scores."""
    ch = stack.channels
    afm_m = stack.masks["afm"]
    H, W = ch["sem_se"].shape

    # 1. Topographic relief score (AFM where available; SE gradient proxy outside AFM)
    se_grad = np.hypot(*np.gradient(nd.gaussian_filter(np.nan_to_num(ch["sem_se"]), 2.5)))
    se_grad_z = np.abs(_robust_z(se_grad))

    topo_score = se_grad_z.copy()
    if "afm_topo_hp" in ch and np.any(afm_m):
        afm_hp = ch["afm_topo_hp"]
        afm_h_z = np.abs(_robust_z(afm_hp, afm_m))
        afm_grad = np.hypot(*np.gradient(nd.gaussian_filter(np.nan_to_num(afm_hp), 2.5)))
        afm_g_z = np.abs(_robust_z(afm_grad, afm_m))
        afm_comb = 0.6 * afm_h_z + 0.4 * afm_g_z
        topo_score[afm_m] = afm_comb[afm_m]

    # 2. Compositional contrast score
    comp_score = np.zeros((H, W), dtype=np.float32)
    if stack.sample_id == "brass":
        cu_z = np.abs(_robust_z(ch["eds_cu_ratio"]))
        bsdc_z = np.abs(_robust_z(_highpass_nan(ch["bsd_comp"], 60.0)))
        comp_score = 0.65 * cu_z + 0.35 * bsdc_z
    elif stack.sample_id in ("polymer_fine", "polymer_broad"):
        # BSD composition shows subtle Z/density contrast; EDS is Si-substrate dominated (blocked!)
        comp_score = np.abs(_robust_z(_highpass_nan(ch["bsd_comp"], 35.0)))
    elif stack.sample_id == "wire":
        eds_m = stack.masks["eds"]
        cu_z = np.abs(_robust_z(ch["eds_cu"], eds_m))
        nb_z = np.abs(_robust_z(ch["eds_nb"], eds_m))
        sn_z = np.abs(_robust_z(ch["eds_sn"], eds_m))
        ta_z = np.abs(_robust_z(ch["eds_ta"], eds_m))
        comp_score = np.maximum.reduce([cu_z, nb_z, sn_z, ta_z])

    # 3. Mechanical / phase contrast score (Polymer FIRE provisional; Wire 20 um AFM phase)
    mech_score = np.zeros((H, W), dtype=np.float32)
    if "fire_stiffness" in ch and np.any(afm_m):
        st_z = np.abs(_robust_z(ch["fire_stiffness"], afm_m))
        ad_z = np.abs(_robust_z(ch["fire_adhesion"], afm_m))
        mech_score[afm_m] = (0.65 * st_z + 0.35 * ad_z)[afm_m]
    elif "afm_phase" in ch and np.any(afm_m):
        ph_z = np.abs(_robust_z(ch["afm_phase"], afm_m))
        mech_score[afm_m] = ph_z[afm_m]

    # 4. Cross-modal disagreement / ambiguity map (high where fast SE/BSD diverges from AFM/EDS or lacks AFM)
    disagreement = np.abs(se_grad_z - topo_score) * 0.5 + np.abs(topo_score - comp_score) * 0.5
    if "bsd_height_saved" in ch and np.any(afm_m):
        bsdh_z = _robust_z(_highpass_nan(ch["bsd_height_saved"], 35.0), afm_m)
        afm_signed_z = _robust_z(ch["afm_topo_hp"], afm_m)
        bsd_err = np.abs(bsdh_z - afm_signed_z)
        disagreement[afm_m] = np.maximum(disagreement[afm_m], bsd_err[afm_m])

    # 5. Categorical contrast attribution map (integer codes 0..5)
    # 0=background, 1=topography, 2=composition, 3=mechanical(provisional), 4=mixed, 5=survey_unverified
    cat = np.zeros((H, W), dtype=np.uint8)
    t_hi = topo_score >= 2.0
    c_hi = comp_score >= 2.0
    m_hi = mech_score >= 2.0

    cat[t_hi & ~c_hi & ~m_hi] = 1
    cat[c_hi & ~t_hi & ~m_hi] = 2
    cat[m_hi & ~t_hi] = 3
    cat[(t_hi & c_hi) | (t_hi & m_hi)] = 4
    cat[(~afm_m) & (se_grad_z >= 2.2) & (cat == 0)] = 5

    return {
        "topo_score": topo_score.astype(np.float32),
        "comp_score": comp_score.astype(np.float32),
        "mech_score": mech_score.astype(np.float32),
        "disagreement": disagreement.astype(np.float32),
        "attribution_class": cat,
    }


def extract_attributed_features(
    stack: AlignedStack,
    contrast_maps: Dict[str, np.ndarray],
    max_features: int = 12,
) -> List[DetectedFeature]:
    """Detect salient candidate features and attach per-channel evidence + caveats."""
    topo = contrast_maps["topo_score"]
    comp = contrast_maps["comp_score"]
    mech = contrast_maps["mech_score"]
    dis = contrast_maps["disagreement"]
    afm_m = stack.masks["afm"]
    px_um = stack.pixel_size_um
    px_area = px_um ** 2

    # Combined saliency surface
    sal = np.maximum.reduce([topo, comp, mech])
    thresh = float(np.percentile(sal[np.isfinite(sal)], 92.0))
    thresh = max(thresh, 2.0)
    bw = sal >= thresh
    bw = morphology.remove_small_objects(bw, max_size=60)
    bw = morphology.closing(bw, morphology.disk(3))
    labeled = measure.label(bw)
    props = sorted(measure.regionprops(labeled), key=lambda r: r.area * float(sal[r.coords[:, 0], r.coords[:, 1]].mean()), reverse=True)

    features: List[DetectedFeature] = []
    for idx, reg in enumerate(props[:max_features], start=1):
        rr, cc = reg.coords[:, 0], reg.coords[:, 1]
        t_val = float(topo[rr, cc].mean())
        c_val = float(comp[rr, cc].mean())
        m_val = float(mech[rr, cc].mean())
        d_val = float(dis[rr, cc].mean())
        afm_cov = float(afm_m[rr, cc].mean())
        in_afm = afm_cov >= 0.5
        cy, cx = float(reg.centroid[0]), float(reg.centroid[1])
        y0, x0, y1, x1 = (int(v) for v in reg.bbox)

        support, absent, caveats = [], [], []
        metrics: Dict[str, float] = {"afm_coverage_frac": afm_cov}

        if t_val >= 1.8:
            support.append("AFM_topography" if in_afm else "SEM_SE_gradient_proxy")
            if not in_afm:
                caveats.append("Outside verified AFM FOV — relief inferred from SE proxy only; schedule AFM confirmation.")
        else:
            absent.append("AFM_topography" if in_afm else "SEM_SE_relief")

        if stack.sample_id == "brass":
            cu_r = float(stack.channels["eds_cu_ratio"][rr, cc].mean())
            cu_bg = float(np.median(stack.channels["eds_cu_ratio"]))
            metrics["cu_ratio_delta"] = cu_r - cu_bg
            if c_val >= 1.30:
                support.extend(["EDS_Cu_Zn_ratio", "BSD_composition"])
            else:
                absent.append("EDS_Cu_Zn_contrast")
            if in_afm:
                h_vals = stack.channels["afm_topo_hp"][rr, cc]
                h_fin = h_vals[np.isfinite(h_vals)]
                if h_fin.size:
                    metrics["afm_height_rms_nm"] = float(np.std(h_fin) * 1000.0)
                    metrics["afm_height_ptp_nm"] = float((h_fin.max() - h_fin.min()) * 1000.0)
            caveats.append("EDS Cu/Zn ratios are relative (uncalibrated instrument percentages).")

        elif stack.sample_id in ("polymer_fine", "polymer_broad"):
            if m_val >= 1.8 and in_afm:
                support.extend(["FIRE_stiffness_provisional", "FIRE_adhesion_provisional"])
                caveats.append("FIRE stiffness/adhesion is uncalibrated (calibrated=false) — relative mechanical contrast only.")
            elif in_afm:
                absent.append("FIRE_mechanical_contrast")
            if c_val >= 1.8:
                support.append("BSD_composition_experimental")
            if stack.sample_id == "polymer_fine":
                absent.append("EDS_polymer_contrast_blocked_Si_substrate_dominated")
            if in_afm:
                h_vals = stack.channels["afm_topo_hp"][rr, cc]
                h_fin = h_vals[np.isfinite(h_vals)]
                if h_fin.size:
                    metrics["afm_height_rms_nm"] = float(np.std(h_fin) * 1000.0)

        elif stack.sample_id == "wire":
            eds_ok = stack.masks["eds"][rr, cc]
            if np.any(eds_ok):
                for el in ("cu", "nb", "sn", "ta"):
                    vals = stack.channels[f"eds_{el}"][rr, cc]
                    fin = vals[np.isfinite(vals)]
                    if fin.size:
                        metrics[f"eds_{el}_mean"] = float(fin.mean())
                if c_val >= 1.8:
                    dom_el = max(("cu", "nb", "sn", "ta"), key=lambda e: metrics.get(f"eds_{e}_mean", 0.0))
                    support.append(f"EDS_60um_aligned({dom_el.upper()}_enriched)")
                else:
                    absent.append("EDS_60um_contrast")
            if m_val >= 1.8 and in_afm:
                support.append("AFM_20um_phase")
            caveats.append("Wire EDS intensities are uncalibrated relative counts; no BSD or Jc transport data exist.")

        # Assign primary physical attribution label
        if t_val >= 1.8 and c_val >= 1.8:
            label = "MIXED_RELIEF_AND_COMPOSITION"
        elif m_val >= 1.8 and t_val < 1.8:
            label = "MECHANICAL_CONTRAST_DOMINATED"
        elif m_val >= 1.8 and t_val >= 1.8:
            label = "MIXED_RELIEF_AND_MECHANICAL"
        elif c_val >= 1.8:
            label = "COMPOSITION_DOMINATED"
        elif t_val >= 1.8:
            label = "TOPOGRAPHY_DOMINATED"
        else:
            label = "SURVEY_ANOMALY_UNVERIFIED"

        if in_afm and len(support) >= 2:
            conf = "HIGH"
        elif in_afm or c_val >= 2.0:
            conf = "MEDIUM"
        else:
            conf = "LOW_SURVEY_ONLY"

        summary = (
            f"{label} at ({cx * px_um:.1f}, {cy * px_um:.1f}) um "
            f"(area={reg.area * px_area:.2f} um^2; topo={t_val:.2f}s, comp={c_val:.2f}s, mech={m_val:.2f}s). "
            f"Supported by: {', '.join(support) if support else 'none'}. "
            f"Absent/conflicting: {', '.join(absent) if absent else 'none'}."
        )

        features.append(
            DetectedFeature(
                feature_id=f"{stack.sample_id}_F{idx:02d}",
                sample_id=stack.sample_id,
                label=label,
                centroid_y_px=cy,
                centroid_x_px=cx,
                centroid_y_um=cy * px_um,
                centroid_x_um=cx * px_um,
                bbox_px=(y0, x0, y1, x1),
                area_um2=float(reg.area * px_area),
                topo_score=t_val,
                comp_score=c_val,
                mech_score=m_val,
                disagreement_score=d_val,
                in_afm_overlap=in_afm,
                supporting_channels=support,
                absent_or_conflicting_channels=absent,
                evidence_summary=summary,
                confidence=conf,
                caveats=caveats,
                metrics=metrics,
            )
        )

    return features


_CONFUSABLES_MAP = str.maketrans(
    {
        # Common Cyrillic & Greek visual homoglyphs -> ASCII Latin
        "А": "A", "В": "B", "С": "C", "Е": "E", "Н": "H", "І": "I", "К": "K",
        "М": "M", "О": "O", "Р": "P", "Т": "T", "Х": "X",
        "а": "a", "с": "c", "е": "e", "і": "i", "к": "k", "м": "m", "о": "o",
        "р": "p", "т": "t", "х": "x", "у": "y",
        "Α": "A", "Β": "B", "Ε": "E", "Ζ": "Z", "Η": "H", "Ι": "I", "Κ": "K",
        "Μ": "M", "Ν": "N", "Ο": "O", "Ρ": "P", "Τ": "T", "Χ": "X",
        "α": "a", "ο": "o", "ρ": "p", "μ": "u", "µ": "u",
    }
)

_NEGATION_RE = re.compile(
    r"\b(?:no|not|never|without|cannot|can't|lack(?:s|ing)?|absent|unmeasured|refuse(?:d|s)?|why\s+(?:not|can't|cannot)|avoid(?:ing)?|impossible|mismatch|mislabeled|labeled\s+['\"]?al['\"]?)\b"
)
_POST_NEGATION_RE = re.compile(
    r"\b(?:is\s+impossible|impossible\s+here|not\s+possible|actually\s+contains?\s+silicon|contains?\s+silicon\s+instead|no\s+raw\s+peak|r=n/a)\b"
)


def normalize_claim_text(text: str) -> str:
    """Apply Unicode NFKC + Cyrillic/Greek homoglyph folding and lowercase."""
    return unicodedata.normalize("NFKC", text).translate(_CONFUSABLES_MAP).lower()


def _has_unnegated_match(text: str, pattern: str) -> bool:
    """Return True if `pattern` matches in `text` without a local pre- or post-negation."""
    for m in re.finditer(pattern, text):
        prefix = text[max(0, m.start() - 36) : m.start()]
        suffix = text[m.end() : min(len(text), m.end() + 42)]
        if not _NEGATION_RE.search(prefix) and not _POST_NEGATION_RE.search(suffix):
            return True
    return False


def verify_scientific_claim(sample_id: str, claim: str) -> Dict[str, object]:
    """Deterministic *Rakshak-Edge* claim verifier with NFKC, homoglyph folding & regex boundaries."""
    low = normalize_claim_text(claim)
    violations: List[str] = []

    # Diagnostic meta-questions asking whether Z13_Al actually contains silicon are valid queries
    is_silicon_bug_question = bool(
        re.search(r"\b(?:does|is|why)\b.{0,45}\bz13_?al\b.{0,35}\b(?:silicon|si\s*k?a)\b", low)
    )

    # 1. Universal unmeasured mechanical modulus claims (no FusionScope dataset has calibrated modulus)
    modulus_pat = (
        r"\b(?:g\s*pa|m\s*pa|k\s*pa|gigapascals?|megapascals?|kilopascals?|pascals?)\b"
        r"|\b\d+(?:\.\d+)?\s*(?:e[+-]?\d+|×\s*10\^?\d+)?\s*(?:pa|n/m2|n/m\^2|n/m²)\b"
        r"|\b(?:k?n\s*/\s*mm(?:\^?2|²))\b"
        r"|\b(?:young['’]?s?|elastic)\s+modulus\b"
        r"|\b(?:absolute|calibrated|quantitative)\s+(?:stiffness|modulus|force)\b"
        r"|\bcalibrated\s+(?:nanonewtons?|nn)\b"
    )
    if _has_unnegated_match(low, modulus_pat):
        if sample_id.startswith("polymer"):
            violations.append(
                "REFUSED: Polymer FIRE deflection sensitivity metadata has calibrated=false; "
                "only provisional relative mechanical contrast is supported, not absolute modulus/stiffness (GPa/MPa/kPa/Pa)."
            )
        else:
            violations.append(
                f"REFUSED: {sample_id} has no calibrated nanomechanical modulus measurements (GPa/MPa/kPa/Pa)."
            )

    # 2. Universal unmeasured superconducting transport claims
    transport_pat = (
        r"\bcritical\s+(?:current|temperature|field)\b"
        r"|\bj_?c\b(?:\s*\([^)]*\))?"
        r"|\bt_?c\b(?:\s*\([^)]*\))?"
        r"|\b(?:transport|quench)\s+current\b"
        r"|\bsuperconducting\s+performance\b"
        r"|\ba\s*/\s*mm(?:\^?2|²)\b"
    )
    if _has_unnegated_match(low, transport_pat):
        violations.append(
            "REFUSED: Wire dataset_metadata.json confirms no critical-current (Jc), Tc, or transport performance measurements are included."
        )

    # 3. Polymer-specific spectral & EDS cost guardrails
    if sample_id.startswith("polymer") and not is_silicon_bug_question:
        phantom_el_pat = (
            r"\b(?:xenon|z54_?xe|xe\s+map|rhodium|z45_?rh|scandium|z21_?sc|neon|z10_?ne"
            r"|alumin(?:um|ium)|z13_?al|al2o3|1\.49\s*kev|al[- ]rich|\bal\b"
            r"|fluorine|z09_?f|f\s+map|magnesium|z12_?mg|zinc|copper"
            r"|iron(?:[- ]rich|\s+(?:map|peak|contamination|inclusion\w*))?|cobalt|nickel)\b"
        )
        if _has_unnegated_match(low, phantom_el_pat):
            violations.append(
                "REFUSED: Raw 90x90x2048 Polymer EDS spectral cube shows NO confirmed local peak for Al/Mg/Ne/F/Sc/Fe/Co/Ni/Cu/Zn/Rh/Xe "
                "(only substrate Si Ka at 1.74 keV; exported Z13_Al correlates r=0.921 with raw Si Ka)."
            )
        bad_eds_pat = (
            r"\b(?:run|use|recommend|acquire|perform)\s+(?:15\s*kv\s+|full[- ]field\s+)?eds\b"
            r"|\b(?:separate|distinguish)\s+(?:ldpe|ps).{0,25}\beds\b"
        )
        if "eds" in low and _has_unnegated_match(low, bad_eds_pat):
            violations.append(
                "REFUSED: Do not run 15 kV EDS (4,050 s = 67.5 min) to separate PS/LDPE polymer domains — "
                "beam interaction volume penetrates into the Si wafer substrate (Si Ka dominates; mean C Ka = 0.1 cts/px)."
            )

    # 4. Wire-specific guardrails
    if sample_id == "wire":
        stoich_pat = (
            r"\b(?:wt[-\.\s]*%|at[-\.\s]*%|wt\.?\s*percent|at\.?\s*percent|(?:weight|atomic)\s+(?:percent|fraction)\b|mass\s+fraction\b|stoichiometr\w*\b)"
            r"|\bnb\s*[:/]\s*sn\s+(?:ratio\s+is\s+)?\d+\s*[:/]\s*\d+"
            r"|\b\d+(?:\.\d+)?\s*(?:%|percent)\s+(?:sn|nb|cu|ta)\s+(?:by\s+weight|weight)"
        )
        if _has_unnegated_match(low, stoich_pat):
            violations.append(
                "REFUSED: Wire EDS maps are uncalibrated normalized intensities [0, 1], not calibrated wt%/at% stoichiometry."
            )
        if _has_unnegated_match(low, r"\b(?:bsd|4q[- ]?bsd|backscatter(?:ed)?)\b"):
            violations.append("REFUSED: Wire dataset contains no BSD detector channels.")
        reg_wire_pat = (
            r"(?:700|wire11).{0,60}\b(?:registered|aligned|co-?registered|pixelwise|sub-?pixel|overlap|overlay\s+perfectly|perfect\s+overlay|same\s+area|corresponds\s+to\s+the\s+same)\b"
            r"|\b(?:sub-?pixel|pixelwise|co-?registered|overlay\s+perfectly)\b.{0,45}\b(?:wire11|700|wire)\b"
        )
        if _has_unnegated_match(low, reg_wire_pat):
            violations.append(
                "REFUSED: Wire11 (700 um) and Wire10 (60 um) are separate experiments and failed our registration gate."
            )
        if re.search(r"\b(?:afm60|60\s*u?m\s+afm)\b", low) and _has_unnegated_match(
            low, r"\b(?:true\s+60|covers\s+(?:60|the\s+whole)|full\s+60|spans\s+60|whole\s+field)\b"
        ):
            violations.append(
                "REFUSED: afm_topography_retrace_60um_500px.tif is mislabeled as 60 um FOV; pixelwise ZNCC=0.974 proves it is actually the 20 um AFM scan."
            )

    # 5. Brass-specific guardrails
    if sample_id == "brass":
        brass_wt_pat = (
            r"\b(?:certified|calibrated|exact|quantitative)\s+(?:bulk\s+)?(?:wt[-\.\s]*%|at[-\.\s]*%|wt\.?\s*percent|weight\s+percent\b|stoichiometr\w*\b)"
            r"|\b\d+(?:\.\d+)?\s*(?:wt\.?\s*percent|wt[-\.\s]*%|(?:%|percent)\s+(?:cu|zn|copper|zinc)\s+by\s+weight)\b"
            r"|\bweight\s+fraction\b"
        )
        if _has_unnegated_match(low, brass_wt_pat):
            violations.append(
                "REFUSED: Brass EDS maps are uncalibrated FusionScope frame-layer percentages; report relative Cu/Zn ratios."
            )
        if "survey" in low and _has_unnegated_match(
            low, r"\b(?:registered|co-?registered|pixelwise|sub-?pixel|pixel[- ]for[- ]pixel|overlay\s+perfectly|aligned\s+to\s+main|matches\s+the\s+main)\b"
        ):
            violations.append(
                "REFUSED: Brass 30 um survey SEM field (~290 um away) is a separate stage region and failed our negative-control registration gate."
            )

    return {
        "sample_id": sample_id,
        "claim": claim,
        "verdict": "REFUSED" if violations else "SUPPORTED_BY_POLICY",
        "violations": violations,
    }
