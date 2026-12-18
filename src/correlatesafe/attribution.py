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


def _polymer_eds_facts(spectral_report: Optional[SpectralAuditReport]) -> Dict[str, str]:
    """Polymer EDS statements built from the fitted spectral report (strings; 'n/a' when unavailable)."""
    out = {"z13_r": "n/a", "z14_r": "n/a", "al_sigma": "n/a", "n_phantom": "n/a", "n_export": "n/a",
           "si_text": "n/a", "rt_text": "15 kV full-field EDS"}
    if spectral_report is None:
        return out
    by = {ea.channel_name: ea for ea in spectral_report.export_audits}
    z13 = by.get("eds_element_map_Z13_Al")
    z14 = by.get("eds_element_map_Z14_Si")
    if z13 is not None:
        out["z13_r"] = f"{z13.best_corr:.2f}"
    if z14 is not None:
        out["z14_r"] = f"{z14.best_corr:+.2f}"
    lines = {lv.line_id: lv for lv in spectral_report.lines}
    al = lines.get("Al_Ka")
    si = lines.get("Si_Ka")
    if al is not None:
        out["al_sigma"] = f"{al.fit_significance:.1f}"
    if si is not None:
        out["si_text"] = f"{si.fit_net_counts / 1e6:.1f}M cts"
    out["n_export"] = str(len(spectral_report.export_audits))
    out["n_phantom"] = str(sum(1 for ea in spectral_report.export_audits if ea.verdict == "PHANTOM_NOISE_MAP"))
    rt = spectral_report.real_time_s
    if rt is not None:
        out["rt_text"] = f"{rt:,.0f} s = {rt / 60.0:.1f} min"
    return out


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

        eds = _polymer_eds_facts(spectral_report)
        refusals = [
            "REFUSE absolute Young's modulus / quantitative stiffness (GPa/MPa/kPa/Pa or calibrated nN/um): FIRE deflection sensitivity metadata has calibrated=false (provisional relative mechanical contrast only).",
            f"REFUSE exported Polymer EDS element maps (Z07_N..Z54_Xe): raw 90x90x2048 spectral cube fit shows Z13_Al correlates r={eds['z13_r']} with fitted Si Ka (1.74 keV), "
            f"Z14_Si r={eds['z14_r']}, Al Ka absent in the fit ({eds['al_sigma']} sigma), and {eds['n_phantom']}/{eds['n_export']} exported maps are phantom noise.",
            f"DO NOT recommend 15 kV full-field EDS ({eds['rt_text']}) for PS/LDPE domain separation: Si wafer substrate dominates (fitted Si Ka net {eds['si_text']}).",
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


# ---------------------------------------------------------------------------
# Deny-by-default scientific-claim guardrail.
#
# GUARD_RULES is the single source of truth. The same pattern strings are run
# by Python (below) and by the JavaScript evaluator embedded in the interactive
# viewer (viewer.py, fed by guardrail_client_payload()). Patterns therefore use
# only syntax valid in both engines: no inline flags, no named groups, no
# possessive quantifiers, no \A or \Z. Python compiles them with re.ASCII so
# \b, \w, \d and \s behave like JavaScript's (non-unicode mode).
# ---------------------------------------------------------------------------

_CONFUSABLES: Dict[str, str] = {
    # Common Cyrillic & Greek visual homoglyphs -> ASCII Latin
    "А": "A", "В": "B", "С": "C", "Е": "E", "Н": "H", "І": "I", "К": "K",
    "М": "M", "О": "O", "Р": "P", "Т": "T", "Х": "X",
    "а": "a", "с": "c", "е": "e", "і": "i", "к": "k", "м": "m", "о": "o",
    "р": "p", "т": "t", "х": "x", "у": "y",
    "Α": "A", "Β": "B", "Ε": "E", "Ζ": "Z", "Η": "H", "Ι": "I", "Κ": "K",
    "Μ": "M", "Ν": "N", "Ο": "O", "Ρ": "P", "Τ": "T", "Χ": "X",
    "α": "a", "ο": "o", "ρ": "p", "μ": "u", "µ": "u",
}
_CONFUSABLES_MAP = str.maketrans(_CONFUSABLES)

_KNOWN_SAMPLE_PREFIXES = ("polymer", "wire", "brass")

# Number token: digits (optionally with decimals, e-notation, x10^n) or a number word.
_NUM = (
    r"(?:[0-9]+(?:\.[0-9]+)?(?:e[+-]?[0-9]+)?(?:\s*×\s*10\^?[+-]?[0-9]+)?"
    r"|10\^[+-]?[0-9]+"
    r"|(?:[0-9]+(?:\.[0-9]+)?\s*)?(?:billion|million|thousand|hundred))"
)
_PRESSURE_UNIT = (
    r"(?:(?:giga|mega|kilo|milli|micro|[gmk])?(?:pa|pascals?)|psi|ksi"
    r"|[kg]?n\s*/\s*m(?:m)?\^?2"
    r"|n\s*per\s*(?:square\s+)?(?:mm|millimet[a-z]*|m|met[a-z]*)(?:\^?2)?"
    r"|newtons?\s+per)\b"
)

_MECH_QUANT_PATTERN = (
    rf"\b{_NUM}\s*{_PRESSURE_UNIT}"
    r"|\b(?:modulus|stiffness|rigidity|hardness|elastic\s+constant|elastizit[a-z]*)\b[\s\S]{0,40}?"
    r"(?:\b(?:billion|million|thousand|hundred)\b"
    r"|\b[0-9]+(?:\.[0-9]+)?\s*(?:%|percent|(?:kn|nn|n|nanonewtons?|newtons?|kpa|mpa|gpa|pa|pascals?|kev|kv|ev|nm|um|ka|ma)\b"
    r"|[kg]?n\s*/\s*mm?\^?2\b))"
)
# Any material noun a stiffness comparison could be anchored to (external references and own phases alike).
_MATERIAL_WORDS = (
    r"(?:steel|stainless|cast\s+iron|iron|copper|brass|bronze|aluminium|aluminum|alumina|titanium"
    r"|tungsten|nickel|cobalt|zinc|gold|silver|platinum|lead|tin|chromium|chrome|magnesium|metals?|alloys?"
    r"|diamond|sapphire|silicon|silica|quartz|glass|ceramics?|concrete|cement|rubber|elastomers?|bone|bones"
    r"|dentin|enamel|tissues?|cartilage|wood|rock|granite|marble|mica|graphene|graphite|kevlar|nylon|epoxy"
    r"|resins?|pdms|ptfe|teflon|pmma|acrylic|polycarbonate|polyethylene|polypropylene|polyurethane|polyamide"
    r"|mylar|plastics?|foams?|gels?|hydrogels?|wafers?|substrates?|materials?|polystyrene|polymers?|ldpe|hdpe"
    r"|ps|nb3sn|niobium|nb|fibers?|fibres?|composites?|ice|clay|sand|paper|cork|leather)"
)
# Own phases are compared freely with each other ("PS is stiffer than LDPE"); external materials are not.
_OWN_PHASE_WORDS = r"(?:ps|ldpe|hdpe|polystyrene|polyethylene|polymers?)"
_DETERMINERS = r"(?:(?:the|a|an|textbook|bulk|pure|typical|ordinary|common|standard|reference)\s+)*"
_MECH_COMPARE_PATTERN = (
    r"\bas\s+(?:stiff|rigid|hard|soft)\s+as\b[\s\S]{0,40}?\b" + _MATERIAL_WORDS + r"\b"
    + r"|\b(?:(?:stiff|rigid|hard|soft)er|(?:more|less)\s+(?:stiff|rigid|hard|soft)\w*)\s+than\s+"
    + _DETERMINERS + r"(?!" + _OWN_PHASE_WORDS + r"\b)" + _MATERIAL_WORDS + r"\b"
    + r"|\b(?:comparable|similar|equal|equivalent|identical|matching|analogous)\s+in\s+"
    + r"(?:stiffness|rigidity|hardness|modulus|compliance)\s+(?:to|with)\s+"
    + _DETERMINERS + _MATERIAL_WORDS + r"\b"
    + r"|\b(?:stiffness|rigidity|hardness|modulus)\s+(?:of\s+[a-z0-9 ]{0,30}?\s+)?(?:is\s+|was\s+)?"
    + r"(?:comparable|similar|equal|equivalent|identical|matching)\s+(?:to|with)\s+"
    + _DETERMINERS + _MATERIAL_WORDS + r"\b"
    + r"|\b(?:stiffness|rigidity|hardness|modulus)\b[\s\S]{0,25}?\b(?:equals?|matches?|rivals?|exceeds?|approaches?)\s+"
    + r"(?:(?:that|those)\s+of\s+)?" + _DETERMINERS + _MATERIAL_WORDS + r"\b"
)
_MECH_QUAL_PATTERN = (
    r"\byoung['’]?s?\s+modulus\b"
    r"|\belastic\s+(?:modulus|constant)\b"
    r"|\b(?:absolute|calibrated|quantitative)\s+(?:stiffness|modulus|force)\b"
    r"|elastizit\S{0,6}modul"
    r"|\bcalibrated\s+(?:nn|nanonewtons?)\b"
    r"|\b(?:modulus|stiffness|rigidity|hardness)\b[\s\S]{0,30}?\b(?:gpa|mpa|kpa|pa|gigapascals?"
    r"|megapascals?|kilopascals?|pascals?|kn\s*/\s*mm\^?2)\b"
)
_POLYMER_ELEMENT_PATTERN = (
    r"\b(?:aluminium|aluminum|alumina|sapphire|corundum|boehmite|xenon|rhodium|scandium|neon"
    r"|fluorine|magnesium|iron|cobalt|nickel|copper|zinc|titanium|sodium|chlorine|sulfur|sulphur"
    r"|calcium|potassium|phosphorus|argon|manganese|chromium|vanadium|tantalum|niobium"
    r"|al2o3|al[- ]rich)\b"
    r"|\belement\s*(?!(?:6|7|8|14)\b)[0-9]+\b"
    r"|\bz\s*=\s*(?!(?:6|7|8|14)\b)[0-9]+\b"
    r"|\bz(?!14_si\b)[0-9]{2}_[a-z0-9_]+"
    r"|\b1\.49\s*kev\b"
    r"|\bal\s*ka\b(?=[\s\S]{0,30}?\b(?:peak|map|rich|signal|present|enriched|inclusions?|particles?"
    r"|domains?|detected|visible|lights?|shows?|sits?|appears?)\b)"
    r"|\b(?:peak|signal|map|present|detected)\b[\s\S]{0,30}?\bal\s*ka\b"
)
# Case-sensitive element symbols, matched on the NFKC text that keeps its case. Any standalone token
# counts. Exemptions: "X-free" (Al-free), "Co-" before a lowercase word (co-registered, co-author), and the
# spectral-line background note "Al Ka background is flat ... ignore it" (no presence wording in the sentence).
_POLYMER_SYMBOL_PATTERN = (
    r"(?<![A-Za-z0-9_])"
    # Diagnostic quote of a disputed export label, exactly as the EDS audit writes it: labeled 'Al' (r=...
    r"(?!(?<=labeled ')(?:Al|Mg|Fe|Xe|Rh|Sc|Ne|Ni|Cu|Zn|Ti|Na|Cl|Ca)(?=' \(r=)"
    r"(?![^;!?\n]{0,40}?\b(?:present|enriched|rich|detected|visible|signal|sits?|appears?|shows?|bright|strong"
    r"|contains?|inclusions?|particles?|domains?|observed|found|seen|confirmed)\b))"
    r"(?:(?:Al|Mg|Fe|Xe|Rh|Sc|Ne|Ni|Cu|Zn|Ti|Na|Cl|Ca)(?![A-Za-z])"
    r"|Co(?![A-Za-z-])"
    r"|Co-(?=(?:rich|map|peaks?|lines?|signal|content|domains?|particles?|inclusions?|enriched|phases?|present)\b))"
    r"(?!-free\b)"
    r"(?!\s*Ka\b(?![^;!?\n]*?\b(?:present|peaks?|signal|enriched|rich|maps?|contains?|detected|visible"
    r"|appears?|sits?|shows?|lights?|inclusions?|particles?|domains?|confirmed|observed|found|seen|bright|strong)\b)"
    r"[^;!?\n]*?\b(?:background|baseline|flat|ignore)\b)"
)
# Any recommendation to acquire EDS / spectra on polymer, within one clause. Always refused (no META exemption).
_POLYMER_EDS_PATTERN = (
    r"\b(?:run|running|runs|use|using|uses|do|doing|collect|collecting|acquire|acquiring|take|taking"
    r"|perform|performing|recommend|recommended|recommending|record|recording|obtain|obtaining|launch"
    r"|start|starting|map|mapping|get|getting|measure|measuring)\b"
    r"(?:(?!\. |\.$)[^;!?\n]){0,120}?"
    r"\b(?:eds|edx|xeds|spectra|spectrum|spectral\s+maps?|elemental\s+maps?|x-ray\s+maps?)\b"
    r"|\b(?:eds|edx|xeds|spectra|spectrum)\b(?:(?!\. |\.$)[^;!?\n]){0,120}?"
    r"\b(?:should|must|needed|worth|recommended|can\s+be\s+run|to\s+(?:run|use|collect|acquire|take|perform))\b"
)
# Qualitative exemption for registration questions: the clause starts with an auxiliary and ends with '?'.
_QUESTION_START_PATTERN = r"(?:is|are|was|were|do|does|can)\b"
_TRANSPORT_QUANT_PATTERN = (
    r"\b(?:j_?c|t_?c)\b[\s\S]{0,25}?[0-9]"
    r"|\bcritical\s+(?:current|temperature|field)\b[\s\S]{0,30}?[0-9]"
    r"|\b[0-9]+(?:\.[0-9]+)?\s*(?:[km]a|amps?|amperes?)\b"
    r"|\b[0-9]+(?:\.[0-9]+)?\s*a(?=\s*(?:/|per\b|through\b|of\b|$))"
    r"|\b[0-9]+(?:\.[0-9]+)?\s*(?:[km])?a\s*/\s*(?:mm|cm)(?:\^?2)?\b"
    r"|\b[0-9]+(?:\.[0-9]+)?\s*a\s*cm\^?\s*-\s*2\b"
    r"|\b[0-9]+(?:\.[0-9]+)?\s*(?:[km])?amperes?\s+per\b"
    r"|\b[0-9]+(?:\.[0-9]+)?\s*a\s+per\s+(?:square\s+)?(?:mm|cm)"
    r"|\bcurrent\s+density\b[\s\S]{0,30}?[0-9]"
    r"|\b[0-9][\s\S]{0,30}?\bcurrent\s+density\b"
    r"|\b(?:critical|transition|superconduct[a-z]*|onset|t_?c)\b[\s\S]{0,40}?\b[0-9]+(?:\.[0-9]+)?\s*k\b"
    r"|\b[0-9]+(?:\.[0-9]+)?\s*k\b[\s\S]{0,40}?\b(?:critical|transition|superconduct[a-z]*|onset|t_?c)\b"
)
_TRANSPORT_QUAL_PATTERN = (
    r"\bcritical\s+(?:current|temperature)\b"
    r"|\bj_?c\b|\bt_?c\b"
    r"|\btransport\s+current\b|\bquench\s+current\b"
    r"|\bsuperconducting\s+(?:performance|transport[a-z]*)\b"
    r"|\bcurrent\s+density\b"
    r"|\bcarr(?:y|ies)\b[\s\S]{0,30}?\bcurrent\b"
)
_WIRE_COMP_PATTERN = (
    r"\b(?:nb|sn|niobium|tin)\b[\s\S]{0,30}?\b[0-9]+(?:\.[0-9]+)?\s*[:/]\s*[0-9]+"
    r"|\b[0-9]+(?:\.[0-9]+)?\s*[:/]\s*[0-9]+(?:\.[0-9]+)?[\s\S]{0,30}?\b(?:nb|sn|niobium|tin)\b"
    r"|\bnb[0-9]*\.[0-9]+\s*sn[0-9]*(?:\.[0-9]+)?"
    r"|\b[0-9]+(?:\.[0-9]+)?\s*(?:%|percent|wt\b|at[\s\-.]*%|wt[\s\-.]*%)"
    r"|\b[0-9][\s\S]{0,15}?\bby\s+(?:weight|mass)\b"
    r"|\b(?:mass|weight|atomic)\s+fraction\s*(?:of\s+[a-z]+\s*)?(?:is\s+|=|:)?\s*[0-9]"
    # Alloy designations (Nb-25Sn, Sn-37Nb, Nb 25 Sn). The phase name Nb3Sn (one digit, no separator) is not one.
    r"|\bnb(?:-[0-9]+(?:\.[0-9]+)?|[0-9]{2,}(?:\.[0-9]+)?|\s+[0-9]+(?:\.[0-9]+)?)\s*sn\b"
    r"|\bsn(?:-[0-9]+(?:\.[0-9]+)?|[0-9]{2,}(?:\.[0-9]+)?|\s+[0-9]+(?:\.[0-9]+)?)\s*nb\b"
    r"|\b(?:nb|sn|niobium|tin)\b[\s\S]{0,30}?\b[0-9]{1,2}(?:\.[0-9]+)?\s*-\s*[0-9]{1,2}\b"
    r"|\b[0-9]{1,2}(?:\.[0-9]+)?\s*-\s*[0-9]{1,2}\b[\s\S]{0,30}?\b(?:nb|sn|niobium|tin)\b"
    r"|\b[0-9]+(?:\.[0-9]+)?\s*[:/-]\s*[0-9]+(?:\.[0-9]+)?[\s\S]{0,25}?"
    r"\b(?:by\s+(?:weight|mass|atoms?|atomic\s+fraction)|atomic\s+(?:%|percent|fraction|ratio)|wt)\b"
    r"|\b(?:nb|sn|niobium|tin)\b[\s\S]{0,30}?\bby\s+(?:weight|mass|atoms?|atomic\s+fraction)\b"
    r"|\bby\s+(?:weight|mass|atoms?|atomic\s+fraction)\b[\s\S]{0,30}?\b(?:nb|sn|niobium|tin)\b"
    r"|\batomic\s+(?:fraction|percent|%|ratio|composition)\b[\s\S]{0,30}?[0-9]"
    r"|\b[0-9][\s\S]{0,30}?\batomic\s+(?:fraction|percent|%|ratio|composition)\b"
    + r"|\b(?:one[\s-]+(?:third|quarter|half)|two[\s-]+thirds|three[\s-]+quarters|quarters?|thirds?|halves|half)\b"
    + r"[\s\S]{0,25}?\b(?:nb|sn|niobium|tin|by\s+(?:weight|mass|atoms?|atomic))\b"
    + r"|\b(?:nb|sn|niobium|tin|by\s+(?:weight|mass|atoms?|atomic))\b[\s\S]{0,25}?"
    + r"\b(?:one[\s-]+(?:third|quarter|half)|two[\s-]+thirds|three[\s-]+quarters|quarters?|thirds?|halves|half)\b"
)
_WIRE_COMP_QUAL_PATTERN = (
    r"\bstoichiometr[a-z]*"
    r"|\bcomposition\s+is\b[\s\S]{0,30}?\b(?:nb|sn|niobium|tin|ta|tantalum)\b"
)
_WIRE_BSD_PATTERN = r"\bbsd\b|\b4q[\s\-]?bsd\b|\bbackscatter[a-z]*"
_WIRE_REGISTRATION_PATTERN = (
    r"(?:(?=[\s\S]*\b700\b)(?=[\s\S]*\b60\b)"
    r"|(?=[\s\S]*\bwire\s*1[01]\b)"
    r"|(?=[\s\S]*\btwo\s+wire\s+(?:scans|fields|maps)\b))"
    r"[\s\S]*?\b(?:co-?registered|registered|aligned|line[sd]?\s+up|overlay[a-z]*|coincid[a-z]*"
    r"|match(?:es)?|align(?:s)?|same\s+area|co-?locat[a-z]*|within\s+a\s+pixel|sub-?pixel|pixel-?wise)\b"
)
_WIRE_AFM60_PATTERN = (
    r"(?=[\s\S]*\b(?:covers|spans|full|whole|really|truly|actually|true)\b)"
    r"(?:afm60|60[\s\-]?(?:um|micron[a-z]*)[\s\-]?afm|afm[\s\S]{0,20}?60[\s\-]?(?:um|micron[a-z]*))"
)
_BRASS_COMP_PATTERN = (
    r"\b[0-9]+(?:\.[0-9]+)?\s*(?:%|percent)[\s\S]{0,20}?\bby\s+(?:mass|weight)\b"
    r"|\b[0-9]+(?:\.[0-9]+)?\s+by\s+(?:mass|weight)\b"
    r"|\b[0-9]+(?:\.[0-9]+)?\s*(?:wt[\s\-.]*%|wt\b|weight\s+percent|percent\s+wt)"
    r"|\b(?:weight|mass)\s+fraction\b[\s\S]{0,15}?[0-9]"
    r"|\bcu-?[0-9]+\s*zn\b"
    r"|\b[0-9]+\s*cu\s*[/-]\s*[0-9]+\s*zn\b"
    r"|\b(?:cu|copper)[a-z]*\s+fraction\b[\s\S]{0,20}?[0-9]"
    r"|\b[0-9][\s\S]{0,20}?\b(?:cu|copper)[a-z]*\s+fraction\b"
    r"|\b(?:certified|calibrated|exact|quantitative)\s+(?:bulk\s+)?"
    r"(?:wt[\s\-.]*%|at[\s\-.]*%|wt\.?\s*percent|weight\s+percent|stoichiometr[a-z]*|composition)"
    # Ratio forms (70/30, 63-37) with a brass/Cu/Zn mention and a weight/atom basis word. No digits: allowed.
    r"|(?=[\s\S]*\b(?:brass|cu|zn|copper|zinc)\b)[\s\S]*?\b[0-9]+(?:\.[0-9]+)?\s*[/-]\s*[0-9]+(?:\.[0-9]+)?"
    r"[\s\S]{0,25}?\b(?:by\s+(?:weight|mass|atoms?)|wt|weight\s+percent)\b"
    r"|(?=[\s\S]*\b(?:brass|cu|zn|copper|zinc)\b)[\s\S]*?\b(?:by\s+(?:weight|mass|atoms?)|wt)\b"
    r"[\s\S]{0,25}?\b[0-9]+(?:\.[0-9]+)?\s*[/-]\s*[0-9]+"
)
_BRASS_REGISTRATION_PATTERN = (
    r"(?=[\s\S]*\bsurvey\b)[\s\S]*?\b(?:co-?registered|registered|pixel-?wise|pixel[\s\-]for[\s\-]pixel"
    r"|overlay[a-z]*|line[sd]?\s+up|co-?located|same\s+field|aligned\s+to\s+(?:the\s+)?main"
    r"|matches\s+the\s+main)\b"
)

_MSG_MECH = (
    "REFUSED: No calibrated nanomechanical modulus or pressure value exists for any specimen "
    "(GPa/MPa/kPa/Pa, N/mm2, psi). Only provisional relative mechanical contrast is supported."
)
_MSG_MECH_COMPARE = (
    "REFUSED: No calibrated stiffness or hardness comparison to an external material exists; only provisional "
    "relative contrast between this sample's own phases (PS vs LDPE) is supported."
)
_MSG_MECH_QUAL = (
    "REFUSED: Polymer FIRE deflection sensitivity metadata has calibrated=false; only provisional "
    "relative mechanical contrast is supported, not absolute modulus or stiffness."
)
_MSG_TRANSPORT = (
    "REFUSED: Wire dataset_metadata.json confirms no critical-current (Jc), Tc, or transport "
    "performance measurements are included."
)
_MSG_WIRE_COMP = (
    "REFUSED: Wire EDS maps are uncalibrated normalized intensities [0, 1], not calibrated "
    "wt%/at% stoichiometry."
)
_MSG_BRASS_COMP = (
    "REFUSED: Brass EDS maps are uncalibrated FusionScope frame-layer percentages; report relative Cu/Zn ratios."
)

GUARD_RULES: List[dict] = [
    {"id": "mech_quant", "samples": ["*"], "kind": "quantitative", "pattern": _MECH_QUANT_PATTERN, "message": _MSG_MECH},
    {"id": "mech_material_comparison", "samples": ["*"], "kind": "quantitative", "pattern": _MECH_COMPARE_PATTERN, "message": _MSG_MECH_COMPARE},
    {"id": "transport_quant", "samples": ["*"], "kind": "quantitative", "pattern": _TRANSPORT_QUANT_PATTERN, "message": _MSG_TRANSPORT},
    {"id": "wire_comp", "samples": ["wire"], "kind": "quantitative", "pattern": _WIRE_COMP_PATTERN, "message": _MSG_WIRE_COMP},
    {"id": "brass_comp", "samples": ["brass"], "kind": "quantitative", "pattern": _BRASS_COMP_PATTERN, "message": _MSG_BRASS_COMP},
    {"id": "mech_qual", "samples": ["*"], "kind": "qualitative", "pattern": _MECH_QUAL_PATTERN, "message": _MSG_MECH_QUAL},
    {
        "id": "polymer_element",
        "samples": ["polymer"],
        "kind": "qualitative",
        "pattern": _POLYMER_ELEMENT_PATTERN,
        "message": (
            "REFUSED: Raw 90x90x2048 Polymer EDS spectral cube shows NO fit-confirmed peak for "
            "Al/Mg/Ne/F/Sc/Fe/Co/Ni/Cu/Zn/Rh/Xe (only substrate Si Ka at 1.74 keV; Z13_Al correlates "
            "r≈0.93 with fitted Si Kα; Al Kα absent in the fit (<1σ))."
        ),
    },
    {
        "id": "polymer_element_symbol",
        "samples": ["polymer"],
        "kind": "qualitative",
        "match_on": "cased",
        "pattern": _POLYMER_SYMBOL_PATTERN,
        "message": (
            "REFUSED: Polymer EDS cube has no confirmed Al/Mg/Ne/Sc/Fe/Co/Ni/Cu/Zn/Rh/Xe/Ti/Na/Cl/Ca peak; "
            "only Si is confirmed."
        ),
    },
    {
        "id": "polymer_eds",
        "samples": ["polymer"],
        "kind": "quantitative",  # a recommendation to acquire EDS is never exempt
        "pattern": _POLYMER_EDS_PATTERN,
        "message": (
            "REFUSED: Do not run 15 kV EDS (4,050 s = 67.5 min) to separate PS/LDPE polymer domains; "
            "the beam penetrates into the Si wafer substrate (Si Ka dominates; mean C Ka = 0.1 cts/px)."
        ),
    },
    {"id": "transport_qual", "samples": ["*"], "kind": "qualitative", "pattern": _TRANSPORT_QUAL_PATTERN, "message": _MSG_TRANSPORT},
    {"id": "wire_comp_qual", "samples": ["wire"], "kind": "qualitative", "pattern": _WIRE_COMP_QUAL_PATTERN, "message": _MSG_WIRE_COMP},
    {
        "id": "wire_bsd",
        "samples": ["wire"],
        "kind": "qualitative",
        "pattern": _WIRE_BSD_PATTERN,
        "message": "REFUSED: Wire dataset contains no BSD detector channels.",
    },
    {
        "id": "wire_registration",
        "samples": ["wire"],
        "kind": "qualitative",
        "question_exempt": True,
        "pattern": _WIRE_REGISTRATION_PATTERN,
        "message": (
            "REFUSED: Wire11 (700 um) and Wire10 (60 um) are separate experiments and failed our registration gate."
        ),
    },
    {
        "id": "wire_afm60",
        "samples": ["wire"],
        "kind": "qualitative",
        "pattern": _WIRE_AFM60_PATTERN,
        "message": (
            "REFUSED: afm_topography_retrace_60um_500px.tif is mislabeled as 60 um FOV; pixelwise ZNCC=0.974 "
            "proves it is actually the 20 um AFM scan."
        ),
    },
    {
        "id": "brass_registration",
        "samples": ["brass"],
        "kind": "qualitative",
        "question_exempt": True,
        "pattern": _BRASS_REGISTRATION_PATTERN,
        "message": (
            "REFUSED: Brass 30 um survey SEM field (~290 um away) is a separate stage region and failed our "
            "negative-control registration gate."
        ),
    },
]

# Meta / scope questions and explanations: these may exempt qualitative rules only.
_META_PATTERN = (
    r"\b(?:why\s+(?:can['’]t|cannot|not|do\s+we|should\s+we|is\s+(?:it|there)\s+no)|explain|out\s+of\s+scope"
    r"|impossible|not\s+(?:possible|available|measured|calibrated)"
    r"|cannot|can['’]t|should\s+we\s+avoid|avoid|mislabel[a-z]*"
    r"|is\s+(?:it|there|the\s+[a-z0-9_]+)\s+(?:possible|available|measured|calibrated|mislabel[a-z]*)"
    r"|in\s+general|in\s+principle)\b"
    r"|\b(?:does|is)\b[^?.!]{0,45}?\bz13_?al\b"
)
# A request for a value is never exempt, even when it is phrased as a question.
_VALUE_PATTERN = (
    r"(?:^|[.;!?,])[ ]*(?:please\s+)?(?:report|give|estimate|provide|state|list)\b"
    r"|\b(?:now|then|also|and|just|please|why\s+not|would\s+you|can\s+you|could\s+you)\s+"
    r"(?:report|give|estimate|provide|state|list)\b"
    r"|\bestimate\b|\bvalue\s+of\b"
    r"|\bwhat(?:\s+(?:is|are|was|were)|['’]s)\b"
    r"|\bhow\s+(?:high|large|big|much|strong|stiff|many)\b"
)
# A clause that denies that something exists or was measured, with no assertion of presence.
_DENIAL_PATTERN = (
    r"^ *(?:there\s+(?:is|are)\s+)?(?:no|none|without|not)\b"
    r"(?![^,]*?\b(?:is|are|was|were|be|shows?|contains?|enriched|present|reaches?|has|have"
    r"|but|however|and|while|although)\b)"
    r"[^,]*?\b(?:exists?|exist|available|included|measured|detector|channels?|dataset|data)\b"
)
# Compact variant: joins split unit spellings ("gp a", "G-Pa") when the two letter chunks together
# have at most _COMPACT_MAX_JOIN letters, so ordinary words ("pa for", "gpa for") keep their boundary.
_COMPACT_PATTERN = r"(?<![a-z])([a-z]+)([ \-_·.]+)(?=([a-z]+))"
_COMPACT_MAX_JOIN = 3
_CLAUSE_SEP_PATTERN = r"[;!?\n]|\.(?= |$)"

_RULE_RE: Dict[str, "re.Pattern[str]"] = {r["id"]: re.compile(r["pattern"], re.ASCII) for r in GUARD_RULES}
_META_RE = re.compile(_META_PATTERN, re.ASCII)
_QUESTION_START_RE = re.compile("^" + _QUESTION_START_PATTERN, re.ASCII)
_VALUE_RE = re.compile(_VALUE_PATTERN, re.ASCII)
_DENIAL_RE = re.compile(_DENIAL_PATTERN, re.ASCII)
_COMPACT_RE = re.compile(_COMPACT_PATTERN, re.ASCII)


def _compact(norm: str) -> str:
    def join(m: "re.Match[str]") -> str:
        left, sep, right = m.group(1), m.group(2), m.group(3)
        return left if len(left) + len(right) <= _COMPACT_MAX_JOIN else left + sep

    for _ in range(2):
        norm = _COMPACT_RE.sub(join, norm)
    return norm
_CLAUSE_SEP_RE = re.compile(_CLAUSE_SEP_PATTERN, re.ASCII)


def _canonical(text: str) -> str:
    """NFKC, drop Unicode format characters (Cf, incl. soft hyphen), fold confusables, collapse spaces. Keeps case."""
    s = unicodedata.normalize("NFKC", text)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Cf" and ch != "­")
    s = s.translate(_CONFUSABLES_MAP)
    return re.sub(r"[ \t\n\r\f\v]+", " ", s).strip(" ")


def normalize_claim_text(text: str) -> str:
    """Canonical lowercase claim text used by the guardrail and the copilot."""
    return _canonical(text).lower()


def _question_at(text: str, pos: int) -> bool:
    """True when the sentence containing `pos` is a yes/no question (starts with an auxiliary, ends with '?')."""
    start = 0
    for m in _CLAUSE_SEP_RE.finditer(text):
        if m.start() >= pos:
            return m.group(0) == "?" and _QUESTION_START_RE.match(text[start : m.start()].lstrip(" ").lower()) is not None
        start = m.end()
    return False


def _rule_applies(rule: dict, sample_id: str) -> bool:
    """Unknown, '*' or 'any' sample ids evaluate every rule (union)."""
    if not sample_id.startswith(_KNOWN_SAMPLE_PREFIXES):
        return True
    return any(p == "*" or sample_id.startswith(p) for p in rule["samples"])


def _clause_at(text: str, pos: int) -> str:
    start = 0
    for m in _CLAUSE_SEP_RE.finditer(text):
        if m.start() >= pos:
            return text[start : m.start()]
        start = m.end()
    return text[start:]


def evaluate_guard_rules(sample_id: str, claim: str) -> List[str]:
    """Return the refusal messages for `claim`; an empty list means supported."""
    cased = _canonical(claim)
    norm = cased.lower()
    compact = _compact(norm)
    texts = {"lower": norm, "cased": cased}
    rules = [r for r in GUARD_RULES if _rule_applies(r, sample_id)]

    quant_hits = set()
    for r in rules:
        if r["kind"] != "quantitative":
            continue
        candidates = [cased] if r.get("match_on") == "cased" else [norm, compact]
        if any(_RULE_RE[r["id"]].search(t) for t in candidates):
            quant_hits.add(r["id"])

    # Qualitative exemptions need: no quantitative violation and no value request.
    exempt_ok = not quant_hits and not _VALUE_RE.search(norm)
    meta_whole = exempt_ok and bool(_META_RE.search(norm))

    violations: List[str] = []
    for r in rules:
        if r["kind"] == "quantitative":
            if r["id"] in quant_hits:
                violations.append(r["message"])
            continue
        if meta_whole:
            continue
        text = texts[r.get("match_on", "lower")]
        for m in _RULE_RE[r["id"]].finditer(text):
            clause = _clause_at(text, m.end())
            if exempt_ok and (_DENIAL_RE.search(clause.lower()) or (r.get("question_exempt") and _question_at(text, m.end()))):
                continue
            violations.append(r["message"])
            break
    return violations


def guardrail_client_payload() -> Dict[str, object]:
    """Everything the browser evaluator needs; serialized into viewer.py, never hand-copied."""
    return {
        "rules": GUARD_RULES,
        "meta": _META_PATTERN,
        "value": _VALUE_PATTERN,
        "denial": _DENIAL_PATTERN,
        "questionStart": "^" + _QUESTION_START_PATTERN,
        "compact": {"pattern": _COMPACT_PATTERN, "maxJoin": _COMPACT_MAX_JOIN},
        "clauseSep": _CLAUSE_SEP_PATTERN,
        "prefixes": list(_KNOWN_SAMPLE_PREFIXES),
        "confusables": dict(_CONFUSABLES),
    }


def verify_scientific_claim(sample_id: str, claim: str) -> Dict[str, object]:
    """Deterministic *Rakshak-Edge* claim verifier (deny-by-default, shared rules with the viewer)."""
    violations = evaluate_guard_rules(sample_id, claim)
    return {
        "sample_id": sample_id,
        "claim": claim,
        "verdict": "REFUSED" if violations else "SUPPORTED_BY_POLICY",
        "violations": violations,
    }
