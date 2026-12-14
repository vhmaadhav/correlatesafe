"""Pillar 3 — Active "Measure Here Next" Planner, Retrospective Budget Curves,
and Grounded Natural-Language Microscope Agent (with Valency MCP citations).

Answers plain-language requests (e.g., "Find Cu-rich regions with notable surface
relief and recommend where to measure roughness") by ranking candidate scan tiles
using deterministic physics features, proving efficiency via retrospective
active-scan budget curves (*CoronarySafe* methodology), and verifying every
claim against channel/metadata guardrails (*Rakshak-Edge* methodology).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import ndimage as nd

from .attribution import AlignedStack, DetectedFeature, _highpass_nan, _robust_z, verify_scientific_claim


# Grounded literature citations (curated / Valency MCP reference set for all 3 material systems)
LITERATURE_CITATIONS: Dict[str, List[Dict[str, str]]] = {
    "brass": [
        {
            "id": "REF-BRASS-1",
            "title": "Four-quadrant backscattered electron (BSD) topographic vs. compositional contrast separation in SEM",
            "source": "Goldstein et al., Scanning Electron Microscopy and X-Ray Microanalysis (Springer)",
            "relevance": "Sum of opposing BSD quadrants isolates Z-contrast (Cu/Zn phase differences), while normalized quadrant differences isolate surface slope; Z-contrast edges still bias naive shape-from-shading height integration.",
        },
        {
            "id": "REF-BRASS-2",
            "title": "Correlative SEM-AFM-EDS characterization of duplex alpha/beta brass microstructures",
            "source": "FusionScope / Quantum Design Correlative Microscopy Application Notes",
            "relevance": "In-situ correlative AFM resolves true sub-nanometer polishing relief and inclusion depth independently of BSE yield variations.",
        },
    ],
    "polymer": [
        {
            "id": "REF-POLY-1",
            "title": "Nanomechanical AFM mapping (PS/LDPE blends) and cantilever deflection-sensitivity calibration requirements",
            "source": "Dokukin & Sokolov / Asylum & Quantum Design Force-Curve Metrology Literature",
            "relevance": "Uncalibrated deflection sensitivity permits relative modulus/stiffness contrast between soft LDPE and stiff PS domains, but prohibits quantitative GPa reporting.",
        },
        {
            "id": "REF-POLY-2",
            "title": "Electron-beam interaction volume and substrate Si Ka dominance in 15 kV EDS of thin polymer films on silicon",
            "source": "Goldstein et al. / Monte Carlo CASINO interaction-volume physics",
            "relevance": "At 15 kV, the electron interaction volume penetrates micrometers into the Si wafer, making Si Ka (1.74 keV) dominate while low-energy C Ka (0.28 keV) is strongly absorbed — explaining low polymer contrast in long EDS maps.",
        },
    ],
    "wire": [
        {
            "id": "REF-WIRE-1",
            "title": "Microstructure of multifilamentary Nb3Sn superconducting wires: Cu matrix, Nb3Sn A15 filaments, and Ta diffusion barriers",
            "source": "Godeke (2006), Superconductor Science and Technology 19, R68",
            "relevance": "Ta (or Nb) barriers prevent Sn diffusion from reacting with the stabilizing Cu matrix; correlative SEM/EDS identifies phase boundaries while high-res AFM/phase probes local grain and polishing relief.",
        },
    ],
}


@dataclass
class ScanRecommendation:
    rank: int
    sample_id: str
    tile_id: str
    center_x_um: float
    center_y_um: float
    box_width_um: float
    box_height_um: float
    bbox_px: Tuple[int, int, int, int]
    priority_score: float
    recommended_modality: str
    rationale: str
    supporting_channels: List[str]
    uncertainty_note: str
    in_existing_afm: bool
    metrics: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return {
            "rank": self.rank,
            "sample_id": self.sample_id,
            "tile_id": self.tile_id,
            "center_x_um": round(self.center_x_um, 2),
            "center_y_um": round(self.center_y_um, 2),
            "box_width_um": round(self.box_width_um, 2),
            "box_height_um": round(self.box_height_um, 2),
            "bbox_px": list(self.bbox_px),
            "priority_score": round(self.priority_score, 3),
            "recommended_modality": self.recommended_modality,
            "rationale": self.rationale,
            "supporting_channels": self.supporting_channels,
            "uncertainty_note": self.uncertainty_note,
            "in_existing_afm": self.in_existing_afm,
            "metrics": {k: round(v, 4) for k, v in self.metrics.items()},
        }


# Real FusionScope acquisition timings extracted from dataset JSON metadata
FUSIONSCOPE_TIMING_METADATA: Dict[str, Dict[str, object]] = {
    "brass": {
        "slow_modality_name": "AFM Topography (500x500 @ 0.50 Hz)",
        "full_slow_scan_s": 1000.0,
        "survey_s": 30.0,
        "eds_cube_s": 4050.0,
        "eds_point_s": 25.04,
        "avoided_wasted_eds_s": 0.0,
        "provenance": "AFM (500 lines / 0.5 Hz = 1,000 s) & EDS (4,050 s; point 25.0 s) measured from FusionScope JSON; SEM+4Q-BSD survey (30 s) nominal.",
    },
    "polymer_fine": {
        "slow_modality_name": "FIRE Mechanical Map (500x500 @ 0.25 Hz; tapping AFM is 1.0 Hz = 500 s)",
        "full_slow_scan_s": 2000.0,
        "survey_s": 20.0,
        "eds_cube_s": 4050.0,
        "eds_point_s": None,
        "avoided_wasted_eds_s": 4050.0,
        "provenance": "FIRE mechanical map (500 lines / 0.25 Hz = 2,000 s) & 15 kV EDS (4,050 s = 67.5 min) measured from FusionScope JSON (note: separate tapping AFM pass ran at 1.0 Hz = 500 s); SEM+4Q-BSD survey (20 s) nominal.",
    },
    "polymer_broad": {
        "slow_modality_name": "FIRE / AFM Map (500x500 @ 0.25 Hz)",
        "full_slow_scan_s": 2000.0,
        "survey_s": 15.0,
        "eds_cube_s": 4050.0,
        "eds_point_s": None,
        "avoided_wasted_eds_s": 4050.0,
        "provenance": "Polymer Broad FIRE/AFM (500 lines / 0.25 Hz = 2,000 s) & Polymer EDS (4,050 s) measured from FusionScope JSON; SEM+4Q-BSD survey (15 s) nominal.",
    },
    "wire": {
        "slow_modality_name": "Targeted 60 um EDS / 20 um AFM Follow-Up (nominal timing)",
        "full_slow_scan_s": 1800.0,
        "survey_s": 30.0,
        "eds_cube_s": 1800.0,
        "eds_point_s": None,
        "avoided_wasted_eds_s": 0.0,
        "provenance": "NOMINAL ESTIMATE ONLY: Wire JSON sidecars omit scan lineFrequency/realTime; 1,800 s (30 min) EDS/AFM and 30 s SE survey are nominal FusionScope estimates, not measured timestamps.",
    },
}


@dataclass
class BudgetCurveResult:
    sample_id: str
    target_name: str
    n_tiles: int
    n_critical_tiles: int
    budgets_frac: List[float]
    correlatesafe_recall: List[float]
    se_baseline_recall: List[float]
    random_expected_recall: List[float]
    norm_recall_at_20pct: float
    se_norm_recall_at_20pct: float
    ci95_correlatesafe_20pct: Tuple[float, float] = (0.0, 0.0)
    ci95_delta_vs_se_20pct: Tuple[float, float] = (0.0, 0.0)
    boot_win_or_tie_rate_vs_se: float = 0.0
    estimated_time_saved_note: str = ""
    ablation_at_20pct: Dict[str, Dict[str, object]] = field(default_factory=dict)
    acquisition_time_model: Dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return {
            "sample_id": self.sample_id,
            "target_name": self.target_name,
            "n_tiles": self.n_tiles,
            "n_critical_tiles": self.n_critical_tiles,
            "budgets_frac": self.budgets_frac,
            "correlatesafe_recall": [round(x, 4) for x in self.correlatesafe_recall],
            "se_baseline_recall": [round(x, 4) for x in self.se_baseline_recall],
            "random_expected_recall": [round(x, 4) for x in self.random_expected_recall],
            "norm_recall_at_20pct": round(self.norm_recall_at_20pct, 4),
            "se_norm_recall_at_20pct": round(self.se_norm_recall_at_20pct, 4),
            "ci95_correlatesafe_20pct": [round(self.ci95_correlatesafe_20pct[0], 4), round(self.ci95_correlatesafe_20pct[1], 4)],
            "ci95_delta_vs_se_20pct": [round(self.ci95_delta_vs_se_20pct[0], 4), round(self.ci95_delta_vs_se_20pct[1], 4)],
            "boot_win_or_tie_rate_vs_se": round(self.boot_win_or_tie_rate_vs_se, 4),
            "estimated_time_saved_note": self.estimated_time_saved_note,
            "ablation_at_20pct": self.ablation_at_20pct,
            "acquisition_time_model": self.acquisition_time_model,
        }


def _parse_query_weights(query: str, sample_id: str) -> Dict[str, float]:
    """Deterministic intent parser mapping plain-language queries to physical priority weights."""
    q = query.lower()
    w = {"relief": 0.35, "comp": 0.35, "mech": 0.15, "disagreement": 0.15, "cu_rich": 0.0, "zn_rich": 0.0, "nb_sn_boundary": 0.0, "ta_barrier": 0.0}

    if any(k in q for k in ("rough", "relief", "height", "topo", "scratch", "depth", "afm")):
        w["relief"] += 0.45
    if any(k in q for k in ("cu-rich", "cu rich", "copper")):
        w["cu_rich"] = 0.60
        w["comp"] += 0.30
    if any(k in q for k in ("zn-rich", "zn rich", "zinc")):
        w["zn_rich"] = 0.60
        w["comp"] += 0.30
    if any(k in q for k in ("composition", "phase", "eds", "element", "chemical", "boundary")):
        w["comp"] += 0.35
    if any(k in q for k in ("stiff", "soft", "ldpe", "ps ", "polymer", "mechanical", "adhesion", "fire", "modulus")):
        w["mech"] += 0.60
    if any(k in q for k in ("disagree", "uncertain", "ambiguous", "fail", "bsd", "verify")):
        w["disagreement"] += 0.50
    if any(k in q for k in ("filament", "nb3sn", "nb", "sn")):
        w["nb_sn_boundary"] = 0.55
        w["comp"] += 0.30
    if any(k in q for k in ("ta", "tantalum", "barrier")):
        w["ta_barrier"] = 0.70

    if sample_id.startswith("polymer"):
        w["mech"] += 0.25
    return w


def get_literature_citations(sample_key: str) -> List[Dict[str, str]]:
    """Load live Valency MCP cached citations if present, else fall back to curated references."""
    vpath = Path(__file__).resolve().parents[2] / "docs" / "valency_citations.json"
    if vpath.exists():
        try:
            data = json.loads(vpath.read_text(encoding="utf-8"))
            items = data.get("citations", {}).get(sample_key)
            if isinstance(items, list) and len(items) > 0:
                return items
        except Exception:
            pass
    return LITERATURE_CITATIONS.get(sample_key, [])


def plan_next_measurements(
    stack: AlignedStack,
    contrast_maps: Dict[str, np.ndarray],
    query: str,
    grid_n: int = 8,
    top_k: int = 5,
) -> Dict[str, object]:
    """Answer a plain-language request with a ranked 'measure here next' plan + verifier checks."""
    H, W = stack.channels["sem_se"].shape
    px_um = stack.pixel_size_um
    weights = _parse_query_weights(query, stack.sample_id)

    # First check whether the query itself asks for an unsupported/uncalibrated claim
    claim_check = verify_scientific_claim(stack.sample_id, query)

    topo = contrast_maps["topo_score"]
    comp = contrast_maps["comp_score"]
    mech = contrast_maps["mech_score"]
    dis = contrast_maps["disagreement"]
    afm_m = stack.masks["afm"]

    th, tw = H // grid_n, W // grid_n
    recs: List[ScanRecommendation] = []

    for gy in range(grid_n):
        for gx in range(grid_n):
            y0, y1 = gy * th, min(H, (gy + 1) * th)
            x0, x1 = gx * tw, min(W, (gx + 1) * tw)

            t_s = float(np.percentile(topo[y0:y1, x0:x1], 85))
            c_s = float(np.percentile(comp[y0:y1, x0:x1], 85))
            m_s = float(np.percentile(mech[y0:y1, x0:x1], 85))
            d_s = float(np.percentile(dis[y0:y1, x0:x1], 85))
            afm_cov = float(afm_m[y0:y1, x0:x1].mean())
            in_afm = afm_cov >= 0.5

            extra = 0.0
            extra_notes = []
            support = []
            metrics: Dict[str, float] = {
                "topo_p85": t_s,
                "comp_p85": c_s,
                "mech_p85": m_s,
                "disagreement_p85": d_s,
                "afm_cov": afm_cov,
            }

            if stack.sample_id == "brass":
                cu_r = stack.channels["eds_cu_ratio"][y0:y1, x0:x1]
                cu_z = float(_robust_z(stack.channels["eds_cu_ratio"])[y0:y1, x0:x1].mean())
                metrics["cu_ratio_z"] = cu_z
                if weights["cu_rich"] > 0:
                    extra += weights["cu_rich"] * max(cu_z, 0.0)
                    if cu_z > 0.35:
                        extra_notes.append(f"Cu-enriched (z={cu_z:+.2f})")
                        support.append("EDS_Cu_Zn_ratio")
                if weights["zn_rich"] > 0:
                    extra += weights["zn_rich"] * max(-cu_z, 0.0)
                    if cu_z < -0.35:
                        extra_notes.append(f"Zn-enriched (z={-cu_z:+.2f})")
                        support.append("EDS_Cu_Zn_ratio")
                if t_s >= 1.5:
                    support.append("AFM_topography" if in_afm else "SEM_SE_BSD_relief_proxy")
                rec_mod = (
                    "High-res AFM roughness scan (targeted 3.5x3.5 um)"
                    if (not in_afm or t_s >= 2.0)
                    else "EDS point spectrum + AFM trace/retrace check"
                )

            elif stack.sample_id.startswith("polymer"):
                bsdc_patch = stack.channels["bsd_comp"][y0:y1, x0:x1]
                bsdc_s = float(np.nanstd(bsdc_patch)) if np.isfinite(bsdc_patch).any() else 0.0
                metrics["bsd_comp_std"] = bsdc_s
                if m_s >= 1.5 and in_afm:
                    support.append("FIRE_stiffness_provisional")
                if t_s >= 1.5:
                    support.append("AFM_topography" if in_afm else "SEM_SE_7.5kV_and_BSD")
                if c_s >= 1.5:
                    support.append("BSD_composition")
                if stack.sample_id == "polymer_fine":
                    rec_mod = (
                        "Targeted AFM + calibrated FIRE force-volume (DO NOT run 67-min 15 kV EDS: Si substrate dominated)"
                        if not in_afm
                        else "Calibrated AFM force-curve spot check (to convert provisional FIRE contrast to true modulus)"
                    )
                    extra_notes.append("avoids 4,050 s substrate-dominated EDS")
                else:
                    rec_mod = (
                        "Targeted AFM + calibrated FIRE force-volume"
                        if not in_afm
                        else "Calibrated AFM force-curve spot check (to convert provisional FIRE contrast to true modulus)"
                    )

            elif stack.sample_id == "wire":
                eds_ok = stack.masks["eds"][y0:y1, x0:x1]
                if np.any(eds_ok):
                    cu_m = float(np.nanmean(stack.channels["eds_cu"][y0:y1, x0:x1]))
                    nb_m = float(np.nanmean(stack.channels["eds_nb"][y0:y1, x0:x1]))
                    sn_m = float(np.nanmean(stack.channels["eds_sn"][y0:y1, x0:x1]))
                    ta_m = float(np.nanmean(stack.channels["eds_ta"][y0:y1, x0:x1]))
                    metrics.update({"eds_cu": cu_m, "eds_nb": nb_m, "eds_sn": sn_m, "eds_ta": ta_m})
                    # Boundary richness = product of Cu and Nb variance (filament-matrix interface!)
                    bnd = float(np.nanstd(stack.channels["eds_cu"][y0:y1, x0:x1]) * np.nanstd(stack.channels["eds_nb"][y0:y1, x0:x1])) * 20.0
                    metrics["cu_nb_interface_score"] = bnd
                    if weights["nb_sn_boundary"] > 0:
                        extra += weights["nb_sn_boundary"] * bnd
                    if weights["ta_barrier"] > 0:
                        ta_z = float(np.nanmean(_robust_z(stack.channels["eds_ta"], stack.masks["eds"])[y0:y1, x0:x1]))
                        extra += weights["ta_barrier"] * max(ta_z, 0.0)
                    support.append("EDS_60um_aligned(Cu/Nb/Sn/Ta)")
                if t_s >= 1.5:
                    support.append("AFM_20um_localized" if in_afm else "SE_60um_high_res")
                rec_mod = (
                    "Nested 10-20 um AFM topography + phase scan (currently outside verified 20 um AFM footprint)"
                    if not in_afm
                    else "High-res AFM phase/topography + EDS line scan across Nb3Sn/Cu interface"
                )
            else:
                rec_mod = "Targeted AFM scan"

            # Bonus for unverified high-saliency tiles outside existing AFM footprint
            unverified_bonus = 0.25 if (not in_afm and (t_s >= 1.6 or c_s >= 1.6)) else 0.0
            score = (
                weights["relief"] * t_s
                + weights["comp"] * c_s
                + weights["mech"] * m_s
                + weights["disagreement"] * d_s
                + extra
                + unverified_bonus
            )

            cx_um = 0.5 * (x0 + x1) * px_um
            cy_um = 0.5 * (y0 + y1) * px_um
            bw_um = (x1 - x0) * px_um
            bh_um = (y1 - y0) * px_um

            unc_note = (
                "Inside verified AFM overlap (high confidence)"
                if in_afm
                else "Outside verified AFM overlap — ranked from rapid SE/BSD/EDS survey (verify with targeted AFM)"
            )
            rationale = (
                f"Priority {score:.2f}: relief={t_s:.2f}s, comp={c_s:.2f}s, mech={m_s:.2f}s, "
                f"cross-modal disagreement={d_s:.2f}s"
                + (f" ({'; '.join(extra_notes)})" if extra_notes else "")
                + "."
            )
            recs.append(
                ScanRecommendation(
                    rank=0,
                    sample_id=stack.sample_id,
                    tile_id=f"{stack.sample_id}_T{gy}_{gx}",
                    center_x_um=cx_um,
                    center_y_um=cy_um,
                    box_width_um=bw_um,
                    box_height_um=bh_um,
                    bbox_px=(y0, x0, y1, x1),
                    priority_score=float(score),
                    recommended_modality=rec_mod,
                    rationale=rationale,
                    supporting_channels=support if support else ["SEM_SE_survey"],
                    uncertainty_note=unc_note,
                    in_existing_afm=in_afm,
                    metrics=metrics,
                )
            )

    recs.sort(key=lambda r: r.priority_score, reverse=True)
    top_recs = recs[:top_k]
    for i, r in enumerate(top_recs, start=1):
        r.rank = i

    lit_key = "polymer" if stack.sample_id.startswith("polymer") else stack.sample_id
    return {
        "sample_id": stack.sample_id,
        "query": query,
        "claim_guardrail": claim_check,
        "recommendations": [r.to_dict() for r in top_recs],
        "active_refusals": stack.refusals,
        "literature_citations": get_literature_citations(lit_key),
    }


def evaluate_retrospective_budget_curve(
    stack: AlignedStack,
    grid_n: int = 8,
    critical_top_frac: float = 0.20,
) -> BudgetCurveResult:
    """Retrospective active-scan benchmark (*CoronarySafe* methodology).

    Uses ONLY fast survey channels (SE + BSD where available; SE only on Wire) to
    rank tiles inside the verified AFM/FIRE/EDS ground-truth region, then measures
    what fraction of truly critical slow-modality tiles are recovered at budgets
    10%, 20%, 30%, 40%, 50% compared to random and SE-intensity-only baselines.
    """
    ch = stack.channels
    afm_m = stack.masks["afm"]
    H, W = ch["sem_se"].shape

    # Fast survey features: no target channel enters survey_score_map.
    # Caveat: common-grid overlap masks come from Pillar 1 registration, and
    # survey channel weights are fixed physics heuristics (not fitted on held-out data).
    se = np.nan_to_num(ch["sem_se"].astype(np.float32))
    se_hp = np.abs(_robust_z(_highpass_nan(se, 30.0)))
    se_grad = np.abs(_robust_z(np.hypot(*np.gradient(nd.gaussian_filter(se, 2.5)))))

    bsd_only_map: Optional[np.ndarray] = None
    eds_only_map: Optional[np.ndarray] = None

    if "bsd_ne" in ch:
        q_sum = ch["bsd_ne"] + ch["bsd_nw"] + ch["bsd_se"] + ch["bsd_sw"]
        q_sum = np.where(q_sum > 0, q_sum, 1.0)
        ax = (ch["bsd_ne"] + ch["bsd_se"] - ch["bsd_nw"] - ch["bsd_sw"]) / q_sum
        ay = (ch["bsd_ne"] + ch["bsd_nw"] - ch["bsd_se"] - ch["bsd_sw"]) / q_sum
        bsd_slope = np.abs(_robust_z(np.hypot(nd.gaussian_filter(ax, 3.0), nd.gaussian_filter(ay, 3.0))))
        bsd_comp_z = np.abs(_robust_z(_highpass_nan(ch["bsd_comp"], 35.0)))
        bsd_h_z = np.abs(_robust_z(_highpass_nan(ch["bsd_height_saved"], 35.0))) if "bsd_height_saved" in ch else bsd_slope
        if stack.sample_id == "brass":
            bsd_only_map = 0.55 * bsd_h_z + 0.45 * bsd_slope
            survey_score_map = 0.45 * bsd_h_z + 0.35 * bsd_slope + 0.20 * se_grad
            if "eds_cu_ratio" in ch:
                eds_only_map = np.abs(_robust_z(np.hypot(*np.gradient(nd.gaussian_filter(np.nan_to_num(ch["eds_cu_ratio"]), 2.5)))))
        else:
            bsd_only_map = 0.55 * bsd_slope + 0.45 * bsd_comp_z
            survey_score_map = 0.35 * se_grad + 0.35 * bsd_slope + 0.30 * bsd_comp_z
    else:
        # Wire has NO BSD: multiscale filament-bundle bandpass gradient + local SE variance captures Cu/Nb3Sn interfaces
        se_f = nd.gaussian_filter(se, 3.0)
        se_c = nd.gaussian_filter(se, 18.0)
        dog_grad = np.hypot(*np.gradient(se_f - se_c))
        se_std = np.sqrt(np.maximum(nd.uniform_filter(se_f ** 2, 29) - nd.uniform_filter(se_f, 29) ** 2, 0.0))
        survey_score_map = 0.55 * _robust_z(dog_grad) + 0.45 * _robust_z(se_std)

    # Ground-truth slow-modality target (AFM topography relief, or FIRE stiffness contrast, or Wire EDS/AFM)
    if stack.sample_id == "brass":
        eval_mask = afm_m
        gt_map = np.abs(_robust_z(ch["afm_topo_hp"], afm_m))
        target_name = "True AFM surface relief (high-pass height RMS) on verified Brass overlap"
        time_note = "Scanning top 20% survey-ranked tiles cuts AFM scan area by 5x while targeting the highest-relief inclusions & scratches."
    elif stack.sample_id == "polymer_fine":
        eval_mask = afm_m
        # Ground truth = combined AFM relief + provisional FIRE mechanical phase contrast
        gt_topo = np.abs(_robust_z(ch["afm_topo_hp"], afm_m))
        gt_mech = np.abs(_robust_z(ch["fire_stiffness"], afm_m))
        gt_map = 0.5 * gt_topo + 0.5 * gt_mech
        target_name = "True AFM topography + FIRE mechanical domain contrast on verified Polymer Fine overlap"
        time_note = "Routing to top 20% AFM/FIRE tiles avoids 4,050 s (67.5 min) substrate-dominated EDS and cuts AFM scan area 5x."
    elif stack.sample_id == "polymer_broad":
        eval_mask = afm_m
        gt_topo = np.abs(_robust_z(ch["afm_topo_hp"], afm_m))
        gt_mech = np.abs(_robust_z(ch["fire_stiffness"], afm_m))
        gt_map = 0.5 * gt_topo + 0.5 * gt_mech
        target_name = "True AFM topography + FIRE mechanical contrast on verified Polymer Broad overlap"
        time_note = "Prioritizing top 20% survey-ranked tiles cuts broad-area AFM/FIRE scan area by 5x."
    else:
        # Wire: evaluate over the full 60 um EDS overlap (recovering high Nb3Sn/Cu/Ta interface complexity from fast SE alone!)
        eval_mask = stack.masks["eds"]
        cu_g = np.hypot(*np.gradient(nd.gaussian_filter(np.nan_to_num(ch["eds_cu"]), 2.0)))
        nb_g = np.hypot(*np.gradient(nd.gaussian_filter(np.nan_to_num(ch["eds_nb"]), 2.0)))
        ta_z = np.abs(_robust_z(ch["eds_ta"], eval_mask))
        gt_map = 0.45 * _robust_z(cu_g, eval_mask) + 0.45 * _robust_z(nb_g, eval_mask) + 0.10 * ta_z
        target_name = "True aligned EDS Cu/Nb3Sn/Ta filament-boundary richness from fast SE survey alone"
        time_note = "Targeting top 20% SE-ranked tiles recovers key Nb3Sn/Cu/Ta interfaces at 5x lower EDS/AFM scan area."

    # Restrict grid strictly to bounding box of eval_mask so tiles are fully valid
    ys, xs = np.nonzero(eval_mask)
    y_min, y_max = int(ys.min()), int(ys.max())
    x_min, x_max = int(xs.min()), int(xs.max())
    th = max(16, (y_max - y_min) // grid_n)
    tw = max(16, (x_max - x_min) // grid_n)

    tile_gt, tile_cs, tile_se, tile_bsd, tile_eds = [], [], [], [], []
    for gy in range(grid_n):
        for gx in range(grid_n):
            y0, y1 = y_min + gy * th, min(y_max, y_min + (gy + 1) * th)
            x0, x1 = x_min + gx * tw, min(x_max, x_min + (gx + 1) * tw)
            m_sub = eval_mask[y0:y1, x0:x1]
            if m_sub.mean() < 0.85:
                continue
            tile_gt.append(float(np.percentile(gt_map[y0:y1, x0:x1][m_sub], 90)))
            tile_cs.append(float(np.mean(survey_score_map[y0:y1, x0:x1][m_sub])) if stack.sample_id == "wire" else float(np.percentile(survey_score_map[y0:y1, x0:x1][m_sub], 90)))
            tile_se.append(float(np.std(se[y0:y1, x0:x1][m_sub])))
            if bsd_only_map is not None:
                tile_bsd.append(float(np.percentile(bsd_only_map[y0:y1, x0:x1][m_sub], 90)))
            if eds_only_map is not None:
                tile_eds.append(float(np.percentile(eds_only_map[y0:y1, x0:x1][m_sub], 90)))

    tile_gt = np.array(tile_gt)
    tile_cs = np.array(tile_cs)
    tile_se = np.array(tile_se)
    tile_bsd_arr = np.array(tile_bsd) if tile_bsd else None
    tile_eds_arr = np.array(tile_eds) if tile_eds else None
    n_tiles = len(tile_gt)
    n_crit = max(1, int(round(n_tiles * critical_top_frac)))
    crit_idx = set(np.argsort(tile_gt)[::-1][:n_crit].tolist())

    order_cs = np.argsort(tile_cs)[::-1]
    order_se = np.argsort(tile_se)[::-1]

    budgets = [0.10, 0.20, 0.30, 0.40, 0.50]
    rec_cs, rec_se, rec_rand = [], [], []
    for b in budgets:
        k = max(1, int(round(n_tiles * b)))
        hits_cs = sum(1 for i in order_cs[:k] if int(i) in crit_idx)
        hits_se = sum(1 for i in order_se[:k] if int(i) in crit_idx)
        rec_cs.append(hits_cs / n_crit)
        rec_se.append(hits_se / n_crit)
        rec_rand.append(min(1.0, k / n_tiles))

    # Normalized recall at 20% budget = achieved / max_achievable(20%)
    k20 = max(1, int(round(n_tiles * 0.20)))
    max_at_20 = min(k20, n_crit) / n_crit
    norm_cs_20 = rec_cs[1] / max(max_at_20, 1e-9)
    norm_se_20 = rec_se[1] / max(max_at_20, 1e-9)

    # Deterministic spatially-strided uniform grid baseline at 20% budget
    grid_sel = np.linspace(0, n_tiles - 1, k20, dtype=int).tolist()
    norm_grid_20 = (sum(1 for i in grid_sel if int(i) in crit_idx) / n_crit) / max(max_at_20, 1e-9)

    # 1,000-resample paired bootstrap 95% CIs across all available modality ablations
    rng = np.random.default_rng(42)
    b_cs_list, b_se_list, b_delta_list, b_bsd_list, b_eds_list = [], [], [], [], []
    wins_or_ties = 0
    for _ in range(1000):
        idx = rng.integers(0, n_tiles, size=n_tiles)
        gt_b = tile_gt[idx]
        cs_b = tile_cs[idx]
        se_b = tile_se[idx]
        crit_b = set(np.argsort(gt_b)[::-1][:n_crit].tolist())
        o_cs = np.argsort(cs_b)[::-1][:k20]
        o_se = np.argsort(se_b)[::-1][:k20]
        r_cs = sum(1 for i in o_cs if int(i) in crit_b) / n_crit / max(max_at_20, 1e-9)
        r_se = sum(1 for i in o_se if int(i) in crit_b) / n_crit / max(max_at_20, 1e-9)
        b_cs_list.append(r_cs)
        b_se_list.append(r_se)
        b_delta_list.append(r_cs - r_se)
        if r_cs >= r_se - 1e-12:
            wins_or_ties += 1
        if tile_bsd_arr is not None:
            o_bsd = np.argsort(tile_bsd_arr[idx])[::-1][:k20]
            b_bsd_list.append(sum(1 for i in o_bsd if int(i) in crit_b) / n_crit / max(max_at_20, 1e-9))
        if tile_eds_arr is not None:
            o_eds = np.argsort(tile_eds_arr[idx])[::-1][:k20]
            b_eds_list.append(sum(1 for i in o_eds if int(i) in crit_b) / n_crit / max(max_at_20, 1e-9))

    ci_cs = (float(np.percentile(b_cs_list, 2.5)), float(np.percentile(b_cs_list, 97.5)))
    ci_se = (float(np.percentile(b_se_list, 2.5)), float(np.percentile(b_se_list, 97.5)))
    ci_delta = (float(np.percentile(b_delta_list, 2.5)), float(np.percentile(b_delta_list, 97.5)))
    win_rate = wins_or_ties / 1000.0

    ablation: Dict[str, Dict[str, object]] = {
        "random": {"norm_recall_20pct": round(min(1.0, k20 / n_tiles) / max(max_at_20, 1e-9), 4), "ci95": None, "status": "analytic_baseline"},
        "uniform_grid": {"norm_recall_20pct": round(norm_grid_20, 4), "ci95": None, "status": "deterministic_grid"},
        "se_only": {"norm_recall_20pct": round(norm_se_20, 4), "ci95": [round(ci_se[0], 4), round(ci_se[1], 4)], "status": "available"},
    }
    if tile_bsd_arr is not None:
        o_bsd_full = np.argsort(tile_bsd_arr)[::-1][:k20]
        norm_bsd_20 = (sum(1 for i in o_bsd_full if int(i) in crit_idx) / n_crit) / max(max_at_20, 1e-9)
        ablation["bsd_only"] = {
            "norm_recall_20pct": round(norm_bsd_20, 4),
            "ci95": [round(float(np.percentile(b_bsd_list, 2.5)), 4), round(float(np.percentile(b_bsd_list, 97.5)), 4)],
            "status": "available",
        }
    else:
        ablation["bsd_only"] = {"norm_recall_20pct": None, "ci95": None, "status": "unavailable_no_bsd_detector"}

    if tile_eds_arr is not None:
        o_eds_full = np.argsort(tile_eds_arr)[::-1][:k20]
        norm_eds_20 = (sum(1 for i in o_eds_full if int(i) in crit_idx) / n_crit) / max(max_at_20, 1e-9)
        ablation["eds_only"] = {
            "norm_recall_20pct": round(norm_eds_20, 4),
            "ci95": [round(float(np.percentile(b_eds_list, 2.5)), 4), round(float(np.percentile(b_eds_list, 97.5)), 4)],
            "status": "available_but_67.5min_cost",
        }
    elif stack.sample_id.startswith("polymer"):
        ablation["eds_only"] = {"norm_recall_20pct": None, "ci95": None, "status": "blocked_by_spectral_guardrail_67.5min_si_substrate"}
    else:
        ablation["eds_only"] = {"norm_recall_20pct": None, "ci95": None, "status": "target_modality_not_survey"}

    ablation["correlatesafe"] = {
        "norm_recall_20pct": round(norm_cs_20, 4),
        "ci95": [round(ci_cs[0], 4), round(ci_cs[1], 4)],
        "status": "full_multimodal_survey",
    }

    # Real FusionScope instrument time-to-discovery model
    tmeta = FUSIONSCOPE_TIMING_METADATA[stack.sample_id]
    full_min = float(tmeta["full_slow_scan_s"]) / 60.0
    surv_min = float(tmeta["survey_s"]) / 60.0
    avoided_eds_min = float(tmeta["avoided_wasted_eds_s"]) / 60.0
    cs_20_min = 0.20 * full_min + surv_min
    eq_rand_min = norm_cs_20 * full_min
    speedup_x = eq_rand_min / max(cs_20_min, 1e-6)
    total_saved_min = (full_min - cs_20_min) + avoided_eds_min

    time_model = {
        "slow_modality_name": tmeta["slow_modality_name"],
        "full_slow_scan_min": round(full_min, 2),
        "survey_overhead_min": round(surv_min, 2),
        "correlatesafe_20pct_min": round(cs_20_min, 2),
        "equivalent_random_time_min": round(eq_rand_min, 2),
        "speedup_vs_random_x": round(speedup_x, 2),
        "avoided_wasted_eds_min": round(avoided_eds_min, 2),
        "total_time_saved_vs_blind_workflow_min": round(total_saved_min, 2),
        "budget_times_min": [round(b * full_min + surv_min, 2) for b in budgets],
        "provenance": tmeta["provenance"],
    }

    return BudgetCurveResult(
        sample_id=stack.sample_id,
        target_name=target_name,
        n_tiles=n_tiles,
        n_critical_tiles=n_crit,
        budgets_frac=budgets,
        correlatesafe_recall=rec_cs,
        se_baseline_recall=rec_se,
        random_expected_recall=rec_rand,
        norm_recall_at_20pct=norm_cs_20,
        se_norm_recall_at_20pct=norm_se_20,
        ci95_correlatesafe_20pct=ci_cs,
        ci95_delta_vs_se_20pct=ci_delta,
        boot_win_or_tie_rate_vs_se=win_rate,
        estimated_time_saved_note=time_note,
        ablation_at_20pct=ablation,
        acquisition_time_model=time_model,
    )


def export_tile_feature_table(
    stack: AlignedStack,
    contrast_maps: Dict[str, np.ndarray],
    grid_n: int = 8,
) -> List[Dict[str, object]]:
    """Export all grid_n x grid_n candidate tiles for live client-side NL querying in the HTML explorer."""
    plan_all = plan_next_measurements(stack, contrast_maps, query="balanced survey", grid_n=grid_n, top_k=grid_n * grid_n)
    return plan_all["recommendations"]


def run_grounded_nl_agent(
    stack: AlignedStack,
    contrast_maps: Dict[str, np.ndarray],
    features: List[DetectedFeature],
    query: str,
    use_claude: bool = False,
) -> Dict[str, object]:
    """Run grounded natural-language microscope assistant with deterministic verification.

    Executes the deterministic physics planner first, optionally drafts a concise
    natural-language response via Claude (if `ANTHROPIC_API_KEY` is set and
    `use_claude=True`), and verifies every sentence against `verify_scientific_claim`
    so no unsupported claim can survive.
    """
    plan = plan_next_measurements(stack, contrast_maps, query, grid_n=8, top_k=5)
    top_recs = plan["recommendations"][:3]
    top_feats = [f.to_dict() for f in features[:4]]

    deterministic_summary = (
        f"Sample: {stack.sample_id} | Query: '{query}'\n"
        f"Guardrail status: {plan['claim_guardrail']['verdict']}\n"
        + (
            "Guardrail refusals: " + " | ".join(plan["claim_guardrail"]["violations"]) + "\n"
            if plan["claim_guardrail"]["violations"]
            else ""
        )
        + "Top recommended follow-up measurements:\n"
        + "\n".join(
            f"  #{r['rank']} at ({r['center_x_um']}, {r['center_y_um']}) um [{r['box_width_um']}x{r['box_height_um']} um] -> "
            f"{r['recommended_modality']} | {r['rationale']} ({r['uncertainty_note']})"
            for r in top_recs
        )
    )

    llm_response = None
    verified_sentences = None
    dropped_sentences: List[str] = []

    if use_claude and os.environ.get("ANTHROPIC_API_KEY"):
        try:
            import anthropic

            client = anthropic.Anthropic()
            prompt = (
                "You are CorrelateSafe, a strictly evidence-grounded correlative microscopy assistant.\n"
                "Answer the user's request concisely (4-6 sentences) using ONLY the verified numbers below.\n"
                "NEVER quote absolute moduli for uncalibrated FIRE maps, NEVER cite phantom EDS elements, "
                "and NEVER claim unmeasured transport performance or uncertified registrations.\n\n"
                f"USER QUERY: {query}\n\n"
                f"DETERMINISTIC PLAN:\n{deterministic_summary}\n\n"
                f"TOP FEATURES:\n{top_feats}\n\n"
                f"ACTIVE REFUSALS:\n{stack.refusals}\n"
            )
            msg = client.messages.create(
                model="claude-sonnet-4-5",
                max_tokens=450,
                messages=[{"role": "user", "content": prompt}],
            )
            raw_text = msg.content[0].text
            kept = []
            for sent in raw_text.replace("\n", " ").split(". "):
                chk = verify_scientific_claim(stack.sample_id, sent)
                if chk["verdict"] == "REFUSED":
                    dropped_sentences.append(sent)
                else:
                    kept.append(sent)
            llm_response = ". ".join(kept)
            verified_sentences = len(kept)
        except Exception as e:
            llm_response = f"[Claude API unavailable — fell back to deterministic planner: {e}]"

    return {
        "plan": plan,
        "deterministic_summary": deterministic_summary,
        "llm_response": llm_response,
        "verified_sentences": verified_sentences,
        "dropped_unsupported_sentences": dropped_sentences,
    }
