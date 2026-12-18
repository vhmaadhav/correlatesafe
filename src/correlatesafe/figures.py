"""Publication-grade figure generation for CorrelateSafe (Challenge 1.22)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as nd

from .alignment import AlignmentResult
from .attribution import AlignedStack, DetectedFeature
from .bsd_audit import BSDAuditResult
from .drift import DriftModelResult
from .loader import SampleBundle
from .planner import BudgetCurveResult
from .spectral import SpectralAuditReport


plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "figure.facecolor": "white",
    }
)


def _norm01(arr: np.ndarray, lo_p: float = 2.0, hi_p: float = 98.0) -> np.ndarray:
    fin = arr[np.isfinite(arr)]
    if fin.size == 0:
        return np.zeros_like(arr, dtype=np.float32)
    lo, hi = np.percentile(fin, [lo_p, hi_p])
    out = (arr - lo) / max(float(hi - lo), 1e-9)
    return np.clip(np.nan_to_num(out, nan=0.0), 0.0, 1.0).astype(np.float32)


def plot_fig1_alignment_audit(
    samples: Dict[str, SampleBundle],
    alignments: Dict[str, AlignmentResult],
    stacks: Dict[str, AlignedStack],
    out_path: Path,
) -> Path:
    """Flagship 3-specimen Before vs. After automated alignment proof."""
    fig, axes = plt.subplots(3, 3, figsize=(15, 13.5))

    # --- Row 0: BRASS ---
    b_sem = _norm01(samples["brass"].get("sem_se").array)
    b_ship = samples["brass"].get("afm_trace_shipped_aligned").array
    b_corr = stacks["brass"].channels["afm_topo"]
    b_aln = alignments["brass:afm_to_sem_bsd"]

    axes[0, 0].imshow(b_sem, cmap="gray")
    axes[0, 0].set_title(f"Brass: SEM Secondary Electron ({samples['brass'].get('sem_se').width_um:.1f} um)")
    axes[0, 1].imshow(b_sem, cmap="gray")
    axes[0, 1].imshow(np.ma.masked_invalid(b_ship), cmap="magma", alpha=0.55)
    axes[0, 1].set_title(f"Brass: Shipped Manual AFM (ZNCC={b_aln.score_nominal:.3f})")
    axes[0, 2].imshow(b_sem, cmap="gray")
    axes[0, 2].imshow(np.ma.masked_invalid(b_corr), cmap="magma", alpha=0.55)
    axes[0, 2].set_title(
        f"Brass: CorrelateSafe ({b_aln.shift_dx_px:+.0f},{b_aln.shift_dy_px:+.0f})px = {b_aln.shift_total_um:.2f}um\n(BSD-slope R2={b_aln.score_aligned:.3f})",
        fontsize=10,
    )

    # --- Row 1: POLYMER FINE ---
    pf_se = _norm01(samples["polymer_fine"].get("sem_se_7p5kV").array)
    pf_aln = alignments["polymer_fine:afm_fire_to_sem_bsd"]
    pf_mask = samples["polymer_fine"].get("afm_nominal_overlap_mask").array > 0
    ys, xs = np.nonzero(pf_mask)
    ny0, nx0, nh, nw = int(ys.min()), int(xs.min()), int(ys.max() - ys.min() + 1), int(xs.max() - xs.min() + 1)

    axes[1, 0].imshow(pf_se, cmap="gray")
    axes[1, 0].add_patch(patches.Rectangle((nx0, ny0), nw, nh, fill=False, edgecolor="#ef4444", lw=2.2, ls="--", label="Nominal stage"))
    axes[1, 0].add_patch(
        patches.Rectangle((pf_aln.placed_x0_px, pf_aln.placed_y0_px), pf_aln.template_w_px, pf_aln.template_h_px, fill=False, edgecolor="#10b981", lw=2.4, label="CorrelateSafe")
    )
    axes[1, 0].legend(loc="lower right", fontsize=8.5, framealpha=0.9)
    axes[1, 0].set_title(f"Polymer Fine: Nominal vs. Verified\n({pf_aln.shift_total_um:.2f} um shift)", fontsize=10)

    pf_fire = stacks["polymer_fine"].channels["fire_stiffness"]
    axes[1, 1].imshow(pf_se, cmap="gray")
    axes[1, 1].imshow(np.ma.masked_invalid(stacks["polymer_fine"].channels["afm_topo_hp"]), cmap="viridis", alpha=0.6)
    axes[1, 1].set_title(f"Polymer Fine: Aligned AFM Topo\n(ZNCC={pf_aln.score_aligned:.3f}, PSR={pf_aln.psr:.1f})", fontsize=10)

    axes[1, 2].imshow(pf_se, cmap="gray")
    axes[1, 2].imshow(np.ma.masked_invalid(pf_fire), cmap="plasma", alpha=0.6)
    axes[1, 2].set_title("Polymer Fine: Aligned FIRE Stiffness\n(Provisional Relative Contrast)", fontsize=10)

    # --- Row 2: WIRE ---
    w_se = _norm01(stacks["wire"].channels["sem_se"])
    w_aln_eds = alignments["wire:eds_60um_to_se_60um"]
    w_aln_afm = alignments["wire:afm_20um_and_60um_scale_audit_to_se_60um"]
    w_nb_raw = _norm01(samples["wire"].get("eds_nb_60um").array)
    w_nb_aln = _norm01(stacks["wire"].channels["eds_nb"])

    # Overlay SE (cyan) + Nb EDS (magenta) before vs after
    rgb_nom = np.stack([w_nb_raw, w_se, w_se], axis=-1)
    rgb_aln = np.stack([w_nb_aln, w_se, w_se], axis=-1)
    axes[2, 0].imshow(rgb_nom[200:700, 200:700])
    axes[2, 0].set_title(f"Wire 60um Zoom: Nominal SE+Nb EDS\n(ZNCC={w_aln_eds.score_nominal:.3f})", fontsize=10)

    axes[2, 1].imshow(rgb_aln[200:700, 200:700])
    axes[2, 1].set_title(
        f"Wire 60um Zoom: Aligned SE+Nb EDS\n({w_aln_eds.shift_total_um:.2f}um shift, ZNCC={w_aln_eds.score_aligned:.3f})",
        fontsize=10,
    )

    axes[2, 2].imshow(w_se, cmap="gray")
    axes[2, 2].imshow(np.ma.masked_invalid(stacks["wire"].channels["afm_topo_hp"]), cmap="viridis", alpha=0.68)
    y0_1k, x0_1k, sz_1k = w_aln_afm.placed_y0_px * 2, w_aln_afm.placed_x0_px * 2, w_aln_afm.template_h_px * 2
    axes[2, 2].add_patch(patches.Rectangle((x0_1k, y0_1k), sz_1k, sz_1k, fill=False, edgecolor="#10b981", lw=2.2))
    axes[2, 2].set_title(f"Wire: True 20um AFM Localized\n(PSR={w_aln_afm.psr:.1f}; AFM60 scale bug flagged)", fontsize=10)

    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle("CorrelateSafe Pillar 1 — Automated Cross-Modal Alignment & Scale Verification (All 3 Specimens)", fontsize=14, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_fig2_spectral_audit(
    samples: Dict[str, SampleBundle],
    spectral_reports: Dict[str, SpectralAuditReport],
    out_path: Path,
) -> Path:
    """Raw 2048-ch EDS spectral verification + Polymer off-by-one Z13_Al/Si bug proof."""
    fig = plt.figure(figsize=(15.5, 8.5))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.1, 1.0])

    # Top-left (2 cols): Raw cumulative spectra Brass vs Polymer
    ax_spec = fig.add_subplot(gs[0, :2])
    b_cube = samples["brass"].spectral_cube
    p_cube = samples["polymer_fine"].spectral_cube
    e_b = b_cube.energy_eV / 1000.0
    e_p = p_cube.energy_eV / 1000.0
    mask_e = e_b <= 12.0
    ax_spec.semilogy(e_b[mask_e], np.maximum(b_cube.cumulative_counts[mask_e], 1.0), label=f"Brass ({b_cube.cumulative_counts.sum() / 1e6:.1f}M cts)", color="#2563eb", lw=1.4)
    ax_spec.semilogy(e_p[mask_e], np.maximum(p_cube.cumulative_counts[mask_e], 1.0), label=f"Polymer Fine ({p_cube.cumulative_counts.sum() / 1e6:.1f}M cts, {(p_cube.real_time_s or 0.0):.0f}s)", color="#dc2626", lw=1.4, alpha=0.88)
    p_si_net = next((l.net_counts for l in spectral_reports["polymer_fine"].lines if l.line_id == "Si_Ka"), 0.0)
    for ev, lbl, col in [(0.93, "Cu L", "#1d4ed8"), (1.74, f"Si Ka (Polymer {p_si_net/1e6:.1f}M net!)", "#b91c1c"), (8.05, "Cu Ka", "#1d4ed8"), (8.64, "Zn Ka", "#1d4ed8")]:
        ax_spec.axvline(ev, color=col, ls=":", alpha=0.6)
        ax_spec.text(ev + 0.08, ax_spec.get_ylim()[1] * 0.35 if ev == 1.74 else 2e5, lbl, color=col, fontsize=8.5, rotation=90 if ev > 5 else 0)
    ax_spec.set_xlabel("X-ray Energy (keV)")
    ax_spec.set_ylabel("Cumulative Counts (log)")
    ax_spec.set_title("Raw 2048-Ch EDS Cumulative Spectra: Brass (Cu/Zn) vs. Polymer (Si Wafer Dominated)")
    ax_spec.legend(loc="upper right")
    ax_spec.grid(True, alpha=0.25)

    # Top-right (2 cols): Bar chart of Polymer 12 exported element map correlations
    ax_bar = fig.add_subplot(gs[0, 2:])
    p_rep = spectral_reports["polymer_fine"]
    names = [ea.channel_name.replace("eds_element_map_", "") for ea in p_rep.export_audits]
    corrs = [ea.best_corr for ea in p_rep.export_audits]
    colors = ["#dc2626" if ea.verdict == "EXPORT_LABEL_MISMATCH" else "#94a3b8" for ea in p_rep.export_audits]
    y_pos = np.arange(len(names))
    ax_bar.barh(y_pos, corrs, color=colors)
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(names, fontsize=8.5)
    _z13 = next((ea for ea in p_rep.export_audits if ea.channel_name == "eds_element_map_Z13_Al"), None)
    _z14 = next((ea for ea in p_rep.export_audits if ea.channel_name == "eds_element_map_Z14_Si"), None)
    _n_ph = sum(1 for ea in p_rep.export_audits if ea.verdict == "PHANTOM_NOISE_MAP")
    _z13_txt = f"Z13_Al ~ {_z13.best_matching_element} (r={_z13.best_corr:.2f})" if _z13 else "Z13_Al n/a"
    ax_bar.set_xlabel("Max Pearson r vs. fitted raw-cube line map")
    ax_bar.set_title(f"Polymer Exported EDS Audit: {_z13_txt}; {_n_ph}/{len(p_rep.export_audits)} PHANTOM_NOISE")
    ax_bar.axvline(0.7, color="#dc2626", ls="--", alpha=0.6)
    ax_bar.invert_yaxis()
    ax_bar.grid(True, axis="x", alpha=0.25)

    # Bottom row: Visual side-by-side proof of Polymer Z13_Al vs Raw Si Ka vs Z14_Si + Brass Cu/(Cu+Zn)
    p_raw_si = p_rep.raw_line_maps["Si_Ka"]
    p_z13 = samples["polymer_fine"].get("eds_element_map_Z13_Al").array
    p_z14 = samples["polymer_fine"].get("eds_element_map_Z14_Si").array
    b_rep = spectral_reports["brass"]
    b_cu = b_rep.raw_line_maps["Cu_Ka"]
    b_zn = b_rep.raw_line_maps["Zn_Ka"]
    b_ratio = b_cu / np.maximum(b_cu + b_zn, 1.0)

    panels = [
        (p_raw_si, "Polymer Raw Cube: Si Ka (1.74 keV)", "inferno"),
        (p_z13, f"Exported 'Z13_Al' (r={_z13.best_corr:+.2f} vs {_z13.best_matching_element})" if _z13 else "Exported 'Z13_Al'", "inferno"),
        (p_z14, f"Exported 'Z14_Si' (r={_z14.best_corr:+.2f} {_z14.verdict})" if _z14 else "Exported 'Z14_Si'", "inferno"),
        (b_ratio, "Brass Raw Cube: Cu/(Cu+Zn) Ka Ratio", "coolwarm"),
    ]
    for idx, (arr, title, cm) in enumerate(panels):
        ax = fig.add_subplot(gs[1, idx])
        lo, hi = np.percentile(arr, [2, 98])
        ax.imshow(arr, cmap=cm, vmin=lo, vmax=hi)
        ax.set_title(title, fontsize=9.5)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle("CorrelateSafe Pillar 2A — Raw 2048-Channel EDS Spectral Verification & Export Bug Audit", fontsize=14, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_fig3_contrast_attribution(
    stacks: Dict[str, AlignedStack],
    contrast_all: Dict[str, Dict[str, np.ndarray]],
    features_all: Dict[str, List[DetectedFeature]],
    out_path: Path,
) -> Path:
    """Side-by-side contrast attribution maps + top detected features across all 3 specimens."""
    from matplotlib.colors import ListedColormap

    cmap_cat = ListedColormap(["#1e293b", "#38bdf8", "#f59e0b", "#c084fc", "#ef4444", "#94a3b8"])
    labels_cat = ["Background", "Topography", "Composition", "Mechanical (Prov.)", "Mixed", "Survey-Only"]

    sids = ["brass", "polymer_fine", "polymer_broad", "wire"]
    fig, axes = plt.subplots(2, 4, figsize=(16, 8.2))

    for col, sid in enumerate(sids):
        st = stacks[sid]
        cm = contrast_all[sid]
        feats = features_all[sid]

        axes[0, col].imshow(_norm01(st.channels["sem_se"]), cmap="gray")
        axes[0, col].set_title(f"{sid}: SEM Survey ({st.width_um:.0f} um)")

        axes[1, col].imshow(cm["attribution_class"], cmap=cmap_cat, vmin=0, vmax=5, interpolation="nearest")
        for f in feats[:6]:
            axes[1, col].plot(f.centroid_x_px, f.centroid_y_px, "o", ms=5, color="white", mec="black", mew=0.8)
            axes[1, col].text(f.centroid_x_px + 12, f.centroid_y_px, f.feature_id.split("_")[-1], color="white", fontsize=8, fontweight="bold", bbox=dict(fc="black", alpha=0.55, pad=1, lw=0))
        axes[1, col].set_title(f"{sid}: Channel-Attributed Contrast")

    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])

    handles = [patches.Patch(color=cmap_cat(i), label=labels_cat[i]) for i in range(6)]
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=9.5, frameon=True, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle("CorrelateSafe Pillar 2B — Evidence-Backed Contrast Disentanglement Across All Specimens", fontsize=14, fontweight="bold", y=0.985)
    plt.tight_layout(rect=[0, 0.06, 1, 0.95], h_pad=1.4)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_fig4_active_planner(
    stacks: Dict[str, AlignedStack],
    plans: Dict[str, Dict[str, object]],
    budgets: Dict[str, BudgetCurveResult],
    out_path: Path,
) -> Path:
    """Top: Recommended next-scan boxes; Bottom: Retrospective active-scan budget curves."""
    sids = ["brass", "polymer_fine", "wire"]
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.5))

    for col, sid in enumerate(sids):
        st = stacks[sid]
        recs = plans[sid]["recommendations"]
        bc = budgets[sid]

        ax_top = axes[0, col]
        ax_top.imshow(_norm01(st.channels["sem_se"]), cmap="gray")
        # Draw AFM overlap outline in subtle cyan
        if np.any(st.masks["afm"]):
            ax_top.contour(st.masks["afm"].astype(float), levels=[0.5], colors=["#38bdf8"], linewidths=1.3, linestyles="--")
        for r in recs[:5]:
            y0, x0, y1, x1 = r["bbox_px"]
            col_box = "#ef4444" if r["rank"] <= 2 else "#f59e0b"
            ax_top.add_patch(patches.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=col_box, lw=2.2))
            ax_top.text(x0 + 6, y0 + 24, f"#{r['rank']}", color="white", fontsize=9, fontweight="bold", bbox=dict(fc=col_box, pad=1.5, lw=0))
        ax_top.set_title(f"{sid}: Top-5 'Measure Here Next' Targets")
        ax_top.set_xticks([])
        ax_top.set_yticks([])

        ax_bot = axes[1, col]
        b_pct = [b * 100 for b in bc.budgets_frac]
        ax_bot.plot(b_pct, bc.correlatesafe_recall, "o-", color="#10b981", lw=2.5, label=f"CorrelateSafe (Norm@20%={bc.norm_recall_at_20pct:.2f})")
        ax_bot.plot(b_pct, bc.se_baseline_recall, "s--", color="#3b82f6", lw=1.8, label=f"SE-Only Std (Norm@20%={bc.se_norm_recall_at_20pct:.2f})")
        ax_bot.plot(b_pct, bc.random_expected_recall, ":", color="#64748b", lw=1.5, label="Random Scan")
        ax_bot.axvline(20, color="#ef4444", ls="--", alpha=0.45)
        ax_bot.set_xlabel("Slow-Modality Scan Budget (% of Field)")
        ax_bot.set_ylabel("Recall of Top-20% Critical Regions")
        ax_bot.set_ylim(0, 1.05)
        ax_bot.set_title(f"{sid}: Retrospective Budget Curve ({bc.n_tiles} tiles)")
        ax_bot.legend(loc="lower right", fontsize=8.5)
        ax_bot.grid(True, alpha=0.25)

    fig.suptitle("CorrelateSafe Pillar 3 — Plain-Language 'Measure Here Next' Planner & Active Budget Curves", fontsize=14, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_fig5_bsd_audit(
    stacks: Dict[str, AlignedStack],
    bsd_results: Dict[str, BSDAuditResult],
    bsd_maps: Dict[str, Dict[str, np.ndarray]],
    out_path: Path,
) -> Path:
    """Honest BSD-to-AFM physics audit: alignment boost vs. half-image generalization failure."""
    sids = ["brass", "polymer_fine", "polymer_broad"]
    fig, axes = plt.subplots(3, 4, figsize=(16, 11.2))

    for row, sid in enumerate(sids):
        st = stacks[sid]
        res = bsd_results[sid]
        bm = bsd_maps[sid]
        m = st.masks["afm"]
        ys, xs = np.nonzero(m)
        y0, y1, x0, x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())

        afm_c = st.channels["afm_topo_hp"][y0:y1, x0:x1]
        saved_c = bm["saved_bsd_hp"][y0:y1, x0:x1]
        err_c = bm["bsd_error_nm"][y0:y1, x0:x1]

        im0 = axes[row, 0].imshow(afm_c, cmap="viridis", vmin=np.nanpercentile(afm_c, 2), vmax=np.nanpercentile(afm_c, 98))
        axes[row, 0].set_title(f"{sid}\nAligned AFM Ground Truth", fontsize=9.5)
        plt.colorbar(im0, ax=axes[row, 0], fraction=0.046, pad=0.03, label="um")

        im1 = axes[row, 1].imshow(saved_c, cmap="viridis", vmin=np.nanpercentile(saved_c, 2), vmax=np.nanpercentile(saved_c, 98))
        axes[row, 1].set_title(f"Saved BSD Height\n(r={res.saved_bsd_height_corr_r:.2f}, cross-fit RMSE={res.saved_bsd_height_rmse_nm:.1f}nm)", fontsize=9.5)
        plt.colorbar(im1, ax=axes[row, 1], fraction=0.046, pad=0.03, label="um")

        im2 = axes[row, 2].imshow(err_c, cmap="hot", vmin=0, vmax=np.nanpercentile(err_c, 96))
        axes[row, 2].set_title(f"FC-BSD cross-fit Error Map\n(RMSE={res.albedo_fc_height_rmse_nm:.1f}nm)", fontsize=9.5)
        plt.colorbar(im2, ax=axes[row, 2], fraction=0.046, pad=0.03, label="nm")

        # Bar chart of R2: Nominal vs Aligned vs Half-Image CV splits
        ax_b = axes[row, 3]
        cats = ["Nominal\n(shipped)", "Aligned\n(in-sample)", "Cross-fit\n(held-out)", "Half-CV\nmin", "Half-CV\nmax"]
        vals = [
            res.slope_r2_nominal_trace or 0.0,
            res.slope_r2_aligned_trace or 0.0,
            res.slope_r2_crossfit_trace or 0.0,
            res.half_image_cv_min or 0.0,
            res.half_image_cv_max or 0.0,
        ]
        cols = ["#94a3b8", "#10b981", "#7c3aed", "#ef4444", "#f59e0b"]
        ax_b.bar(cats, vals, color=cols)
        ax_b.axhline(0, color="black", lw=0.8)
        ax_b.set_ylim(min(-0.3, min(vals) - 0.1), max(0.65, max(vals) + 0.1))
        ax_b.set_ylabel("BSD Slope -> AFM Slope R2")
        ax_b.set_title(f"{sid}: In-sample aligned vs. cross-fit slope R2", fontsize=10)
        ax_b.grid(True, axis="y", alpha=0.25)

        for c in range(3):
            axes[row, c].set_xticks([])
            axes[row, c].set_yticks([])

    fig.suptitle("CorrelateSafe Pillar 4 — Honest 4Q-BSD to AFM Audit (Tested Side Result Including Failure Modes)", fontsize=14, fontweight="bold", y=0.992)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_fig6_microstructure(
    samples: Dict[str, SampleBundle],
    micro_summaries: Dict[str, Dict[str, object]],
    micro_maps: Dict[str, np.ndarray],
    out_path: Path,
) -> Path:
    """Publication figure for Gap 1: Brass alpha/beta + 4096-ch point spectrum, Polymer LDPE/multi-kV/drift, Wire 60/700 um."""
    from matplotlib.colors import ListedColormap

    fig, axes = plt.subplots(2, 3, figsize=(16, 9.8))

    # [0,0] Brass alpha/beta + scratch/boundary/inclusion map
    cm_b = ListedColormap(["#d97706", "#2563eb", "#38bdf8", "#facc15", "#ef4444"])
    axes[0, 0].imshow(micro_maps["brass_phase_seg"], cmap=cm_b, vmin=0, vmax=4, interpolation="nearest")
    mb = micro_summaries["brass"]["raw_cube_alpha_beta"]
    axes[0, 0].set_title(
        f"Brass: alpha ({mb['alpha_cu_rich_area_frac']*100:.0f}%) vs beta ({mb['beta_zn_rich_area_frac']*100:.0f}%)\n+ Scratches (cyan) & Inclusion (red)",
        fontsize=9.5,
    )
    b_handles = [
        patches.Patch(color="#d97706", label="Cu-rich alpha"),
        patches.Patch(color="#2563eb", label="Zn-rich beta"),
        patches.Patch(color="#38bdf8", label="Scratch (topo)"),
        patches.Patch(color="#facc15", label="Phase boundary"),
        patches.Patch(color="#ef4444", label="Inclusion"),
    ]
    axes[0, 0].legend(handles=b_handles, loc="lower right", fontsize=7.5, framealpha=0.88)
    axes[0, 0].set_xticks([])
    axes[0, 0].set_yticks([])

    # [0,1] Brass 4096-ch high-res EDS point spectrum
    Ep = samples["brass"].spectral_cube.point_spectrum_energy_eV / 1000.0
    Cp = samples["brass"].spectral_cube.point_spectrum_counts
    m_e = (Ep >= 0.0) & (Ep <= 11.0)
    axes[0, 1].semilogy(Ep[m_e], np.maximum(Cp[m_e], 1.0), color="#1d4ed8", lw=1.2)
    for ev, lbl, y_pos in [
        (0.93, "Cu La", 5200),
        (1.01, "Zn La", 1600),
        (1.72, "Si Ka", 360),
        (8.04, "Cu Ka", 320),
        (8.63, "Zn Ka", 260),
    ]:
        axes[0, 1].axvline(ev, color="#dc2626", ls=":", alpha=0.55)
        axes[0, 1].text(ev + 0.14, y_pos, lbl, fontsize=8, color="#b91c1c", rotation=90 if ev > 5 else 0)
    pt_r = micro_summaries["brass"]["point_spectrum_4096ch"]["cu_ka_to_cuzn_ratio"]
    axes[0, 1].set_title(f"Brass 4096-Ch Point Spectrum (5 eV/bin)\nCu/(Cu+Zn)={pt_r:.3f} -> beta phase", fontsize=9.5)
    axes[0, 1].set_xlabel("Energy (keV)")
    axes[0, 1].set_ylabel("Counts (log)")
    axes[0, 1].grid(True, alpha=0.25)

    # [0,2] Polymer Fine LDPE domains vs Debris + multi-kV stats
    cm_p = ListedColormap(["#0f172a", "#334155", "#c084fc", "#facc15"])
    p_seg = micro_maps["polymer_fine_seg"]
    ys, xs = np.nonzero(p_seg > 0)
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
    axes[0, 2].imshow(p_seg[y0:y1, x0:x1], cmap=cm_p, vmin=0, vmax=3, interpolation="nearest")
    mp = micro_summaries["polymer"]
    ld = mp["fine_area_ldpe_domains"]
    mkv = mp["multi_kv_se_comparison"]
    axes[0, 2].set_title(
        f"Polymer Fine: {ld['domain_count']} LDPE Domains (d={ld['diameter_um_median']:.2f}um, prov. {ld['provisional_relative_stiffness_ratio_ldpe_over_ps']:.2f}x stiff)\nvs Debris (yellow) | 7.5kV SNR {mkv['snr_gain_7p5kV_over_15kV']:.1f}x > 15kV",
        fontsize=9.0,
    )
    p_handles = [
        patches.Patch(color="#334155", label="PS matrix"),
        patches.Patch(color="#c084fc", label="Soft LDPE (prov.)"),
        patches.Patch(color="#facc15", label="Surface debris"),
    ]
    axes[0, 2].legend(handles=p_handles, loc="lower right", fontsize=7.5, framealpha=0.88)
    axes[0, 2].set_xticks([])
    axes[0, 2].set_yticks([])

    # [1,0] Polymer Fine Non-Rigid AFM Quadrant Drift Plot
    ax_d = axes[1, 0]
    qvecs = mp.get("fine_area_nonrigid_quadrant_drift", [])
    q_pos = {"top_left": (-1, 1), "top_right": (1, 1), "bottom_left": (-1, -1), "bottom_right": (1, -1)}
    ax_d.axhline(0, color="#cbd5e1", lw=1)
    ax_d.axvline(0, color="#cbd5e1", lw=1)
    for qv in qvecs:
        qx, qy = q_pos.get(qv["quadrant"], (0, 0))
        dx_nm, dy_nm = qv["residual_dx_nm"], qv["residual_dy_nm"]
        ax_d.quiver(qx, qy, dx_nm / 450.0, -dy_nm / 450.0, angles="xy", scale_units="xy", scale=1.0, color="#ef4444", width=0.015)
        ax_d.plot(qx, qy, "o", color="#1d4ed8", ms=7)
        ax_d.text(qx, qy + 0.22, f"{qv['quadrant']}\n({dx_nm:+.0f}, {dy_nm:+.0f}) nm", ha="center", fontsize=8.2, fontweight="bold")
    ax_d.set_xlim(-2.0, 2.0)
    ax_d.set_ylim(-2.0, 2.0)
    ax_d.set_xticks([])
    ax_d.set_yticks([])
    max_q_nm = max((float(np.hypot(qv["residual_dx_nm"], qv["residual_dy_nm"])) for qv in qvecs), default=0.0)
    ax_d.set_title(f"Polymer Fine: 2x2 Quadrant Slow-Scan Drift\n(Max quadrant residual shift {max_q_nm:.0f} nm)", fontsize=9.2)

    # [1,1] Wire 60 um Cu / Nb3Sn / Ta segmentation
    cm_w60 = ListedColormap(["#0f172a", "#f59e0b", "#38bdf8", "#ef4444"])
    axes[1, 1].imshow(micro_maps["wire_60um_seg"], cmap=cm_w60, vmin=0, vmax=3, interpolation="nearest")
    mw = micro_summaries["wire"]
    f60 = mw["field_60um_microstructure"]
    f20 = mw["nested_20um_afm_phase_stats"]
    axes[1, 1].set_title(
        f"Wire 60um: {f60['distinct_filament_bundles_count']} Nb3Sn Bundles ({f60['nb3sn_filament_area_frac']*100:.0f}%), Cu ({f60['cu_matrix_area_frac']*100:.0f}%)\n20um AFM: Nb3Sn stands {f20['nb3sn_minus_cu_afm_height_step_nm']:+.0f} nm proud of Cu",
        fontsize=9.0,
    )
    w60_handles = [
        patches.Patch(color="#f59e0b", label="Cu matrix"),
        patches.Patch(color="#38bdf8", label="Nb3Sn filaments"),
        patches.Patch(color="#ef4444", label="Ta-enriched rim"),
    ]
    axes[1, 1].legend(handles=w60_handles, loc="lower right", fontsize=7.5, framealpha=0.88)
    axes[1, 1].set_xticks([])
    axes[1, 1].set_yticks([])

    # [1,2] Wire 700 um Macro Overview (Separate Wire11 — NOT registered to 60 um!)
    cm_w700 = ListedColormap(["#0f172a", "#64748b", "#f59e0b", "#38bdf8"])
    axes[1, 2].imshow(micro_maps["wire_700um_seg"], cmap=cm_w700, vmin=0, vmax=3, interpolation="nearest")
    ov = mw["overview_700um_macro_architecture"]
    axes[1, 2].set_title(
        f"Wire 700um Macro (Wire11 — Unregistered Separate Expt.)\nCu ({ov['cu_stabilizer_area_frac']*100:.0f}%), {ov['macro_subelement_clusters_count']} Nb3Sn clusters, Si/O/Al mount ({ov['aluminosilicate_mount_area_frac']*100:.0f}%)",
        fontsize=8.8,
    )
    w700_handles = [
        patches.Patch(color="#64748b", label="Si/O/Al mount"),
        patches.Patch(color="#f59e0b", label="Cu stabilizer"),
        patches.Patch(color="#38bdf8", label="Nb3Sn sub-elements"),
    ]
    axes[1, 2].legend(handles=w700_handles, loc="lower right", fontsize=7.5, framealpha=0.88)
    axes[1, 2].set_xticks([])
    axes[1, 2].set_yticks([])

    fig.suptitle("CorrelateSafe Microstructure, Multi-kV SEM, Piezo Drift & 700 um Macro Wire Analysis", fontsize=14, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96], h_pad=1.3)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def save_interactive_assets(
    samples: Dict[str, SampleBundle],
    alignments: Dict[str, AlignmentResult],
    stacks: Dict[str, AlignedStack],
    asset_dir: Path,
) -> Dict[str, Path]:
    """Export compact 500x500 PNG overlays for the interactive HTML swipe slider & live query canvas."""
    from PIL import Image

    asset_dir.mkdir(parents=True, exist_ok=True)
    out: Dict[str, Path] = {}

    def _save_rgb(name: str, rgb_float: np.ndarray) -> None:
        arr = (np.clip(rgb_float, 0.0, 1.0) * 255).astype(np.uint8)
        im = Image.fromarray(arr).resize((500, 500), Image.Resampling.BILINEAR)
        p = asset_dir / f"{name}.png"
        im.save(p, optimize=True)
        out[name] = p

    def _blend(base_gray: np.ndarray, overlay: np.ndarray, cmap_name: str, alpha: float = 0.55) -> np.ndarray:
        g = _norm01(base_gray)
        base_rgb = np.stack([g, g, g], axis=-1)
        m = np.isfinite(overlay)
        ov_n = _norm01(np.where(m, overlay, np.nan))
        cm = plt.get_cmap(cmap_name)(ov_n)[..., :3]
        res = base_rgb.copy()
        res[m] = (1.0 - alpha) * base_rgb[m] + alpha * cm[m]
        return res

    # 1. Swipe pair: Brass (shipped AFM vs CorrelateSafe aligned AFM)
    b_sem = samples["brass"].get("sem_se").array
    _save_rgb("swipe_brass_before", _blend(b_sem, samples["brass"].get("afm_trace_shipped_aligned").array, "magma", 0.58))
    _save_rgb("swipe_brass_after", _blend(b_sem, stacks["brass"].channels["afm_topo"], "magma", 0.58))

    # 2. Swipe pair: Polymer Fine (nominal stage placement vs CorrelateSafe aligned FIRE stiffness)
    pf_se = samples["polymer_fine"].get("sem_se_7p5kV").array
    pf_mask = samples["polymer_fine"].get("afm_nominal_overlap_mask").array > 0
    ys, xs = np.nonzero(pf_mask)
    ny0, nx0, nh, nw = int(ys.min()), int(xs.min()), int(ys.max() - ys.min() + 1), int(xs.max() - xs.min() + 1)
    from .attribution import _place_nested

    pf_fire_nom, _ = _place_nested(samples["polymer_fine"].get("fire_stiffness_trace").array, 1000, 1000, ny0, nx0, nh, nw)
    _save_rgb("swipe_polymer_before", _blend(pf_se, pf_fire_nom, "plasma", 0.60))
    _save_rgb("swipe_polymer_after", _blend(pf_se, stacks["polymer_fine"].channels["fire_stiffness"], "plasma", 0.60))

    # 3. Swipe pair: Wire 60 um Zoom (nominal SE+Nb EDS vs CorrelateSafe aligned SE+Nb EDS)
    w_se = _norm01(stacks["wire"].channels["sem_se"])
    w_nb_raw = _norm01(samples["wire"].get("eds_nb_60um").array)
    w_nb_aln = _norm01(stacks["wire"].channels["eds_nb"])
    _save_rgb("swipe_wire_before", np.stack([w_nb_raw, w_se, w_se], axis=-1)[200:700, 200:700])
    _save_rgb("swipe_wire_after", np.stack([w_nb_aln, w_se, w_se], axis=-1)[200:700, 200:700])

    # 4. Base SEM backgrounds for live interactive query canvas (all 4 samples)
    for sid in ("brass", "polymer_fine", "polymer_broad", "wire"):
        g = _norm01(stacks[sid].channels["sem_se"])
        _save_rgb(f"canvas_{sid}", np.stack([g, g, g], axis=-1))

    return out


def plot_fig7_drift_and_bsd_physics(
    drifts: Dict[str, DriftModelResult],
    bsd_results: Dict[str, BSDAuditResult],
    budgets: Dict[str, BudgetCurveResult],
    out_path: Path,
) -> Path:
    """Figure 7: LOQO-CV Non-Rigid Drift, BSD Band-Pass & Error Budget, Modality Ablations & Time Saved."""
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.8))

    # [0,0] LOQO-CV Drift Model Selection (Polymer Fine & Broad)
    ax = axes[0, 0]
    models = ["rigid", "slow_scan_y", "slow_scan_y_quad", "affine", "affine_y_quad"]
    mlbls = ["Rigid", "Y-Lin", "Y-Quad", "Affine", "Affine+Y²"]
    x = np.arange(len(models))
    w = 0.36
    pf_vals = [drifts["polymer_fine"].model_comparison[m]["loqo_zncc"] for m in models]
    pb_vals = [drifts["polymer_broad"].model_comparison[m]["loqo_zncc"] for m in models]
    ax.bar(x - w / 2, pf_vals, w, color="#2563eb", label=f"Polymer Fine ({drifts['polymer_fine'].scan_duration_min or 0:.1f} min)")
    ax.bar(x + w / 2, pb_vals, w, color="#10b981", label=f"Polymer Broad ({drifts['polymer_broad'].scan_duration_min or 0:.1f} min)")
    for i, (a, b) in enumerate(zip(pf_vals, pb_vals)):
        ax.text(i - w / 2, a + 0.015, f"{a:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        ax.text(i + w / 2, b + 0.015, f"{b:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(mlbls, fontsize=8.5)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("LOQO-CV ZNCC (optimistic, non-nested)")
    ax.set_title("Optimistic (non-nested) LOQO-CV ZNCC by model\n(the accept gate uses nested out-of-fold numbers only)")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="y", alpha=0.25)

    # [0,1] Polymer Fine 4x4 Measured vs Predicted Slow-Scan Creep Vector Field
    ax = axes[0, 1]
    pf_d = drifts["polymer_fine"]
    gv = pf_d.grid_vectors
    xs_v = np.array([v["x_norm"] for v in gv])
    ys_v = np.array([v["y_norm"] for v in gv])
    mdy = np.array([v["measured_dy_nm"] for v in gv])
    mdx = np.array([v["measured_dx_nm"] for v in gv])
    pdy = np.array([v["predicted_dy_nm"] for v in gv])
    pdx = np.array([v["predicted_dx_nm"] for v in gv])
    ax.quiver(xs_v, ys_v, mdx, -mdy, color="#ef4444", angles="xy", scale_units="xy", scale=1000.0, width=0.012, label="Measured 4x4 shift")
    ax.quiver(xs_v, ys_v, pdx, -pdy, color="#2563eb", angles="xy", scale_units="xy", scale=1000.0, width=0.008, alpha=0.85, label="Predicted affine+Y²")
    ax.scatter(xs_v, ys_v, c="#0f172a", s=16, zorder=5)
    ax.axhline(0, color="#cbd5e1", lw=0.8)
    ax.axvline(0, color="#cbd5e1", lw=0.8)
    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(1.15, -1.15)
    ax.set_xlabel("Fast-scan X (normalized)")
    ax.set_ylabel("Slow-scan Y (top -> bottom)")
    _ne = pf_d.nested_cv or {}
    _re = _ne.get("rigid_mean_err_nm") or float("nan")
    _se = _ne.get("selected_mean_err_nm") or float("nan")
    ax.set_title(f"Polymer Fine 4x4 Piezo/Thermal Creep Field\nNested out-of-fold err: {_re:.0f} -> {_se:.0f} nm")
    ax.legend(fontsize=7.8, loc="upper left")

    # [0,2] Spatial-Frequency Band-Pass 3D Height Accuracy (True physical wavelengths, NaN-aware)
    ax = axes[0, 2]
    sids_bsd = ["brass", "polymer_fine", "polymer_broad"]
    slbls = ["Brass", "Poly Fine\n(drift-fixed)", "Poly Broad\n(drift-fixed)"]
    xb = np.arange(len(sids_bsd))
    wb = 0.24
    fine_r = [bsd_results[s].frequency_bands["fine_band"]["fc_corr_r"] or 0.0 for s in sids_bsd]
    mid_fc = [bsd_results[s].frequency_bands["mid_band"]["fc_corr_r"] or 0.0 for s in sids_bsd]
    mid_sv = [bsd_results[s].frequency_bands["mid_band"]["saved_corr_r"] or 0.0 for s in sids_bsd]
    ax.bar(xb - wb, fine_r, wb, color="#94a3b8", label="Fine (<1.0 um) FC")
    ax.bar(xb, mid_fc, wb, color="#2563eb", label="Mid (1.0-5.0 um) FC")
    ax.bar(xb + wb, mid_sv, wb, color="#10b981", label="Mid (1.0-5.0 um) Saved BSD")
    for i in range(len(sids_bsd)):
        ax.text(i - wb, fine_r[i] + 0.02, f"{fine_r[i]:.2f}", ha="center", fontsize=7.5)
        ax.text(i, mid_fc[i] + 0.02, f"{mid_fc[i]:.2f}", ha="center", fontsize=7.5, fontweight="bold")
        ax.text(i + wb, mid_sv[i] + 0.02, f"{mid_sv[i]:.2f}", ha="center", fontsize=7.5, fontweight="bold")
    ax.set_xticks(xb)
    ax.set_xticklabels(slbls, fontsize=8.5)
    ax.set_ylim(0, 1.24)
    ax.set_ylabel("Height Correlation vs. True AFM (r)")
    ax.set_title("4Q-BSD Spatial-Frequency Band-Pass (NaN-Aware)\n(Physical cutoffs: 1.0 & 5.0 um)")
    ax.legend(fontsize=7.5, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # [1,0] Zero-Leakage BSD-Only Uncertainty Calibration (Top 20% vs Bottom 20% True AFM Error)
    ax = axes[1, 0]
    hi_e = [bsd_results[s].error_budget["bsd_only_uncertainty_top20_err_nm"] for s in sids_bsd]
    lo_e = [bsd_results[s].error_budget["bsd_only_uncertainty_bot20_err_nm"] for s in sids_bsd]
    enr = [bsd_results[s].error_budget["bsd_only_uncertainty_enrichment_x"] for s in sids_bsd]
    ax.bar(xb - 0.18, lo_e, 0.34, color="#10b981", label="Bottom-20% BSD Uncertainty")
    ax.bar(xb + 0.18, hi_e, 0.34, color="#ef4444", label="Top-20% BSD Uncertainty")
    for i in range(len(sids_bsd)):
        ax.text(i + 0.18, hi_e[i] + 0.4, f"{hi_e[i]:.1f}nm\n({enr[i]:.1f}x)", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#b91c1c")
        ax.text(i - 0.18, lo_e[i] + 0.3, f"{lo_e[i]:.1f}nm", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(xb)
    ax.set_xticklabels(slbls, fontsize=8.5)
    ax.set_ylim(0, max(hi_e) * 1.28)
    ax.set_ylabel("Out-of-Sample AFM Error (nm)")
    ax.set_title(f"Pure-BSD Uncertainty Calibration (n={len(sids_bsd)})\n(No AFM pixels in the uncertainty map; see JSON for cross-fit status)")
    ax.legend(fontsize=7.8, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # [1,1] Full Modality Ablation @ 20% Budget (all 4 samples)
    ax = axes[1, 1]
    s4 = ["brass", "polymer_fine", "polymer_broad", "wire"]
    s4_lbl = ["Brass", "Poly Fine", "Poly Broad", "Wire\n(SE survey)"]
    x4 = np.arange(len(s4))
    w4 = 0.20
    ab_grid = [budgets[s].ablation_at_20pct["uniform_grid"]["norm_recall_20pct"] * 100 for s in s4]
    ab_se = [budgets[s].ablation_at_20pct["se_only"]["norm_recall_20pct"] * 100 for s in s4]
    ab_bsd = [(budgets[s].ablation_at_20pct["bsd_only"]["norm_recall_20pct"] or 0.0) * 100 for s in s4]
    ab_cs = [budgets[s].ablation_at_20pct["correlatesafe"]["norm_recall_20pct"] * 100 for s in s4]
    ax.bar(x4 - 1.5 * w4, ab_grid, w4, color="#cbd5e1", label="Uniform Grid")
    ax.bar(x4 - 0.5 * w4, ab_se, w4, color="#f59e0b", label="SE-only")
    ax.bar(x4 + 0.5 * w4, ab_bsd, w4, color="#38bdf8", label="BSD-only (N/A Wire)")
    ax.bar(x4 + 1.5 * w4, ab_cs, w4, color="#2563eb", label="CorrelateSafe")
    ax.axhline(20.0, color="#64748b", ls=":", lw=1.0, label="Random (20%)")
    for i, val in enumerate(ab_cs):
        ax.text(i + 1.5 * w4, val + 2.0, f"{val:.0f}%", ha="center", fontsize=7.5, fontweight="bold", color="#1d4ed8")
    ax.set_xticks(x4)
    ax.set_xticklabels(s4_lbl, fontsize=8.5)
    ax.set_ylim(0, 126)
    ax.set_ylabel("NormRecall@20% Budget (%)")
    ax.set_title("Modality Ablation @ 20% Budget (point estimates)\n(2x2 block-bootstrap CIs in JSON, planner tab)")
    ax.legend(fontsize=7.1, ncol=2, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # [1,2] Real Instrument Time-to-Discovery & Time Saved (minutes)
    ax = axes[1, 2]
    cs_t = [budgets[s].acquisition_time_model["correlatesafe_20pct_min"] for s in s4]
    eq_t = [budgets[s].acquisition_time_model["equivalent_random_time_min"] for s in s4]
    spd = [budgets[s].acquisition_time_model["speedup_vs_random_x"] for s in s4]
    ax.bar(x4 - 0.18, eq_t, 0.34, color="#94a3b8", label="Blind Random Scan (same recall)")
    ax.bar(x4 + 0.18, cs_t, 0.34, color="#10b981", label="CorrelateSafe 20% + Survey")
    for i in range(len(s4)):
        ax.text(i + 0.18, cs_t[i] + 0.7, f"{cs_t[i]:.1f}m\n({spd[i]:.1f}x)", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#047857")
        ax.text(i - 0.18, eq_t[i] + 0.5, f"{eq_t[i]:.1f}m", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x4)
    ax.set_xticklabels(["Brass", "Poly Fine\n(FIRE)", "Poly Broad\n(FIRE)", "Wire\n(nominal)"], fontsize=8.2)
    ax.set_ylim(0, max(eq_t) * 1.28)
    ax.set_ylabel("Instrument Time (minutes)")
    ax.set_title("Time-to-Discovery Speedup vs. Blind Random\n(Wire = nominal; Polymer avoids full-field EDS)")
    ax.legend(fontsize=7.5, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("CorrelateSafe Physics Upgrades: Non-Rigid Drift, 4Q-BSD Error Budget, Ablations & Time Saved", fontsize=13.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96], h_pad=1.35)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def export_3d_surface_grids(
    stacks: Dict[str, AlignedStack],
    bsd_maps: Dict[str, Dict[str, np.ndarray]],
    grid_size: int = 40,
) -> Dict[str, Dict[str, object]]:
    """Export compact 40x40 AFM, 4Q-BSD Poisson 3D height, and BSD uncertainty grids for HTML5 3D viewer."""
    out: Dict[str, Dict[str, object]] = {}
    for sid in ("brass", "polymer_fine", "polymer_broad"):
        if sid not in stacks or sid not in bsd_maps or "fc_height_nm" not in bsd_maps[sid]:
            continue
        st = stacks[sid]
        m = st.masks["afm"]
        ys, xs = np.nonzero(m)
        if ys.size < 200:
            continue
        y0, y1 = int(ys.min()) + 20, int(ys.max()) - 20
        x0, x1 = int(xs.min()) + 20, int(xs.max()) - 20
        afm_nm = np.nan_to_num(st.channels["afm_topo_hp"][y0:y1, x0:x1] * 1000.0)
        fc_nm = np.nan_to_num(bsd_maps[sid]["fc_height_nm"][y0:y1, x0:x1])
        unc = np.nan_to_num(bsd_maps[sid]["bsd_uncertainty_map"][y0:y1, x0:x1])

        def _ds(arr: np.ndarray) -> List[List[float]]:
            z = nd.zoom(arr.astype(np.float32), (grid_size / arr.shape[0], grid_size / arr.shape[1]), order=1)
            return [[round(float(v), 2) for v in row] for row in z]

        z_lo, z_hi = np.percentile(afm_nm, [2, 98])
        out[sid] = {
            "grid_size": grid_size,
            "fov_um": round((x1 - x0) * st.pixel_size_um, 2),
            "z_min_nm": round(float(z_lo), 1),
            "z_max_nm": round(float(z_hi), 1),
            "afm_nm": _ds(afm_nm),
            "bsd_fc_nm": _ds(fc_nm),
            "bsd_uncertainty": _ds(unc),
        }
    return out
