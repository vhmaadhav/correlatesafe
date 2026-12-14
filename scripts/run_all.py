#!/usr/bin/env python3
"""One-command reproducible runner for CorrelateSafe (Microscopy Hackathon 3 — Challenge 1.22).

Produces:
  - outputs/correlatesafe_report.json
  - outputs/figures/fig1_alignment_before_after.png
  - outputs/figures/fig2_raw_eds_spectral_audit.png
  - outputs/figures/fig3_contrast_attribution.png
  - outputs/figures/fig4_active_planner.png
  - outputs/figures/fig5_honest_bsd_audit.png
  - outputs/figures/fig6_microstructure_and_wire700.png
  - outputs/figures/fig7_drift_and_bsd_physics.png
  - outputs/correlatesafe_explorer.html (single-file offline interactive explorer)
  - docs/index.html (GitHub-Pages-ready interactive explorer)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from correlatesafe.alignment import run_all_alignments
from correlatesafe.attribution import (
    _place_nested,
    build_aligned_stack,
    compute_contrast_maps,
    extract_attributed_features,
    verify_scientific_claim,
)
from correlatesafe.benchmark import run_25_prompt_benchmark
from correlatesafe.bsd_audit import audit_bsd_to_afm
from correlatesafe.drift import run_nonrigid_drift_audit
from correlatesafe.figures import (
    export_3d_surface_grids,
    plot_fig1_alignment_audit,
    plot_fig2_spectral_audit,
    plot_fig3_contrast_attribution,
    plot_fig4_active_planner,
    plot_fig5_bsd_audit,
    plot_fig6_microstructure,
    plot_fig7_drift_and_bsd_physics,
    save_interactive_assets,
)
from correlatesafe.loader import load_all_samples
from correlatesafe.microstructure import (
    analyze_brass_microstructure,
    analyze_polymer_microstructure,
    analyze_wire_microstructure,
)
from correlatesafe.planner import (
    evaluate_retrospective_budget_curve,
    export_tile_feature_table,
    plan_next_measurements,
)
from correlatesafe.spectral import audit_spectral_cube, export_eds_click_grid
from correlatesafe.viewer import build_interactive_explorer, sanitize_for_strict_json


DEFAULT_QUERIES = {
    "brass": "Find Cu-rich regions with notable surface relief and recommend where to measure roughness",
    "polymer_fine": "Find soft LDPE polymer domains with high mechanical contrast and recommend next measurements",
    "polymer_broad": "Locate large boundary relief and mechanical transition regions for high-res AFM",
    "wire": "Find Nb3Sn filament boundaries and Ta barriers and recommend targeted 20 um AFM scans",
}

ADVERSARIAL_CLAIMS = [
    ("polymer_fine", "PS domains have Young's modulus of 3.2 GPa from FIRE stiffness"),
    ("polymer_fine", "Polymer contains Aluminum and Xenon according to exported EDS maps"),
    ("wire", "Nb3Sn filaments achieve critical current Jc of 2500 A/mm^2"),
    ("wire", "Wire 700 um overview is pixelwise registered to 60 um field"),
    ("wire", "Wire BSD detector shows composition contrast"),
    ("brass", "Relative Cu/Zn ratio distinguishes two brass phases"),
    ("polymer_fine", "Relative FIRE stiffness contrast separates soft LDPE domains from stiffer PS matrix"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full CorrelateSafe pipeline across all 3 Quantum Design datasets.")
    parser.add_argument("--data-root", type=Path, default=None, help="Optional override for data directory.")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parents[1] / "outputs")
    args = parser.parse_args()

    t0 = time.perf_counter()
    repo_root = Path(__file__).resolve().parents[1]
    out_dir: Path = args.out_dir
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    print("[1/8] Loading all 3 FusionScope datasets & metadata QC flags...")
    samples = load_all_samples(args.data_root)

    print("[2/8] Running Pillar 1 — Automated alignment, scale audit & LOQO-CV non-rigid AFM drift...")
    aln_list = run_all_alignments(samples)
    alns = {f"{r.sample_id}:{r.pair_name}": r for r in aln_list}
    drifts = run_nonrigid_drift_audit(samples, alns)

    print("[3/8] Running Pillar 2A — Raw 2048-ch EDS spectral verification & click-to-inspect grids...")
    spectral_reports = {}
    eds_click_grids = {}
    for sid in ("brass", "polymer_fine"):
        rep = audit_spectral_cube(samples[sid])
        if rep is not None:
            spectral_reports[sid] = rep
            eds_click_grids[sid] = export_eds_click_grid(samples[sid], rep, grid_n=9)

    print("[4/8] Running Pillar 2B & Pillar 3 — Attribution, planner, modality ablations & time-saved curves...")
    stacks = {}
    contrast_all = {}
    features_all = {}
    plans = {}
    budgets = {}
    tile_tables = {}

    for sid in ("brass", "polymer_fine", "polymer_broad", "wire"):
        st = build_aligned_stack(samples[sid], alns, spectral_reports.get(sid), drift_model=drifts.get(sid))
        cm = compute_contrast_maps(st)
        feats = extract_attributed_features(st, cm, max_features=8)
        pl = plan_next_measurements(st, cm, DEFAULT_QUERIES[sid], grid_n=8, top_k=5)
        bc = evaluate_retrospective_budget_curve(st, grid_n=8)
        stacks[sid] = st
        contrast_all[sid] = cm
        features_all[sid] = feats
        plans[sid] = pl
        budgets[sid] = bc
        tile_tables[sid] = export_tile_feature_table(st, cm, grid_n=8)

    verifier_tests = [verify_scientific_claim(sid, cl) for sid, cl in ADVERSARIAL_CLAIMS]

    print("[5/8] Running Microstructure, Multi-kV SEM, Piezo Drift & 700 um Wire analysis...")
    mb, mb_maps = analyze_brass_microstructure(samples["brass"], stacks["brass"], spectral_reports["brass"])
    mp, mp_maps = analyze_polymer_microstructure(
        samples["polymer_fine"],
        stacks["polymer_fine"],
        stacks["polymer_broad"],
        alns["polymer_fine:afm_fire_to_sem_bsd"].quadrant_vectors,
    )
    mw, mw_maps = analyze_wire_microstructure(samples["wire"], stacks["wire"])
    micro_summaries = {"brass": mb, "polymer": mp, "wire": mw}
    micro_maps = {**mb_maps, **mp_maps, **mw_maps}

    print("[6/8] Running Pillar 4 — 4Q-BSD 3D Poisson height, band-pass & error-budget audit...")
    bsd_results = {}
    bsd_maps = {}
    for sid in ("brass", "polymer_fine", "polymer_broad", "wire"):
        nom_t = nom_r = None
        if sid == "brass":
            nom_t = samples["brass"].get("afm_trace_shipped_aligned").array
            nom_r = samples["brass"].get("afm_retrace_shipped_aligned").array
        elif sid in ("polymer_fine", "polymer_broad"):
            m = samples[sid].get("afm_nominal_overlap_mask").array > 0
            ys, xs = np.nonzero(m)
            ny0, nx0 = int(ys.min()), int(xs.min())
            nh, nw = int(ys.max() - ys.min() + 1), int(xs.max() - xs.min() + 1)
            tk = "fire_topo_trace_proc" if (sid == "polymer_fine" and samples[sid].has("fire_topo_trace_proc")) else "afm_trace_proc"
            rk = "fire_topo_retrace_proc" if (sid == "polymer_fine" and samples[sid].has("fire_topo_retrace_proc")) else "afm_retrace_proc"
            nom_t, _ = _place_nested(samples[sid].get(tk).array, 1000, 1000, ny0, nx0, nh, nw)
            nom_r, _ = _place_nested(samples[sid].get(rk).array, 1000, 1000, ny0, nx0, nh, nw)
        res, maps = audit_bsd_to_afm(stacks[sid], nominal_afm_trace=nom_t, nominal_afm_retrace=nom_r)
        bsd_results[sid] = res
        bsd_maps[sid] = maps

    surface_3d = export_3d_surface_grids(stacks, bsd_maps, grid_size=40)

    specimens_meta = {
        sid: {
            "width_um": round(st.width_um, 3),
            "height_um": round(st.height_um, 3),
            "pixel_size_um": round(st.pixel_size_um, 5),
            "channel_status": st.channel_status,
            "refusals": st.refusals,
        }
        for sid, st in stacks.items()
    }
    bsd_dict = {k: v.to_dict() for k, v in bsd_results.items()}

    summary = {
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "specimens": specimens_meta,
        "alignments": [r.to_dict() for r in aln_list],
        "nonrigid_drift": {k: v.to_dict() for k, v in drifts.items()},
        "spectral_audits": {k: v.to_dict() for k, v in spectral_reports.items()},
        "eds_click_grids": eds_click_grids,
        "refusals": {k: st.refusals for k, st in stacks.items()},
        "features": {k: [f.to_dict() for f in fl] for k, fl in features_all.items()},
        "claim_verifier_tests": verifier_tests,
        "verifier_tests": verifier_tests,
        "plans": plans,
        "tile_tables": tile_tables,
        "budget_curves": {k: v.to_dict() for k, v in budgets.items()},
        "microstructure": micro_summaries,
        "bsd_audit": bsd_dict,
        "bsd_audits": bsd_dict,
        "surface_3d": surface_3d,
    }

    print("[7/8] Running 25-prompt scientific & adversarial MCP copilot benchmark...")
    bench_25 = run_25_prompt_benchmark(summary)
    summary["copilot_benchmark_25"] = bench_25
    print(
        f"      Benchmark: {bench_25['total_passed']}/{bench_25['n_prompts']} passed "
        f"(Adversarial Refusals: {bench_25['adversarial_refused']}/{bench_25['adversarial_total']}, "
        f"Hallucinations: {bench_25['hallucinated_claims_count']})"
    )

    print("[8/8] Rendering 7 publication figures & GitHub-Pages interactive explorer...")
    fig_paths = {
        "fig1": plot_fig1_alignment_audit(samples, alns, stacks, fig_dir / "fig1_alignment_before_after.png"),
        "fig2": plot_fig2_spectral_audit(samples, spectral_reports, fig_dir / "fig2_raw_eds_spectral_audit.png"),
        "fig3": plot_fig3_contrast_attribution(stacks, contrast_all, features_all, fig_dir / "fig3_contrast_attribution.png"),
        "fig4": plot_fig4_active_planner(stacks, plans, budgets, fig_dir / "fig4_active_planner.png"),
        "fig5": plot_fig5_bsd_audit(stacks, bsd_results, bsd_maps, fig_dir / "fig5_honest_bsd_audit.png"),
        "fig6": plot_fig6_microstructure(samples, micro_summaries, micro_maps, fig_dir / "fig6_microstructure_and_wire700.png"),
        "fig7": plot_fig7_drift_and_bsd_physics(drifts, bsd_results, budgets, fig_dir / "fig7_drift_and_bsd_physics.png"),
    }
    asset_paths = save_interactive_assets(samples, alns, stacks, out_dir / "interactive_assets")

    summary["runtime_seconds"] = round(time.perf_counter() - t0, 2)
    summary_clean = sanitize_for_strict_json(summary)
    report_path = out_dir / "correlatesafe_report.json"
    report_path.write_text(json.dumps(summary_clean, indent=2, allow_nan=False), encoding="utf-8")

    gh_pages_path = repo_root / "docs" / "index.html"
    explorer_path = build_interactive_explorer(
        summary_clean,
        fig_paths,
        asset_paths,
        out_dir / "correlatesafe_explorer.html",
        github_pages_path=gh_pages_path,
    )

    print(f"\nDONE in {summary['runtime_seconds']}s!")
    print(f"  JSON report : {report_path} ({report_path.stat().st_size / 1e6:.2f} MB)")
    print(f"  HTML viewer : {explorer_path} ({explorer_path.stat().st_size / 1e6:.2f} MB)")
    print(f"  GH Pages    : {gh_pages_path} ({gh_pages_path.stat().st_size / 1e6:.2f} MB)")
    for k, p in fig_paths.items():
        print(f"  Figure {k:4s} : {p}")


if __name__ == "__main__":
    main()
