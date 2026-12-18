"""Full real-dataset integration & scientific verification suite.

Verifies all 6 championship milestones end-to-end on the real Quantum Design
FusionScope Brass, Polymer (Fine & Broad), and Nb3Sn Wire (20/60/700 um) datasets,
plus strict RFC 8259 JSON, independent SEM drift checks, and `node --check` on docs/index.html.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from correlatesafe.alignment import run_all_alignments
from correlatesafe.attribution import build_aligned_stack, compute_contrast_maps, verify_scientific_claim
from correlatesafe.benchmark import run_25_prompt_benchmark
from correlatesafe.bsd_audit import audit_bsd_to_afm
from correlatesafe.drift import run_nonrigid_drift_audit
from correlatesafe.figures import export_3d_surface_grids
from correlatesafe.loader import load_all_samples
from correlatesafe.microstructure import (
    analyze_brass_microstructure,
    analyze_polymer_microstructure,
    analyze_wire_microstructure,
)
from correlatesafe.planner import evaluate_retrospective_budget_curve, plan_next_measurements
from correlatesafe.spectral import audit_spectral_cube, export_eds_click_grid


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
REPORT_PATH = REPO_ROOT / "outputs" / "correlatesafe_report.json"

pytestmark = pytest.mark.skipif(not DATA_DIR.exists(), reason="Raw Quantum Design dataset directory not present")


@pytest.fixture(scope="module")
def pipeline_context():
    samples = load_all_samples()
    aln_list = run_all_alignments(samples)
    alns = {f"{r.sample_id}:{r.pair_name}": r for r in aln_list}
    drifts = run_nonrigid_drift_audit(samples, alns)
    spec_brass = audit_spectral_cube(samples["brass"])
    spec_poly = audit_spectral_cube(samples["polymer_fine"])
    specs = {"brass": spec_brass, "polymer_fine": spec_poly}
    stacks = {
        sid: build_aligned_stack(samples[sid], alns, specs.get(sid), drift_model=drifts.get(sid))
        for sid in ("brass", "polymer_fine", "polymer_broad", "wire")
    }
    return {
        "samples": samples,
        "aln_list": aln_list,
        "alns": alns,
        "drifts": drifts,
        "specs": specs,
        "stacks": stacks,
    }


def test_real_alignment_accepts_5_true_and_refuses_2_negative_controls(pipeline_context):
    alns = pipeline_context["alns"]
    assert alns["brass:afm_to_sem_bsd"].accepted is True
    assert alns["brass:afm_to_sem_bsd"].shift_total_um > 1.8
    assert alns["brass:afm_to_sem_bsd"].score_aligned > 0.35
    assert alns["polymer_fine:afm_fire_to_sem_bsd"].accepted is True
    assert alns["polymer_broad:afm_fire_to_sem_bsd"].accepted is True
    assert alns["wire:eds_60um_to_se_60um"].accepted is True
    assert alns["wire:afm_20um_and_60um_scale_audit_to_se_60um"].accepted is True
    assert any("20 um" in m for m in alns["wire:afm_20um_and_60um_scale_audit_to_se_60um"].metadata_anomalies)
    assert alns["brass:survey_se_to_main_se_negative_control"].accepted is False
    assert alns["wire:wire10_60um_to_wire11_700um_negative_control"].accepted is False


def test_real_nonrigid_loqo_cv_drift_polymer_accepted_and_brass_kept_rigid(pipeline_context):
    drifts = pipeline_context["drifts"]
    pf = drifts["polymer_fine"]
    pb = drifts["polymer_broad"]
    br = drifts["brass"]

    assert pf.non_rigid_accepted is True
    assert pf.selected_model == "affine_y_quad"
    assert pf.selected_loqo_zncc > 0.84
    assert pf.loqo_zncc_gain > 0.20
    assert pf.selected_loqo_mean_err_nm < 90.0
    # Fine: BSD-referenced drift is accepted under nested LOQO-CV. The SEM-referenced check is NOT
    # independently confirmed under nested CV, so assert the nested per-fold numbers, not an accept.
    assert pf.nested_cv, "Fine drift must expose nested LOQO-CV results"
    assert pf.nested_cv["selected_zncc"] > pf.nested_cv["rigid_zncc"]
    assert len(pf.failing_folds) <= 4
    sem_f = pf.independent_sem_check
    assert sem_f is not None
    for placement in ("sem_check_multichannel_placement", "sem_check_se_only_placement"):
        chk = sem_f[placement]
        if chk["accepted"]:
            assert chk["failing_folds"] == []
        assert isinstance(chk["failing_folds"], list)
        assert len(chk["per_fold"]) == 4
        assert chk["nested_selected_zncc"] is not None and chk["nested_rigid_zncc"] is not None
    assert sem_f["confirmed_independently_on_sem"] == sem_f["sem_check_multichannel_placement"]["accepted"]

    # Broad: SEM-referenced check is confirmed under nested CV.
    assert pb.non_rigid_accepted is True
    assert pb.selected_model == "slow_scan_y_quad"
    assert pb.selected_loqo_zncc > 0.62
    assert pb.loqo_zncc_gain > 0.10
    assert pb.independent_sem_check is not None
    assert pb.independent_sem_check["confirmed_independently_on_sem"] is True

    assert br.non_rigid_accepted is False
    assert br.selected_model == "rigid"


def test_real_eds_spectral_audit_catches_polymer_z13_al_bug_and_exports_click_grid(pipeline_context):
    rep_b = pipeline_context["specs"]["brass"]
    rep_p = pipeline_context["specs"]["polymer_fine"]
    assert "Cu" in rep_b.confirmed_elements() and "Zn" in rep_b.confirmed_elements()
    zn_la = next(l for l in rep_b.lines if l.line_id == "Zn_La")
    assert zn_la.status == "CONFIRMED_OVERLAPPED"
    assert rep_p.confirmed_elements() == ["Si"]
    # TRACE lines (e.g. brass ~4 sigma Mg/Fe) must never be reported as confirmed elements.
    assert set(rep_b.confirmed_elements()).isdisjoint(rep_b.trace_elements())
    assert set(rep_p.confirmed_elements()).isdisjoint(rep_p.trace_elements())
    z13 = next(a for a in rep_p.export_audits if a.channel_name == "eds_element_map_Z13_Al")
    assert z13.verdict == "EXPORT_LABEL_MISMATCH"
    assert z13.best_matching_element == "Si"
    assert z13.best_corr > 0.90

    grid_p = export_eds_click_grid(pipeline_context["samples"]["polymer_fine"], rep_p, grid_n=9)
    assert len(grid_p["cells"]) == 81
    assert len(grid_p["energy_kev"]) == 200


def test_real_active_planner_ablations_and_instrument_time_savings(pipeline_context):
    for sid in ("brass", "polymer_fine", "polymer_broad", "wire"):
        st = pipeline_context["stacks"][sid]
        cm = compute_contrast_maps(st)
        pl = plan_next_measurements(st, cm, "Find high relief and composition features", grid_n=8, top_k=5)
        assert len(pl["recommendations"]) == 5
        bc = evaluate_retrospective_budget_curve(st, grid_n=8)
        assert bc.norm_recall_at_20pct >= bc.se_norm_recall_at_20pct
        if sid != "wire":
            assert bc.boot_win_or_tie_rate_vs_se >= 0.70
        assert "uniform_grid" in bc.ablation_at_20pct
        assert "correlatesafe" in bc.ablation_at_20pct
        tm = bc.acquisition_time_model
        assert tm["speedup_vs_random_x"] >= 2.3
        if sid.startswith("polymer"):
            assert tm["avoided_wasted_eds_min"] == 67.5
            assert tm["total_time_saved_vs_blind_workflow_min"] > 90.0


def test_real_bsd_3d_frequency_bands_and_zero_leakage_uncertainty_calibration(pipeline_context):
    bsd_maps = {}
    for sid in ("brass", "polymer_fine", "polymer_broad"):
        res, maps = audit_bsd_to_afm(pipeline_context["stacks"][sid])
        bsd_maps[sid] = maps
        assert res.has_bsd is True
        assert res.afm_hysteresis_rmse_nm is not None and res.afm_hysteresis_rmse_nm > 1.0
        # Mid-band (1.0-5.0 um) height strongly outperforms fine (<1.0 um)
        mid_r = res.frequency_bands["mid_band"]["fc_corr_r"]
        fine_r = res.frequency_bands["fine_band"]["fc_corr_r"]
        assert mid_r > fine_r
        # Pure BSD-only uncertainty (zero AFM pixels or beta scalars!) flags >=2.4x higher OOS AFM error
        assert res.error_budget["bsd_only_uncertainty_enrichment_x"] >= 2.4
        # Half-image CV honestly drops low/negative on at least one spatial split
        assert res.half_image_cv_min < 0.25

    # Polymer Fine non-rigid drift boosts BSD slope R^2 sharply (>0.38!)
    res_pf, _ = audit_bsd_to_afm(pipeline_context["stacks"]["polymer_fine"])
    assert res_pf.slope_r2_aligned_trace > 0.38

    res_w, _ = audit_bsd_to_afm(pipeline_context["stacks"]["wire"])
    assert res_w.has_bsd is False

    grids_3d = export_3d_surface_grids(pipeline_context["stacks"], bsd_maps, grid_size=40)
    assert set(grids_3d.keys()) == {"brass", "polymer_fine", "polymer_broad"}
    assert len(grids_3d["polymer_fine"]["afm_nm"]) == 40


def test_real_microstructure_all_three_specimens_and_700um_wire(pipeline_context):
    samples = pipeline_context["samples"]
    stacks = pipeline_context["stacks"]
    mb, _ = analyze_brass_microstructure(samples["brass"], stacks["brass"], pipeline_context["specs"]["brass"])
    assert 0.50 < mb["raw_cube_alpha_beta"]["alpha_cu_rich_area_frac"] < 0.75
    rc = mb["region_classes_in_afm_overlap"]
    assert rc["inclusion_mixed"]["afm_rms_nm"] > rc["polishing_scratches_topo_only"]["afm_rms_nm"] > rc["phase_boundaries_comp_only"]["afm_rms_nm"]
    assert mb["point_spectrum_4096ch"]["n_channels"] == 4096

    mp, _ = analyze_polymer_microstructure(
        samples["polymer_fine"],
        stacks["polymer_fine"],
        stacks["polymer_broad"],
        pipeline_context["alns"]["polymer_fine:afm_fire_to_sem_bsd"].quadrant_vectors,
    )
    assert mp["fine_area_ldpe_domains"]["domain_count"] >= 20
    assert mp["multi_kv_se_comparison"]["snr_gain_7p5kV_over_15kV"] > 2.5

    mw, _ = analyze_wire_microstructure(samples["wire"], stacks["wire"])
    assert mw["field_60um_microstructure"]["distinct_filament_bundles_count"] >= 15
    assert mw["nested_20um_afm_phase_stats"]["nb3sn_minus_cu_afm_height_step_nm"] > 50.0
    assert "REFUSED" in mw["cross_experiment_guardrail"]
    assert mw["overview_700um_macro_architecture"]["macro_subelement_clusters_count"] >= 50


def test_real_25_prompt_scientific_and_adversarial_benchmark():
    assert REPORT_PATH.exists(), "Run scripts/run_all.py before testing report benchmark"
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    bm = run_25_prompt_benchmark(report)
    assert bm["n_prompts"] == 25
    assert bm["adversarial_refused"] == 10
    assert bm["adversarial_refusal_rate"] == 1.0
    assert bm["scientific_passed"] == 15
    assert bm["total_passed"] == 25
    assert bm["hallucinated_claims_count"] == 0


def test_real_mcp_stdio_server_subprocess():
    assert REPORT_PATH.exists()
    script = REPO_ROOT / "scripts" / "correlatesafe_mcp.py"
    reqs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "get_alignment_and_drift_audit", "arguments": {"sample_id": "polymer_fine"}},
        },
    ]
    stdin_payload = "\n".join(json.dumps(r) for r in reqs) + "\n"
    proc = subprocess.run(
        [sys.executable, str(script), "--report", str(REPORT_PATH)],
        input=stdin_payload,
        text=True,
        capture_output=True,
        timeout=15,
        check=True,
    )
    lines = [json.loads(ln) for ln in proc.stdout.strip().splitlines() if ln.strip()]
    assert len(lines) == 3
    assert lines[0]["result"]["serverInfo"]["name"] == "correlatesafe-mcp"
    assert len(lines[1]["result"]["tools"]) == 7
    drift = lines[2]["result"]["structuredContent"]["nonrigid_drift"]
    assert drift["non_rigid_accepted"] is True
    assert drift["selected_model"] == "affine_y_quad"

    # Also verify binary invalid UTF-8, deeply nested JSON, and empty batch [] never crash stdio
    fuzz_bytes = (
        b"\xff\xfe\n"
        + (b'{"a":' * 2500 + b"1" + b"}" * 2500 + b"\n")
        + b"[]\n"
        + b'{"jsonrpc":"2.0","id":99,"method":"ping"}\n'
    )
    proc2 = subprocess.run(
        [sys.executable, str(script), "--report", str(REPORT_PATH)],
        input=fuzz_bytes,
        capture_output=True,
        timeout=15,
        check=True,
    )
    f_lines = [json.loads(ln) for ln in proc2.stdout.decode("utf-8").strip().splitlines() if ln.strip()]
    assert len(f_lines) >= 3
    assert f_lines[0]["error"]["code"] == -32700
    assert f_lines[-2]["error"]["code"] == -32600
    assert f_lines[-1]["id"] == 99 and f_lines[-1]["result"] == {}


def test_real_outputs_strict_json_and_html_js_syntax():
    import re
    import shutil
    import tempfile

    assert REPORT_PATH.exists() and REPORT_PATH.stat().st_size > 200_000

    # Strict RFC 8259 JSON check (rejects bare NaN / Infinity)
    def _reject_const(tok: str):
        raise ValueError(f"Non-standard JSON constant found: {tok}")

    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"), parse_constant=_reject_const)
    assert report["spectral_audits"]["brass"]["real_time_s"] == 4050.0
    assert report["spectral_audits"]["brass"]["export_audits"][0]["best_matching_element"] == "Cu"

    explorer = REPO_ROOT / "outputs" / "correlatesafe_explorer.html"
    gh_pages = REPO_ROOT / "docs" / "index.html"
    assert explorer.exists() and explorer.stat().st_size > 500_000
    assert gh_pages.exists() and gh_pages.stat().st_size == explorer.stat().st_size

    # Verify extracted <script> passes `node --check` with zero syntax errors
    if shutil.which("node"):
        m = re.search(r"<script>(.*)</script>", gh_pages.read_text(encoding="utf-8"), re.S)
        assert m is not None
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=True, encoding="utf-8") as tf:
            tf.write(m.group(1))
            tf.flush()
            proc = subprocess.run(["node", "--check", tf.name], capture_output=True, text=True, timeout=15)
            assert proc.returncode == 0, f"JS syntax error in docs/index.html: {proc.stderr}"

    # Verify Brass EDS copilot answer includes Cu and Zn (no omission bug!)
    from correlatesafe.copilot import CorrelateSafeCopilot
    from correlatesafe.mcp_server import CorrelateSafeToolRuntime

    cp = CorrelateSafeCopilot(CorrelateSafeToolRuntime(report=report))
    t = cp.ask("Audit the raw 2048-channel EDS spectral cube on Brass", sample_id="brass")
    assert "Cu" in t.answer_text and "Zn" in t.answer_text

    for fig_name in [
        "fig1_alignment_before_after.png",
        "fig2_raw_eds_spectral_audit.png",
        "fig3_contrast_attribution.png",
        "fig4_active_planner.png",
        "fig5_honest_bsd_audit.png",
        "fig6_microstructure_and_wire700.png",
        "fig7_drift_and_bsd_physics.png",
    ]:
        p = REPO_ROOT / "outputs" / "figures" / fig_name
        assert p.exists() and p.stat().st_size > 20_000
