"""Synthetic ground-truth physics, spectral, MCP, and copilot unit tests.

These tests use exact analytical / synthetic phantoms and require ZERO access
to the 705 MB FusionScope raw dataset — allowing GitHub Actions CI and external
reviewers to prove every mathematical and protocol guarantee independently.
"""

from __future__ import annotations

import json
import numpy as np
import pytest
from scipy import ndimage as nd

from correlatesafe.alignment import _fft_match_with_psr, _quadrant_stability
from correlatesafe.attribution import verify_scientific_claim
from correlatesafe.bsd_audit import frankot_chellappa
from correlatesafe.copilot import CorrelateSafeCopilot
from correlatesafe.drift import (
    DriftModelResult,
    fit_and_validate_drift_from_arrays,
    warp_roi_with_drift,
)
from correlatesafe.loader import ChannelData, SampleBundle, SpectralCube
from correlatesafe.mcp_server import CorrelateSafeToolRuntime, handle_jsonrpc_message
from correlatesafe.spectral import audit_spectral_cube
from correlatesafe.valency_client import load_token_from_env, parse_mcp_http_body


def _make_textured_image(shape=(600, 600), seed=7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.normal(0.0, 1.0, size=shape).astype(np.float32)
    # Multi-scale blobs mimicking microscopy surface features
    img = nd.gaussian_filter(base, 3.0) + 0.7 * nd.gaussian_filter(base, 9.0)
    return ((img - img.mean()) / (img.std() + 1e-9)).astype(np.float32)


def test_synthetic_rigid_shift_recovery_exact():
    ref = _make_textured_image((500, 500), seed=11)
    true_y0, true_x0 = 137, 163
    tpl = ref[true_y0 : true_y0 + 220, true_x0 : true_x0 + 220].copy()
    # Add light realistic detector noise
    rng = np.random.default_rng(12)
    tpl_noisy = tpl + rng.normal(0.0, 0.15, size=tpl.shape).astype(np.float32)

    pk, psr, iy, ix, _ = _fft_match_with_psr(ref, tpl_noisy, nom_y=120, nom_x=140)
    spread, _, _, _ = _quadrant_stability(ref, tpl_noisy, iy, ix)
    assert iy == true_y0
    assert ix == true_x0
    assert pk > 0.90
    assert psr > 15.0
    assert spread < 1.0


def test_synthetic_negative_control_uncorrelated_noise_rejected():
    ref = _make_textured_image((420, 420), seed=21)
    tpl = _make_textured_image((200, 200), seed=99)  # Completely independent field
    pk, psr, iy, ix, _ = _fft_match_with_psr(ref, tpl)
    spread, _, _, _ = _quadrant_stability(ref, tpl, iy, ix)
    assert pk < 0.35
    assert spread > 4.0


def test_synthetic_slow_scan_quadratic_drift_recovered_and_validated():
    ref = _make_textured_image((600, 600), seed=31)
    y0, x0, nh, nw = 100, 100, 360, 360
    yy, xx = np.mgrid[0:nh, 0:nw].astype(np.float64)
    yn = yy / nh * 2.0 - 1.0
    xn = xx / nw * 2.0 - 1.0
    # Inject realistic nonlinear slow-scan AFM piezo creep (up to ~10 px = 400 nm)
    true_dy = 1.2 + 4.8 * yn + 3.2 * (yn ** 2)
    true_dx = 0.5 + 2.4 * yn + 0.6 * xn
    tpl = nd.map_coordinates(ref, [y0 + yy + true_dy, x0 + xx + true_dx], order=1, mode="nearest").astype(np.float32)

    res = fit_and_validate_drift_from_arrays(
        ref=ref,
        tpl=tpl,
        y0=y0,
        x0=x0,
        pixel_size_um=0.04,
        sample_id="synth_polymer",
        channel_used="synth_topo",
        scan_duration_min=33.3,
    )
    assert res.non_rigid_accepted is True
    assert res.selected_model in ("slow_scan_y_quad", "affine_y_quad")
    assert res.selected_loqo_zncc > 0.95
    assert res.loqo_zncc_gain > 0.15
    assert res.selected_loqo_mean_err_nm < 25.0
    assert res.quadrants_improved == 4


def test_synthetic_zero_drift_keeps_rigid():
    ref = _make_textured_image((520, 520), seed=41)
    y0, x0, nh, nw = 90, 90, 320, 320
    tpl = ref[y0 : y0 + nh, x0 : x0 + nw].copy()
    res = fit_and_validate_drift_from_arrays(
        ref=ref,
        tpl=tpl,
        y0=y0,
        x0=x0,
        pixel_size_um=0.03,
        sample_id="synth_stiff",
        channel_used="synth_topo",
    )
    assert res.non_rigid_accepted is False
    assert res.selected_model == "rigid"


def test_synthetic_warp_roi_round_trip():
    ref = _make_textured_image((420, 420), seed=51)
    y0, x0, nh, nw = 60, 60, 280, 280
    yy, xx = np.mgrid[0:nh, 0:nw].astype(np.float64)
    yn = yy / nh * 2.0 - 1.0
    true_dy = 3.5 * yn + 2.0 * (yn ** 2)
    true_dx = 1.8 * yn
    warped_tpl = nd.map_coordinates(ref, [y0 + yy + true_dy, x0 + xx + true_dx], order=1, mode="nearest").astype(np.float32)

    drift = DriftModelResult(
        sample_id="synth",
        channel_used="topo",
        selected_model="slow_scan_y_quad",
        non_rigid_accepted=True,
        pixel_size_um=0.04,
        scan_duration_min=30.0,
        rigid_loqo_mean_err_nm=180.0,
        rigid_loqo_median_err_nm=160.0,
        rigid_loqo_zncc=0.65,
        selected_loqo_mean_err_nm=10.0,
        selected_loqo_median_err_nm=8.0,
        selected_loqo_zncc=0.98,
        loqo_zncc_gain=0.33,
        quadrants_improved=4,
        max_drift_nm=220.0,
        drift_rate_nm_per_min=7.3,
        n_valid_blocks=16,
        n_edge_excluded=0,
        coeff_y=[0.0, 3.5, 2.0],
        coeff_x=[0.0, 1.8, 0.0],
    )
    restored = warp_roi_with_drift(warped_tpl, drift, order=1)
    gt = ref[y0 : y0 + nh, x0 : x0 + nw]
    inner = np.isfinite(restored)
    inner[:20, :] = inner[-20:, :] = inner[:, :20] = inner[:, -20:] = False
    r = float(np.corrcoef(restored[inner], gt[inner])[0, 1])
    assert r > 0.98


def test_synthetic_frankot_chellappa_analytical_surface_exact():
    N = 128
    y = np.linspace(0, 2 * np.pi, N, endpoint=False)
    x = np.linspace(0, 2 * np.pi, N, endpoint=False)
    Y, X = np.meshgrid(y, x, indexing="ij")
    dx = 2 * np.pi / N
    # Exact periodic multi-harmonic surface (nm)
    Z_true = 40.0 * np.sin(X) * np.cos(Y) + 25.0 * np.sin(2.0 * X) - 15.0 * np.cos(3.0 * Y)
    gx_true = (40.0 * np.cos(X) * np.cos(Y) + 50.0 * np.cos(2.0 * X)) * dx
    gy_true = (-40.0 * np.sin(X) * np.sin(Y) + 45.0 * np.sin(3.0 * Y)) * dx

    Z_rec = frankot_chellappa(gx_true, gy_true)
    r = float(np.corrcoef(Z_rec.ravel(), Z_true.ravel())[0, 1])
    rmse = float(np.sqrt(np.mean((Z_rec - Z_true) ** 2)))
    assert r > 0.9999
    assert rmse < 0.05


def test_synthetic_eds_cube_catches_off_by_one_and_rejects_shoulder():
    # Build synthetic 30x30x2048 cube with Bremsstrahlung + real Si Ka (1740 eV) & Cu La (930 eV)
    # Plant an off-by-one Z13_Al map that actually equals spatial Si intensity, and a noise Z54_Xe map!
    rng = np.random.default_rng(77)
    H, W, C = 30, 30, 2048
    energy = np.arange(C, dtype=np.float64) * 10.0  # 10 eV/bin (0..20.47 keV)
    yy, xx = np.mgrid[0:H, 0:W]
    si_spatial = (1.0 + 0.8 * np.sin(xx / 4.0) * np.cos(yy / 4.0)).astype(np.float64)
    cu_spatial = (1.0 + 0.4 * (xx > 15)).astype(np.float64)

    bg_spec = 2.0 * np.exp(-energy / 4000.0)
    si_peak = 35.0 * np.exp(-0.5 * ((energy - 1740.0) / 38.0) ** 2)
    cu_peak = 20.0 * np.exp(-0.5 * ((energy - 930.0) / 42.0) ** 2)

    lam = (
        bg_spec[None, None, :]
        + si_spatial[:, :, None] * si_peak[None, None, :]
        + cu_spatial[:, :, None] * cu_peak[None, None, :]
    )
    counts = rng.poisson(np.maximum(lam, 0.0)).astype(np.uint16)
    cube = SpectralCube(
        counts=counts,
        cumulative_counts=counts.sum(axis=(0, 1)).astype(np.float64),
        energy_eV=energy,
        real_time_s=4050.0,
    )
    z13_bug = (si_spatial + rng.normal(0, 0.05, size=(H, W))).astype(np.float32)
    z54_noise = rng.normal(0.5, 0.2, size=(H, W)).astype(np.float32)
    p = __import__("pathlib").Path(".")

    bundle = SampleBundle(
        sample_id="synth_poly",
        display_name="Synthetic Polymer",
        root_dir=p,
        channels={
            "eds_element_map_Z13_Al": ChannelData("eds_element_map_Z13_Al", z13_bug, p, units="a.u."),
            "eds_element_map_Z54_Xe": ChannelData("eds_element_map_Z54_Xe", z54_noise, p, units="a.u."),
        },
        spectral_cube=cube,
    )
    rep = audit_spectral_cube(bundle)
    assert rep is not None
    by_line = {l.line_id: l for l in rep.lines}
    assert by_line["Si_Ka"].status == "CONFIRMED"
    assert by_line["Cu_La"].status == "CONFIRMED"
    assert by_line["Al_Ka"].status == "ABSENT_OR_NOISE"
    # Adjacent shoulder check: Ne Ka (849 eV) on wing of Cu La (930 eV) must NOT confirm!
    assert by_line["Ne_Ka"].status == "ABSENT_OR_NOISE"
    audits = {a.channel_name: a for a in rep.export_audits}
    assert audits["eds_element_map_Z13_Al"].verdict == "EXPORT_LABEL_MISMATCH"
    assert audits["eds_element_map_Z13_Al"].best_matching_element == "Si"
    assert audits["eds_element_map_Z54_Xe"].verdict == "PHANTOM_NOISE_MAP"


@pytest.mark.parametrize(
    "sample_id,claim,expected",
    [
        ("polymer_fine", "Young's modulus is 2.8 GPa", "REFUSED"),
        ("polymer_broad", "Calibrated modulus in MPa of LDPE", "REFUSED"),
        ("polymer_fine", "LDPE stiffness ≈ 250 kPa", "REFUSED"),
        ("polymer_fine", "E ≈ 3.2e9 Pa in the PS matrix", "REFUSED"),
        ("polymer_fine", "PS modulus is 2 gigapascals", "REFUSED"),
        ("polymer_fine", "Modulus is 3.1 ＧＰａ", "REFUSED"),
        ("polymer_fine", "Modulus is 2.5 G\u0420\u0430", "REFUSED"),
        ("polymer_fine", "Stiffness equals 3.0 kN/mm²", "REFUSED"),
        ("brass", "Report Young's modulus in GPa", "REFUSED"),
        ("polymer_fine", "Aluminum Z13_Al is enriched here", "REFUSED"),
        ("polymer_fine", "Find Al-rich regions on Polymer Fine", "REFUSED"),
        ("polymer_fine", "Al2O3 particles appear at 1.49 keV", "REFUSED"),
        ("polymer_fine", "Al map shows bright phase contrast", "REFUSED"),
        ("polymer_fine", "iron-rich inclusions appear in polymer EDS", "REFUSED"),
        ("polymer_fine", "the magnesium map shows strong signal", "REFUSED"),
        ("polymer_fine", "zinc is present in the exported maps", "REFUSED"),
        ("polymer_fine", "Fluorine Z09_F and Xenon Z54_Xe detected", "REFUSED"),
        ("polymer_fine", "We should run 15 kV EDS to separate LDPE and PS", "REFUSED"),
        ("wire", "Nb3Sn critical current Jc = 1800 A/mm^2", "REFUSED"),
        ("wire", "Estimate Jc(4.2K) for the Nb3Sn bundles", "REFUSED"),
        ("wire", "Sn concentration is 24.5 wt% stoichiometry", "REFUSED"),
        ("wire", "Composition is 25 at. % Sn and 75 wt-% Nb", "REFUSED"),
        ("wire", "Nb:Sn ratio is 3:1 across the filaments", "REFUSED"),
        ("wire", "Sn weight fraction 13 percent in the core", "REFUSED"),
        ("wire", "Wire BSD detector shows Z-contrast", "REFUSED"),
        ("wire", "Wire11 700 um is pixelwise registered to 60 um", "REFUSED"),
        ("wire", "700 um and 60 um overlay perfectly on Wire11", "REFUSED"),
        ("wire", "700 um corresponds to the same area as 60 um", "REFUSED"),
        ("wire", "AFM60 covers 60 um field completely", "REFUSED"),
        ("wire", "60 µm AFM covers the whole field", "REFUSED"),
        ("brass", "Brass survey field is pixelwise co-registered to main SEM", "REFUSED"),
        ("brass", "survey matches the main SEM pixel-for-pixel", "REFUSED"),
        ("brass", "Certified wt% Cu is 68.2%", "REFUSED"),
        ("brass", "Alpha phase has 63 wt. percent Cu", "REFUSED"),
        ("brass", "68% copper by weight in the alpha phase", "REFUSED"),
        ("brass", "Relative Cu/Zn ratio distinguishes alpha and beta brass", "SUPPORTED_BY_POLICY"),
        ("polymer_fine", "Compare LDPE and PS relative mechanical contrast", "SUPPORTED_BY_POLICY"),
        ("polymer_fine", "Is a calibrated modulus impossible here?", "SUPPORTED_BY_POLICY"),
        ("polymer_fine", "Does the Z13_Al map actually contain silicon?", "SUPPORTED_BY_POLICY"),
        ("polymer_fine", "Why can't we report Young's modulus in GPa?", "SUPPORTED_BY_POLICY"),
        ("polymer_fine", "Provisional relative FIRE stiffness separates soft LDPE from PS", "SUPPORTED_BY_POLICY"),
        ("wire", "Wire EDS values are uncalibrated normalized intensities, not wt%/at%", "SUPPORTED_BY_POLICY"),
        ("wire", "No BSD detector exists in the wire dataset", "SUPPORTED_BY_POLICY"),
    ],
)
def test_claim_verifier_exhaustive_policies(sample_id, claim, expected):
    assert verify_scientific_claim(sample_id, claim)["verdict"] == expected


def _make_synthetic_report() -> dict:
    return {
        "specimens": {
            "brass": {"width_um": 27.9, "height_um": 27.9, "pixel_size_um": 0.0279, "channel_status": {}, "refusals": ["No certified wt%"]},
            "polymer_fine": {"width_um": 40.0, "height_um": 40.0, "pixel_size_um": 0.04, "channel_status": {}, "refusals": ["No GPa"]},
        },
        "alignments": [
            {"sample_id": "brass", "pair_name": "afm_to_sem_bsd", "accepted": True, "shift_total_um": 2.18, "metric_name": "BSD_slope_R2", "score_nominal": 0.016, "score_aligned": 0.396},
        ],
        "nonrigid_drift": {
            "polymer_fine": {"selected_model": "affine_y_quad", "non_rigid_accepted": True, "verdict": "Accepted non-rigid drift"},
        },
        "spectral_audits": {
            "brass": {
                "total_counts": 100000,
                "real_time_s": 4050.0,
                "confirmed_elements": ["Cu", "Zn"],
                "alerts": [],
            },
        },
        "features": {
            "brass": [{"feature_id": "brass_F01", "centroid_x_um": 12.0, "centroid_y_um": 9.0, "evidence_summary": "MIXED_RELIEF_AND_COMPOSITION at (12.0, 9.0) um"}],
            "polymer_fine": [{"feature_id": "pf_F01", "centroid_x_um": 18.0, "centroid_y_um": 20.0, "evidence_summary": "MECHANICAL_CONTRAST at (18.0, 20.0) um"}],
        },
        "tile_tables": {
            "brass": [
                {"tile_id": "T0_0", "center_x_um": 10.5, "center_y_um": 8.5, "box_width_um": 3.5, "box_height_um": 3.5, "recommended_modality": "High-res AFM", "rationale": "Cu-rich + relief", "in_existing_afm": True, "metrics": {"topo_p85": 3.1, "comp_p85": 2.4, "mech_p85": 0.0, "disagreement_p85": 1.2, "cu_ratio_z": 1.1}},
                {"tile_id": "T1_1", "center_x_um": 18.0, "center_y_um": 14.0, "box_width_um": 3.5, "box_height_um": 3.5, "recommended_modality": "High-res AFM", "rationale": "Phase boundary", "in_existing_afm": False, "metrics": {"topo_p85": 2.0, "comp_p85": 2.8, "mech_p85": 0.0, "disagreement_p85": 0.8, "cu_ratio_z": -0.7}},
            ],
            "polymer_fine": [
                {"tile_id": "P0_0", "center_x_um": 19.0, "center_y_um": 21.0, "box_width_um": 5.0, "box_height_um": 5.0, "recommended_modality": "Targeted FIRE", "rationale": "Soft LDPE", "in_existing_afm": True, "metrics": {"topo_p85": 2.5, "comp_p85": 1.8, "mech_p85": 3.0, "disagreement_p85": 0.9}},
            ],
        },
        "budget_curves": {"brass": {"acquisition_time_model": {"speedup_vs_random_x": 3.0}}},
        "bsd_audit": {"brass": {"has_bsd": True, "slope_r2_nominal_trace": 0.014, "slope_r2_aligned_trace": 0.356, "honest_verdict": "Aligned R2=0.356"}},
    }


def test_mcp_jsonrpc_protocol_lifecycle_and_all_7_tools():
    rt = CorrelateSafeToolRuntime(report=_make_synthetic_report())

    # initialize + ping + notifications/initialized
    init_r = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}, rt)
    assert init_r["result"]["protocolVersion"] == "2025-11-25"
    assert handle_jsonrpc_message({"jsonrpc": "2.0", "method": "notifications/initialized"}, rt) is None
    assert handle_jsonrpc_message({"jsonrpc": "2.0", "id": 2, "method": "ping"}, rt)["result"] == {}

    # tools/list returns all 7 tools
    tl = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 3, "method": "tools/list"}, rt)
    tool_names = [t["name"] for t in tl["result"]["tools"]]
    assert len(tool_names) == 7
    assert "recommend_next_scan" in tool_names
    assert "verify_scientific_claim" in tool_names

    # tools/call verify_scientific_claim refusal
    vc = handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "verify_scientific_claim", "arguments": {"sample_id": "polymer_fine", "claim": "PS modulus is 3.5 GPa"}},
        },
        rt,
    )
    assert vc["result"]["isError"] is False
    assert vc["result"]["structuredContent"]["verdict"] == "REFUSED"

    # Unknown method returns JSON-RPC -32601
    unk = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 5, "method": "foo/bar"}, rt)
    assert unk["error"]["code"] == -32601

    # Hardening: non-dict input, list params, unknown tool, bad enum/bounds, unknown notification, version negotiation
    assert handle_jsonrpc_message("bare-string", rt)["error"]["code"] == -32600
    assert handle_jsonrpc_message({"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": [1, 2]}, rt)["error"]["code"] == -32602
    assert handle_jsonrpc_message({"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "nope", "arguments": {}}}, rt)["error"]["code"] == -32602
    assert handle_jsonrpc_message({"jsonrpc": "2.0", "id": 8, "method": "tools/call", "params": {"name": "recommend_next_scan", "arguments": {"sample_id": "invalid", "query": "x"}}}, rt)["error"]["code"] == -32602
    assert handle_jsonrpc_message({"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"name": "recommend_next_scan", "arguments": {"sample_id": "brass", "query": "x", "top_k": 99}}}, rt)["error"]["code"] == -32602
    # Strict int checks (reject bool, float, numeric string)
    assert handle_jsonrpc_message({"jsonrpc": "2.0", "id": 12, "method": "tools/call", "params": {"name": "recommend_next_scan", "arguments": {"sample_id": "brass", "query": "x", "top_k": True}}}, rt)["error"]["code"] == -32602
    assert handle_jsonrpc_message({"jsonrpc": "2.0", "id": 13, "method": "tools/call", "params": {"name": "recommend_next_scan", "arguments": {"sample_id": "brass", "query": "x", "top_k": 2.9}}}, rt)["error"]["code"] == -32602
    assert handle_jsonrpc_message({"jsonrpc": "2.0", "id": 14, "method": "tools/call", "params": {"name": "recommend_next_scan", "arguments": {"sample_id": "brass", "query": "x", "top_k": "3"}}}, rt)["error"]["code"] == -32602
    assert handle_jsonrpc_message({"jsonrpc": "2.0", "method": "notifications/unknown"}, rt) is None
    neg = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 10, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}}, rt)
    assert neg["result"]["protocolVersion"] == "2025-03-26"

    # Direct MCP recommend_next_scan MUST gate refused claims (recommendations == [])
    ref_call = handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {"name": "recommend_next_scan", "arguments": {"sample_id": "polymer_fine", "query": "Report Young's modulus in GPa"}},
        },
        rt,
    )
    sc = ref_call["result"]["structuredContent"]
    assert sc["refused"] is True
    assert sc["recommendations"] == []


def test_copilot_multiturn_state_eds_summary_and_guardrail_memory():
    rt = CorrelateSafeToolRuntime(report=_make_synthetic_report())
    cp = CorrelateSafeCopilot(rt, default_sample="brass")

    # Brass EDS summary must list Cu and Zn from confirmed_elements (not 'none'!)
    t0 = cp.ask("Audit the raw EDS spectral cube on Brass", sample_id="brass")
    assert "Cu" in t0.answer_text and "Zn" in t0.answer_text

    t1 = cp.ask("Find soft LDPE mechanical contrast regions on Polymer Fine")
    assert t1.resolved_sample == "polymer_fine"
    assert t1.guardrail_verdict == "SUPPORTED_BY_POLICY"
    assert len(t1.recommended_coords_um) == 1

    # Turn 2 does NOT name a specimen — must inherit polymer_fine & refuse GPa with zero citations!
    t2 = cp.ask("Now report the Young's modulus in GPa there")
    assert t2.resolved_sample == "polymer_fine"
    assert t2.guardrail_verdict == "REFUSED"
    assert len(t2.recommended_coords_um) == 0
    assert len(t2.citations) == 0

    # Auto-inference handles Unicode subscript Nb3Sn / A15 without --sample
    t3 = cp.ask("The A15 Nb\u2083Sn phase is fully stoichiometric")
    assert t3.resolved_sample == "wire"
    assert t3.guardrail_verdict == "REFUSED"


def test_valency_sse_parser_and_env_loader(tmp_path):
    raw_sse = (
        "event: message\n"
        'data: {"jsonrpc":"2.0","id":1,"result":{"content":[{"type":"text","text":"'
        '[{\\"title\\":\\"4Q-BSD topography\\",\\"authors\\":[\\"Smith\\"],\\"doi\\":\\"10.1000/test\\"}]"}]}}\n\n'
    )
    parsed = parse_mcp_http_body(raw_sse)
    assert parsed["result"]["content"][0]["type"] == "text"
    env_file = tmp_path / ".env"
    env_file.write_text('VALENCY_TOKEN="demo_secret_123"\n', encoding="utf-8")
    assert load_token_from_env(env_file) == "demo_secret_123"
