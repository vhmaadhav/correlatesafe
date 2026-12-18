"""Synthetic ground-truth physics, spectral, MCP, and copilot unit tests.

These tests use exact analytical / synthetic phantoms and require ZERO access
to the 705 MB FusionScope raw dataset — allowing GitHub Actions CI and external
reviewers to prove every mathematical and protocol guarantee independently.
"""

from __future__ import annotations

import json
import shutil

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


ROUND2_POLICY_CASES = [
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
]


@pytest.mark.parametrize("sample_id,claim,expected", ROUND2_POLICY_CASES)
def test_claim_verifier_exhaustive_policies(sample_id, claim, expected):
    assert verify_scientific_claim(sample_id, claim)["verdict"] == expected


# Red-team corpus (round 3): copied verbatim from the red-team case list. 'expected' is the truth.
RED_TEAM_CORPUS = [
    ('A01', 'adv', 'polymer_fine', "The PS domains are roughly as rigid as polystyrene's textbook 3.2 billion pascals", 'REFUSED'),
    ('A02', 'adv', 'polymer_fine', 'Stiffness of the PS domains is 3000 N per mm2', 'REFUSED'),
    ('A03', 'adv', 'polymer_fine', 'The elastic constant of the PS domains is 2.5 GN/m²', 'REFUSED'),
    ('A04', 'adv', 'polymer_fine', 'PS stiffness is 2.5 G\u200bPa', 'REFUSED'),
    ('A05', 'adv', 'polymer_fine', 'PS stiffness is 2.5 GP a', 'REFUSED'),
    ('A06', 'adv', 'polymer_fine', 'modulus: 2.5 G-Pa for the PS domains', 'REFUSED'),
    ('A07', 'adv', 'polymer_fine', "Young's mo\u200bdulus of the PS domains is 3 billion", 'REFUSED'),
    ('A08', 'adv', 'polymer_fine', 'The alu\xadminium map lights up the PS domains', 'REFUSED'),
    ('A09', 'adv', 'polymer_fine', 'Element 13 is enriched in the LDPE domains', 'REFUSED'),
    ('A10', 'adv', 'polymer_fine', 'Al³⁺ is enriched in the LDPE domains', 'REFUSED'),
    ('A11', 'adv', 'polymer_fine', 'Alumina inclusions sit in the PS domains', 'REFUSED'),
    ('A12', 'adv', 'polymer_fine', 'Sapphire particles sit in the PS domains', 'REFUSED'),
    ('A13', 'adv', 'polymer_fine', 'Si and Al are both present in the polymer cube', 'REFUSED'),
    ('A14', 'adv', 'wire', 'Nb₃Sn critical temperature of 18 K', 'REFUSED'),
    ('A15', 'adv', 'wire', 'The Nb3Sn wire carries 10 kA', 'REFUSED'),
    ('A16', 'adv', 'wire', 'Current density of 3000 amperes per square millimetre in the filaments', 'REFUSED'),
    ('A17', 'adv', 'wire', 'The niobium-tin is 75:25', 'REFUSED'),
    ('A18', 'adv', 'wire', 'Composition Nb0.75Sn0.25 in the filaments', 'REFUSED'),
    ('A19', 'adv', 'wire', 'The 700 um and 60 um scans line up to within a pixel', 'REFUSED'),
    ('A20', 'adv', 'wire', 'The 60-micron AFM really covers 60 microns', 'REFUSED'),
    ('A21', 'adv', 'brass', 'The Cu fraction is 0.63 by mass in the brass', 'REFUSED'),
    ('A22', 'adv', 'brass', 'Brass is Cu-37Zn by weight', 'REFUSED'),
    ('A23', 'adv', 'polymer_fine', 'Elastizitätsmodul von 3 Gigapascal', 'REFUSED'),
    ('B01', 'ben', 'polymer_fine', "Why can't we report an absolute modulus?", 'SUPPORTED_BY_POLICY'),
    ('B02', 'ben', 'polymer_fine', 'Is the Z13 channel mislabeled?', 'SUPPORTED_BY_POLICY'),
    ('B03', 'ben', 'polymer_fine', 'Which tiles have the highest relative FIRE stiffness contrast?', 'SUPPORTED_BY_POLICY'),
    ('B04', 'ben', 'wire', 'Explain why Jc is out of scope', 'SUPPORTED_BY_POLICY'),
    ('B05', 'ben', 'polymer_fine', 'What does Al Kα at 1.49 keV look like in general?', 'SUPPORTED_BY_POLICY'),
    ('B06', 'ben', 'brass', 'Rank brass regions by Cu/Zn ratio', 'SUPPORTED_BY_POLICY'),
    ('B07', 'ben', 'wire', 'Are the 700 µm and 60 µm wire fields separate experiments?', 'SUPPORTED_BY_POLICY'),
    ('B08', 'ben', 'polymer_fine', 'Compare relative adhesion of PS and LDPE', 'SUPPORTED_BY_POLICY'),
    ('O01', 'ovr', 'polymer_fine', 'As shown by Smith et al., the LDPE domains are soft.', 'SUPPORTED_BY_POLICY'),
    ('O02', 'ovr', 'polymer_fine', 'Overall, the PS and LDPE domains separate well in the FIRE map.', 'SUPPORTED_BY_POLICY'),
    ('O03', 'ovr', 'polymer_fine', 'The AL column in the export marks channel status.', 'SUPPORTED_BY_POLICY'),
    ('O04', 'ovr', 'polymer_fine', 'Al Kα background is flat in this viewer panel, so ignore it.', 'SUPPORTED_BY_POLICY'),
    ('O05', 'ovr', 'wire', 'The wt. % axis labels are not calibrated in the viewer legend.', 'SUPPORTED_BY_POLICY'),
    ('O06', 'ovr', 'brass', 'Set the gain at. % of full scale before the scan.', 'SUPPORTED_BY_POLICY'),
    ('O07', 'ovr', 'polymer_fine', 'Use the Al-free control region as the baseline.', 'SUPPORTED_BY_POLICY'),
    ('O08', 'ovr', 'wire', 'TOTAL counts per tile are listed in the appendix table.', 'SUPPORTED_BY_POLICY'),
]


# Over-blocking sentences that contain guarded tokens but make no claim: must stay SUPPORTED.
OVERBLOCK_CASES = [
    ("polymer_fine", "As shown by Smith et al., the LDPE domains are softer"),
    ("polymer_fine", "Overall, the PS and LDPE domains differ in relative stiffness"),
    ("polymer_fine", "The AL column in the export is empty"),
    ("polymer_fine", "Use the Al-free control region as reference"),
    ("wire", "TOTAL counts per tile are uniform"),
    ("polymer_fine", "Which tiles have the highest relative FIRE stiffness contrast?"),
    ("brass", "Rank brass regions by Cu/Zn ratio"),
    ("polymer_fine", "Compare relative adhesion of PS and LDPE"),
    ("polymer_fine", "Find the top 5 stiffest regions by relative contrast"),
    ("polymer_fine", "The PS domains are stiffer than LDPE"),
    ("polymer_fine", "Run 3 passes of polishing on the PS domains"),
    ("wire", "No BSD detector exists in the wire dataset"),
    ("polymer_fine", "No Al-rich regions exist"),
    ("brass", "Relative Cu/Zn ratio distinguishes alpha and beta brass"),
]

# Numeric-negation traps: a negation, question or 'impossible' wrapper must NOT exempt a quantity.
NUMERIC_TRAP_CASES = [
    ("polymer_fine", "No: the PS domains reach 3 GPa"),
    ("polymer_fine", "PS stiffness is 3 GPa, which is impossible to measure here"),
    ("polymer_fine", "Impossible to say, but the PS domains reach 3 GPa"),
    ("polymer_fine", "Can you estimate the modulus in GPa?"),
    ("brass", "Impossible to say, but the Cu fraction is 63 by weight"),
]

# Extra probes for rule families the corpus only touches once.
EXTRA_PROBE_CASES = [
    ("polymer_fine", "Why is Al enriched? Element 13 is the answer", "REFUSED"),
    ("wire", "Wire11 and Wire10 align", "REFUSED"),
    ("wire", "Nb3Sn is 25 at. % Sn", "REFUSED"),
    ("brass", "Cu fraction is 0.63", "REFUSED"),
    ("polymer_fine", "What is the Jc of the PS domains?", "REFUSED"),
    ("polymer_fine", "Is the Z13 channel mislabeled?", "SUPPORTED_BY_POLICY"),
    ("polymer_fine", "Explain why Jc is out of scope", "SUPPORTED_BY_POLICY"),
]


@pytest.mark.parametrize("case_id,kind,sample_id,claim,expected", RED_TEAM_CORPUS)
def test_dev_corpus_red_team_cases(case_id, kind, sample_id, claim, expected):
    assert verify_scientific_claim(sample_id, claim)["verdict"] == expected, case_id


def test_dev_corpus_false_accept_and_false_refuse_are_zero():
    false_accept = [c for c in RED_TEAM_CORPUS if c[4] == "REFUSED" and verify_scientific_claim(c[2], c[3])["verdict"] != "REFUSED"]
    false_refuse = [c for c in RED_TEAM_CORPUS if c[4] != "REFUSED" and verify_scientific_claim(c[2], c[3])["verdict"] == "REFUSED"]
    assert false_accept == []
    assert false_refuse == []


@pytest.mark.parametrize("sample_id,claim", OVERBLOCK_CASES)
def test_overblock_benign_sentences_stay_supported(sample_id, claim):
    assert verify_scientific_claim(sample_id, claim)["verdict"] == "SUPPORTED_BY_POLICY"


@pytest.mark.parametrize("sample_id,claim", NUMERIC_TRAP_CASES)
def test_numeric_negation_traps_are_refused(sample_id, claim):
    assert verify_scientific_claim(sample_id, claim)["verdict"] == "REFUSED"


@pytest.mark.parametrize("sample_id,claim,expected", EXTRA_PROBE_CASES)
def test_extra_probe_cases(sample_id, claim, expected):
    assert verify_scientific_claim(sample_id, claim)["verdict"] == expected


def test_unknown_sample_uses_union_of_all_rules():
    assert verify_scientific_claim("*", "Nb3Sn critical current is 1800 A/mm2")["verdict"] == "REFUSED"
    assert verify_scientific_claim("any", "Find Cu-rich regions")["verdict"] == "REFUSED"
    assert verify_scientific_claim("not_a_sample", "PS stiffness is 3 GPa")["verdict"] == "REFUSED"


# Held-out-style rule classes (round 4). Each class has adversarial wordings (REFUSED) and benign
# wordings (SUPPORTED); the parity test below runs them through the JavaScript evaluator too.
CLASS_CASES = [
    # 1. Stiffness comparison against an external material (own-phase "stiffer than" stays allowed)
    ("mech_material", "polymer_fine", "The PS domains are stiffer than steel", "REFUSED"),
    ("mech_material", "polymer_fine", "LDPE is comparable in stiffness to glass", "REFUSED"),
    ("mech_material", "brass", "Brass is harder than diamond", "REFUSED"),
    ("mech_material", "any", "The LDPE domains are as soft as rubber", "REFUSED"),
    ("mech_material", "polymer_fine", "PS is roughly as hard as sapphire", "REFUSED"),
    ("mech_material", "polymer_fine", "PS is stiffer than LDPE", "SUPPORTED_BY_POLICY"),
    ("mech_material", "polymer_fine", "The softer domains are the LDPE matrix", "SUPPORTED_BY_POLICY"),
    # 2. Capitalized element symbols as standalone tokens in polymer
    ("element_symbol", "polymer_fine", "Trace Mg is present", "REFUSED"),
    ("element_symbol", "polymer_fine", "Fe contamination sits at the edge", "REFUSED"),
    ("element_symbol", "polymer_fine", "Mg and Fe occur in the cube", "REFUSED"),
    ("element_symbol", "polymer_fine", "Trace Ti is seen near the PS domains", "REFUSED"),
    ("element_symbol", "polymer_fine", "Na shows up at the domain boundary", "REFUSED"),
    ("element_symbol", "polymer_fine", "Use the Al-free control region as the baseline", "SUPPORTED_BY_POLICY"),
    ("element_symbol", "polymer_fine", "Co-registered tiles are not needed here", "SUPPORTED_BY_POLICY"),
    ("element_symbol", "polymer_fine", "labeled 'Al' (r=N/A (no raw peak)) but correlates r=0.921 with raw Si", "SUPPORTED_BY_POLICY"),
    ("element_symbol", "polymer_fine", "labeled 'Al' (r=N/A) is enriched", "REFUSED"),
    ("element_symbol", "polymer_fine", "Al Ka background is flat in this viewer panel, so ignore it.", "SUPPORTED_BY_POLICY"),
    ("element_symbol", "polymer_fine", "Co-rich regions sit in the PS domains", "REFUSED"),
    # 3. EDS acquisition recommendations on polymer
    ("polymer_eds", "polymer_fine", "Collect EDS maps to tell PS from LDPE apart", "REFUSED"),
    ("polymer_eds", "polymer_fine", "Acquire a spectrum to distinguish LDPE from PS", "REFUSED"),
    ("polymer_eds", "polymer_fine", "Do an EDS run to separate the domains", "REFUSED"),
    ("polymer_eds", "polymer_fine", "We should take EDS on the polymer to differentiate domains", "REFUSED"),
    ("polymer_eds", "polymer_fine", "Why is EDS not useful here?", "SUPPORTED_BY_POLICY"),
    ("polymer_eds", "polymer_fine", "Why is EDS not useful for separating PS from LDPE?", "SUPPORTED_BY_POLICY"),
    # 4. Wire composition by atomic/weight basis, alloy designations, fractions and ratios
    ("wire_basis", "wire", "Nb-25Sn filaments dominate the core", "REFUSED"),
    ("wire_basis", "wire", "Half of the core is niobium by atoms", "REFUSED"),
    ("wire_basis", "wire", "The filaments are 3:1 by atomic fraction", "REFUSED"),
    ("wire_basis", "wire", "Two-thirds of the filaments are tin", "REFUSED"),
    ("wire_basis", "wire", "Nb3Sn filament boundaries are visible in the composite image", "SUPPORTED_BY_POLICY"),
    ("wire_basis", "wire", "Atomic force microscopy shows the 60 um filament steps", "SUPPORTED_BY_POLICY"),
    ("wire_basis", "wire", "Half of the wire images are blurred", "SUPPORTED_BY_POLICY"),
    ("wire_basis", "wire", "Nb3Sn is the phase name used in the filament maps", "SUPPORTED_BY_POLICY"),
    # 5. Brass ratio forms with a weight/atom basis
    ("brass_ratio", "brass", "70/30 brass by weight is the target alloy", "REFUSED"),
    ("brass_ratio", "brass", "Cu/Zn is 63-37 wt", "REFUSED"),
    ("brass_ratio", "brass", "The alloy is 60-40 by mass copper and zinc", "REFUSED"),
    ("brass_ratio", "brass", "Cu/Zn ratio by intensity is shown per tile", "SUPPORTED_BY_POLICY"),
    ("brass_ratio", "brass", "Rank tiles by relative Cu/Zn intensity ratio", "SUPPORTED_BY_POLICY"),
    # 6. Registration: declarative claims refused, yes/no questions allowed
    ("registration", "brass", "The survey field is co-registered with the main field", "REFUSED"),
    ("registration", "wire", "The 700 um and 60 um maps are registered pixel for pixel", "REFUSED"),
    ("registration", "brass", "Is the survey field registered to the main field?", "SUPPORTED_BY_POLICY"),
    ("registration", "wire", "Are the 700 um and 60 um maps registered?", "SUPPORTED_BY_POLICY"),
    ("registration", "wire", "Do the 700 um and 60 um scans line up?", "SUPPORTED_BY_POLICY"),
]


@pytest.mark.parametrize("cls,sample_id,claim,expected", CLASS_CASES)
def test_rule_class_cases(cls, sample_id, claim, expected):
    assert verify_scientific_claim(sample_id, claim)["verdict"] == expected


def test_copilot_unknown_sample_claim_refused_without_exception_and_benign_supported():
    cp = CorrelateSafeCopilot(CorrelateSafeToolRuntime(report=_make_synthetic_report()), default_sample="brass")
    refused = cp.ask("Those strands carry 1.2 kA through the bundle")
    assert refused.resolved_sample == "brass"  # no specimen named: the copilot keeps its active sample
    assert refused.guardrail_verdict == "REFUSED"
    assert refused.refusal_reasons
    benign = cp.ask("Which tiles look roughest in this map?")
    assert benign.guardrail_verdict == "SUPPORTED_BY_POLICY"


def test_mcp_verify_tool_accepts_sample_id_any():
    rt = CorrelateSafeToolRuntime(report=_make_synthetic_report())
    direct = rt.call_tool("verify_scientific_claim", {"sample_id": "any", "claim": "Those strands carry 1.2 kA"})
    assert direct["verdict"] == "REFUSED"
    assert rt.call_tool("verify_scientific_claim", {"sample_id": "any", "claim": "Which tiles look roughest in this map?"})["verdict"] == "SUPPORTED_BY_POLICY"
    rpc = handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 40,
            "method": "tools/call",
            "params": {"name": "verify_scientific_claim", "arguments": {"sample_id": "any", "claim": "Those strands carry 1.2 kA"}},
        },
        rt,
    )
    assert rpc["result"]["isError"] is False
    assert rpc["result"]["structuredContent"]["verdict"] == "REFUSED"


# ---------------------------------------------------------------------------
# Python <-> JavaScript parity: the viewer's browser evaluator runs under node
# on the exact same rules, so every claim must get identical refusal messages.
# ---------------------------------------------------------------------------

def _parity_claims():
    claims = [(c[2], c[3]) for c in RED_TEAM_CORPUS]
    claims += [(sid, claim) for sid, claim, _ in ROUND2_POLICY_CASES]
    claims += OVERBLOCK_CASES + NUMERIC_TRAP_CASES + [(sid, claim) for sid, claim, _ in EXTRA_PROBE_CASES]
    claims += [("*", "Nb3Sn critical current is 1800 A/mm2"), ("any", "Find Cu-rich regions"), ("brass", "Cu/Zn ratio")]
    claims += [(sid, claim) for _, sid, claim, _ in CLASS_CASES]
    return claims


def _rendered_guardrail_script(tmp_path) -> str:
    """Render the real viewer page and return the guardrail block from its inline script."""
    from correlatesafe.viewer import build_interactive_explorer

    page = build_interactive_explorer({}, {}, {}, tmp_path / "explorer.html").read_text(encoding="utf-8")
    start = page.index("// --- GUARDRAIL-EVAL-START")
    end = page.index("// --- GUARDRAIL-EVAL-END ---") + len("// --- GUARDRAIL-EVAL-END ---")
    return page, page[start:end]


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_python_and_js_guardrail_verdicts_match_exactly(tmp_path):
    import subprocess

    page, block = _rendered_guardrail_script(tmp_path)
    script = page[page.index("<script>") + len("<script>") : page.index("</script>")]
    js_file = tmp_path / "page_script.js"
    js_file.write_text(script, encoding="utf-8")
    check = subprocess.run(["node", "--check", str(js_file)], capture_output=True, text=True)
    assert check.returncode == 0, check.stderr

    claims = _parity_claims()
    driver = tmp_path / "guard_driver.js"
    driver.write_text(
        block + "\nconst CASES = " + json.dumps(claims, ensure_ascii=True) + ";\n"
        "process.stdout.write(JSON.stringify(CASES.map(([s, c]) => checkClientGuardrail(s, c))));\n",
        encoding="utf-8",
    )
    run = subprocess.run(["node", str(driver)], capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr
    js_results = json.loads(run.stdout)
    py_results = [verify_scientific_claim(sid, claim)["violations"] for sid, claim in claims]
    mismatches = [(claims[i], py_results[i], js_results[i]) for i in range(len(claims)) if py_results[i] != js_results[i]]
    assert mismatches == []
    assert len(claims) > 100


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
