"""Synthetic-phantom tests for the global least-squares EDS line fit in correlatesafe.spectral.

Each phantom is generated with an independent Gaussian + low-energy-shoulder model (not the
fit's own basis), Poisson-sampled per pixel, so the tests check recovery rather than self-consistency.
No dependence on the FusionScope raw dataset.
"""

from __future__ import annotations

import numpy as np

from correlatesafe.loader import ChannelData, SampleBundle, SpectralCube
from correlatesafe.spectral import audit_spectral_cube

CH_EV = 9.99807247
N_CH = 2048
ENERGY = np.arange(N_CH) * CH_EV
TRUE_FWHM0 = 45.0


def _fwhm(e: np.ndarray) -> np.ndarray:
    return np.sqrt(TRUE_FWHM0 ** 2 + 2.49 * e)


def _profile(mu: float) -> np.ndarray:
    """Unit-area per-channel line profile: Gaussian core + 3% low-energy shoulder.

    The shoulder is a one-sided exponential convolved numerically with the Gaussian (physical EDS
    tail), so the phantom has no sharp edge at the line centre.
    """
    fw = float(_fwhm(np.array([mu]))[0])
    sig = fw / 2.3548
    x = ENERGY - mu
    gauss = np.exp(-0.5 * (x / sig) ** 2)
    gauss /= gauss.sum()
    half = int(np.ceil(6.0 * sig / CH_EV))
    kx = np.arange(-half, half + 1) * CH_EV
    kern = np.exp(-0.5 * (kx / sig) ** 2)
    kern /= kern.sum()
    expo = np.where(x < 0, np.exp(x / sig), 0.0)
    shoulder = np.convolve(expo, kern, mode="same")
    shoulder /= max(shoulder.sum(), 1e-12)
    return 0.97 * gauss + 0.03 * shoulder


def _make_bundle(
    lines: dict,
    offset_ev: float = 0.0,
    bg_per_channel_per_px: float = 3.0,
    H: int = 24,
    W: int = 24,
    seed: int = 0,
    export_channels: dict | None = None,
) -> SampleBundle:
    """lines: {energy_nominal_eV: total_net_counts}. Lines are shifted by offset_ev in the phantom."""
    rng = np.random.default_rng(seed)
    n_px = H * W
    bg = bg_per_channel_per_px * (1.0 + 0.4 * np.exp(-ENERGY / 900.0))  # smooth continuum + low-E rise
    expected = np.tile(bg, (n_px, 1))
    spatial_maps = {}
    for mu_nom, net in lines.items():
        prof = _profile(mu_nom + offset_ev) * net
        # spatially varying line intensity so export maps can be correlated with it
        smap = 0.5 + rng.random((H, W))
        smap = smap / smap.mean()
        spatial_maps[mu_nom] = smap
        expected += smap.reshape(-1)[:, None] * prof[None, :] / n_px
    counts = rng.poisson(np.maximum(expected, 0.0)).astype(np.float64).reshape(H, W, N_CH)
    cube = SpectralCube(
        counts=counts,
        energy_eV=ENERGY.copy(),
        cumulative_counts=counts.sum(axis=(0, 1)),
        real_time_s=100.0,
    )
    channels = {}
    for name, arr in (export_channels or {}).items():
        channels[name] = ChannelData(name, arr.astype(np.float32), __import__("pathlib").Path("."), units="a.u.")
    return SampleBundle(
        sample_id="synthetic_fit",
        display_name="Synthetic fit phantom",
        root_dir=__import__("pathlib").Path("."),
        channels=channels,
        spectral_cube=cube,
        metadata_notes={"true_spatial_maps": spatial_maps},
    )


def _by_id(rep):
    return {lv.line_id: lv for lv in rep.lines}


def test_fit_recovers_amplitudes_for_si_cu_zn_lines():
    bundle = _make_bundle({1739.98: 1.2e6, 930.0: 4.0e5, 1012.0: 2.5e5}, seed=1)
    rep = audit_spectral_cube(bundle)
    by = _by_id(rep)
    assert abs(by["Si_Ka"].fit_net_counts - 1.2e6) / 1.2e6 < 0.03
    assert abs(by["Cu_La"].fit_net_counts - 4.0e5) / 4.0e5 < 0.06
    assert abs(by["Zn_La"].fit_net_counts - 2.5e5) / 2.5e5 < 0.06
    assert by["Si_Ka"].fit_status == "CONFIRMED"
    assert by["Cu_La"].fit_status == "CONFIRMED"
    assert by["Zn_La"].fit_status == "CONFIRMED"
    assert rep.fit_reduced_chi2 is not None and rep.fit_reduced_chi2 < 2.0


def test_al_is_absent_next_to_strong_si_tail_with_no_al_present():
    bundle = _make_bundle({1739.98: 1.5e6}, seed=2)
    rep = audit_spectral_cube(bundle)
    al = _by_id(rep)["Al_Ka"]
    assert al.fit_status == "ABSENT"
    assert al.status == "ABSENT_OR_NOISE"
    assert al.fit_significance < 3.0
    assert "Si" in rep.confirmed_elements()
    assert "Al" not in rep.confirmed_elements()


def test_overlapping_cu_zn_l_lines_are_separate_components():
    bundle = _make_bundle({930.0: 4.0e5, 1012.0: 2.5e5}, seed=3)
    rep = audit_spectral_cube(bundle)
    by = _by_id(rep)
    assert by["Cu_La"].fit_status == "CONFIRMED"
    assert by["Zn_La"].fit_status == "CONFIRMED"
    # Zn La is the weaker member of the overlapping pair, so it carries the overlap label.
    assert by["Zn_La"].status in ("CONFIRMED", "CONFIRMED_OVERLAPPED")
    assert by["Cu_La"].status == "CONFIRMED"
    assert {"Cu", "Zn"} <= set(rep.confirmed_elements())


def test_weak_four_sigma_line_is_flagged_trace_not_confirmed():
    bundle = _make_bundle({1739.98: 1.0e6, 7478.0: 1800.0}, bg_per_channel_per_px=3.0, seed=4)
    rep = audit_spectral_cube(bundle)
    ni = _by_id(rep)["Ni_Ka"]
    assert ni.fit_status == "TRACE"
    assert 3.0 <= ni.fit_significance < 5.0
    assert ni.status == "TRACE_LOCALIZED"
    assert "Ni" not in rep.confirmed_elements()  # TRACE is never a confirmed element
    assert "Ni" in rep.trace_elements()
    assert rep.to_dict()["trace_elements"] == rep.trace_elements()


def test_energy_offset_injected_8ev_is_recovered_within_2ev():
    bundle = _make_bundle({1739.98: 1.2e6, 930.0: 4.0e5, 1012.0: 2.5e5}, offset_ev=8.0, seed=5)
    rep = audit_spectral_cube(bundle)
    assert rep.energy_offset_eV is not None
    assert abs(rep.energy_offset_eV - 8.0) <= 2.0
    assert rep.fwhm0_eV is not None and rep.fwhm0_eV > 0


def test_export_map_matches_the_line_it_was_built_from_not_an_overlapping_neighbour():
    rng = np.random.default_rng(6)
    H, W = 24, 24
    # Build once without an export to learn the phantom's true Cu spatial pattern, then rebuild
    # with an exported map equal to that pattern plus small noise (same seed => identical cube).
    probe = _make_bundle({930.0: 4.0e5, 1012.0: 2.5e5}, seed=6, H=H, W=W)
    cu_pattern = probe.metadata_notes["true_spatial_maps"][930.0]
    cu_export = cu_pattern + rng.normal(0, 0.01, cu_pattern.shape)
    bundle = _make_bundle(
        {930.0: 4.0e5, 1012.0: 2.5e5},
        seed=6,
        H=H,
        W=W,
        export_channels={"eds_cu_native": cu_export},
    )
    rep = audit_spectral_cube(bundle)
    ea = {a.channel_name: a for a in rep.export_audits}["eds_cu_native"]
    assert ea.best_matching_element == "Cu"
    assert ea.binned3_best_matching_element == "Cu"
    assert ea.best_corr > 0.5


def test_report_exposes_backward_compatible_and_new_fit_keys():
    rng = np.random.default_rng(70)
    bundle = _make_bundle({1739.98: 1.0e6}, seed=7, export_channels={
        "eds_element_map_Z13_Al": rng.random((24, 24)).astype(np.float32)
    })
    rep = audit_spectral_cube(bundle)
    d = rep.to_dict()
    for key in ("energy_offset_eV", "fwhm0_eV", "fit_reduced_chi2", "fit_range_eV", "confirmed_elements", "lines", "export_audits"):
        assert key in d
    line = d["lines"][0]
    for key in ("line_id", "status", "net_counts", "peak_to_bg", "z_score", "window_status",
                "fit_net_counts", "fit_sigma", "fit_significance", "fit_status", "fit_peak_to_bg"):
        assert key in line
    ea = d["export_audits"][0]
    for key in ("best_corr", "verdict", "binned3_best_corr", "binned3_best_matching_element"):
        assert key in ea
    assert set(lv.status for lv in rep.lines) <= {"CONFIRMED", "CONFIRMED_OVERLAPPED", "TRACE_LOCALIZED", "ABSENT_OR_NOISE"}
    assert set(lv.fit_status for lv in rep.lines) <= {"CONFIRMED", "TRACE", "ABSENT"}
