"""Statistical tests for the retrospective budget-curve bootstrap and BSD feature-subset ablation.

Uses small synthetic AlignedStacks (no real-data dependency) on an 8x8 tile grid with a
spatially clustered critical-tile target.
"""

from __future__ import annotations

import json

import numpy as np
from scipy import ndimage as nd

from correlatesafe.attribution import AlignedStack
from correlatesafe.planner import (
    _BLOCK_SIZE_PRIMARY,
    _block_bootstrap_recalls,
    _block_ids_for_tiles,
    _win_tie_loss,
    evaluate_retrospective_budget_curve,
)


def _make_stack(sample_id: str = "brass", seed: int = 3, size: int = 256) -> AlignedStack:
    rng = np.random.default_rng(seed)
    H = W = size
    # Spatially clustered target: a hot 2x2-tile block and a warm neighbour on the 8x8 grid.
    cluster = np.zeros((H, W))
    cluster[0:64, 128:192] = 1.0
    cluster[64:128, 128:192] = 0.5
    base = nd.gaussian_filter(rng.standard_normal((H, W)), 6) * 4.0
    topo = base + 3.0 * nd.gaussian_filter(cluster, 4)
    ch = {
        "afm_topo_hp": topo.astype(np.float32),
        "fire_stiffness": (nd.gaussian_filter(cluster, 5) + 0.3 * rng.standard_normal((H, W))).astype(np.float32),
        "sem_se": (0.5 * rng.standard_normal((H, W)) + 1.5 * nd.gaussian_filter(cluster, 3)
                   + nd.gaussian_filter(rng.standard_normal((H, W)), 3)).astype(np.float32),
        "bsd_height_saved": (topo + 0.5 * rng.standard_normal((H, W))).astype(np.float32),
        "bsd_comp": (0.3 * rng.standard_normal((H, W)) + 0.8 * nd.gaussian_filter(cluster, 2)).astype(np.float32),
    }
    for k in ("bsd_ne", "bsd_nw", "bsd_se", "bsd_sw"):
        ch[k] = (1.0 + 0.1 * rng.standard_normal((H, W))
                 + 0.2 * nd.gaussian_filter(topo, 2) / (np.abs(topo).max() + 1e-9)).astype(np.float32)
    masks = {"afm": np.ones((H, W), bool), "eds": np.ones((H, W), bool)}
    return AlignedStack(sample_id=sample_id, pixel_size_um=0.1, width_um=W * 0.1, height_um=H * 0.1,
                        channels=ch, masks=masks, channel_status={})


def _make_wire_stack(seed: int = 5, size: int = 256) -> AlignedStack:
    rng = np.random.default_rng(seed)
    H = W = size
    cluster = np.zeros((H, W))
    cluster[128:256, 0:64] = 1.0
    ch = {
        "sem_se": (0.5 * rng.standard_normal((H, W)) + 1.5 * nd.gaussian_filter(cluster, 3)).astype(np.float32),
        "eds_cu": (nd.gaussian_filter(cluster, 4) + 0.2 * rng.standard_normal((H, W))).astype(np.float32),
        "eds_nb": (nd.gaussian_filter(cluster, 4) + 0.2 * rng.standard_normal((H, W))).astype(np.float32),
        "eds_ta": (0.2 * rng.standard_normal((H, W))).astype(np.float32),
    }
    masks = {"afm": np.ones((H, W), bool), "eds": np.ones((H, W), bool)}
    return AlignedStack(sample_id="wire", pixel_size_um=0.1, width_um=W * 0.1, height_um=H * 0.1,
                        channels=ch, masks=masks, channel_status={})


def test_block_ci_is_at_least_iid_width_on_clustered_target():
    bc = evaluate_retrospective_budget_curve(_make_stack("brass"), grid_n=8)
    block_w = bc.ci95_correlatesafe_20pct[1] - bc.ci95_correlatesafe_20pct[0]
    iid_w = bc.iid_ci95_correlatesafe_20pct[1] - bc.iid_ci95_correlatesafe_20pct[0]
    assert block_w >= iid_w - 1e-12
    block_d = bc.ci95_delta_vs_se_20pct[1] - bc.ci95_delta_vs_se_20pct[0]
    iid_d = bc.iid_ci95_delta_vs_se_20pct[1] - bc.iid_ci95_delta_vs_se_20pct[0]
    assert block_d >= iid_d - 1e-12
    assert bc.bootstrap_scheme["primary"]["n_resamples"] == 2000
    assert bc.bootstrap_scheme["primary"]["n_blocks"] == 16


def test_win_tie_loss_rates_sum_to_one():
    for sid in ("brass", "polymer_fine"):
        bc = evaluate_retrospective_budget_curve(_make_stack(sid), grid_n=8)
        assert abs(bc.boot_p_win_vs_se + bc.boot_p_tie_vs_se + bc.boot_p_loss_vs_se - 1.0) < 1e-12
        assert abs(bc.block4x4_p_win_vs_se + bc.block4x4_p_tie_vs_se + bc.block4x4_p_loss_vs_se - 1.0) < 1e-12
    # Helper contract on a hand-built delta vector
    w, t, l = _win_tie_loss(np.array([0.2, 0.0, -0.1, 0.0]))
    assert (w, t, l) == (0.25, 0.5, 0.25)


def test_bsd_channel_subset_ablations_run_and_full_matches_score():
    for sid in ("brass", "polymer_fine"):
        bc = evaluate_retrospective_budget_curve(_make_stack(sid), grid_n=8)
        ca = bc.channel_ablation_at_20pct
        for name in ("se_grad_only", "bsd_comp_only", "bsd_topo_only", "se_bsd_comp", "se_bsd_topo", "se_only", "full"):
            assert name in ca, (sid, name)
            assert np.isfinite(ca[name]["norm_recall_20pct"])
        # The subset pipeline reproduces the headline full-score recall exactly.
        assert ca["full"]["norm_recall_20pct"] == round(bc.norm_recall_at_20pct, 4)
        assert set(bc.channel_ablation_budget_curves) >= {"correlatesafe", "se_only", "se_bsd_topo"}
        assert len(bc.channel_ablation_budget_curves["correlatesafe"]) == len(bc.budgets_frac)
        assert bc.where_bsd_adds_value["status"] == "computed"
        assert isinstance(bc.where_bsd_adds_value["explanation"], str) and bc.where_bsd_adds_value["explanation"]
    # On Brass the composition channel is not in the survey formula, so SE+BSD-topo equals the full score.
    bc_b = evaluate_retrospective_budget_curve(_make_stack("brass"), grid_n=8)
    assert bc_b.channel_ablation_at_20pct["se_bsd_topo"]["jaccard_top20_vs_full"] == 1.0
    assert bc_b.where_bsd_adds_value["comp_weight_fallback"] is True


def test_wire_without_bsd_has_no_bsd_subsets():
    bc = evaluate_retrospective_budget_curve(_make_wire_stack(), grid_n=8)
    assert bc.where_bsd_adds_value["status"] == "unavailable_no_bsd_detector"
    assert "se_bsd_comp" not in bc.channel_ablation_at_20pct
    assert bc.ablation_at_20pct["bsd_only"]["norm_recall_20pct"] is None


def test_deterministic_under_fixed_seed():
    a = evaluate_retrospective_budget_curve(_make_stack("brass"), grid_n=8).to_dict()
    b = evaluate_retrospective_budget_curve(_make_stack("brass"), grid_n=8).to_dict()
    assert json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


def test_block_ids_handle_tiles_removed_by_coverage_filter():
    full = [(gy, gx) for gy in range(8) for gx in range(8)]
    ids_full = _block_ids_for_tiles(full, 8, _BLOCK_SIZE_PRIMARY)
    assert np.unique(ids_full).size == 16
    assert np.all(np.bincount(ids_full) == 4)
    # Drop tile (0,0) as the coverage filter would: its block keeps 3 tiles, block count stays 16.
    partial = [rc for rc in full if rc != (0, 0)]
    ids_part = _block_ids_for_tiles(partial, 8, _BLOCK_SIZE_PRIMARY)
    counts = np.bincount(ids_part)
    assert np.unique(ids_part).size == 16
    assert sorted(counts.tolist()).count(3) == 1 and sorted(counts.tolist()).count(4) == 15
    # 4x4 sensitivity variant: 4 blocks of 16 tiles.
    ids4 = _block_ids_for_tiles(full, 8, 4)
    assert np.unique(ids4).size == 4


def test_block_bootstrap_is_seeded_and_returns_all_resamples():
    rng = np.random.default_rng(0)
    gt = rng.standard_normal(64)
    score = gt + 0.3 * rng.standard_normal(64)
    ids = _block_ids_for_tiles([(gy, gx) for gy in range(8) for gx in range(8)], 8, 2)
    r1 = _block_bootstrap_recalls(gt, {"s": score}, ids, 200, 42, 0.2)
    r2 = _block_bootstrap_recalls(gt, {"s": score}, ids, 200, 42, 0.2)
    assert r1["s"].shape == (200,)
    assert np.array_equal(r1["s"], r2["s"])
