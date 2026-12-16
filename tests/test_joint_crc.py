import math

import numpy as np
import pytest

from zerop.calibrate import (
    calibrate_1d_gate,
    calibrate_joint_cascade,
    evaluate_joint_cascade_losses,
    fit_joint_staircase,
    rank_index,
)


def test_staircase_grid_and_path_match_direct_evaluation():
    s1 = np.array([[9, 7, 2, 0], [5, 3, 1, -np.inf], [6, 4, 2, 1], [90] * 4])
    s2 = np.array([[1, 4, 2, 9], [2, 3, -np.inf, 0], [np.nan, 2, 4, 1], [90] * 4])
    elig = np.array([[1, 1, 0, 1], [1, 1, 1, 1], [1, 1, 1, 1], [1] * 4])
    positives = [[0, 1], [0, 2, 3], [1, 2], []]
    clusters = {0: "fold-a", "1": "fold-a", 2: 7}
    config = dict(min_k1=1, max_k1=3)
    fit = fit_joint_staircase(s1, s2, elig, positives, cluster_ids_dev=clusters,
                              n_grid1=10, n_grid2=10, work_per_stage1_cand=0.1, **config)
    path = np.array(fit["path"])
    np.testing.assert_equal(path[0], [-np.inf, -np.inf])
    np.testing.assert_equal(path[-1], [fit["grid1"][-1], fit["grid2"][-1]])
    assert len(path) == len(fit["grid1"]) + len(fit["grid2"]) - 1
    assert np.all(path[1:] >= path[:-1])
    assert np.all(np.count_nonzero(path[1:] > path[:-1], axis=1) == 1)
    assert fit["n_dev_units"] == 2
    assert 90 not in fit["grid1"]
    assert 90 not in fit["grid2"]
    for i, a in enumerate(fit["grid1"]):
        for j, b in enumerate(fit["grid2"]):
            metrics = evaluate_joint_cascade_losses(
                s1, s2, elig, positives, a, b, cluster_ids_eval=clusters, **config,
            )
            assert fit["dev_loss"][i, j] == pytest.approx(metrics["L_total"])
            assert fit["dev_work"][i, j] == pytest.approx(
                0.1 * metrics["mean_cands_stage1"] + metrics["mean_3d_pass"]
            )


def test_greedy_prefers_zero_loss_work_savings():
    s1 = np.array([[3, 2, 1, 0]])
    s2 = np.array([[3, 1, 1, 1]])
    fit = fit_joint_staircase(s1, s2, np.ones_like(s1), [[0]], n_grid1=1, n_grid2=1)
    assert fit["path"][:2] == [(-np.inf, -np.inf), (3.0, -np.inf)]


def test_dense_work_grids_preserve_inclusive_thresholds():
    rng = np.random.default_rng(50)
    s1, s2 = rng.uniform(-1, 1, (2, 12, 200)).astype(np.float32)
    s1[:, ::4] = np.float32(0.1)
    s2[:, ::5] = np.nextafter(np.float32(0.1), np.float32(np.inf))
    elig = rng.random(s1.shape) > 0.1
    positives = [np.arange(0, 200, 10)] * len(s1)
    fit = fit_joint_staircase(s1, s2, elig, positives)
    for i, a in enumerate(fit["grid1"]):
        for j in range(0, len(fit["grid2"]), 12):
            b = fit["grid2"][j]
            stage1 = s1 >= a
            stage3d = stage1 & elig & (s2 >= b)
            expected = (0.4 * stage1.sum() + stage3d.sum()) / len(s1)
            assert fit["dev_work"][i, j] == pytest.approx(expected)


def test_held_out_calibration_selects_last_feasible_point_with_exact_cluster_bound():
    s1_dev = np.array([[3, 2, 1, 0], [4, 1, 2, 0]])
    s2_dev = np.array([[4, 3, 2, 1], [4, 3, 2, 1]])
    path = fit_joint_staircase(s1_dev, s2_dev, np.ones_like(s1_dev), [[0, 2], [0]])["path"]
    s1 = np.array([[4, 3, 2, 1], [4, 3, 2, 1], [4, 3, 2, 1], [4, 3, 2, 1]])
    s2 = np.array([[5, 4, 3, 2], [5, 4, 3, 2], [5, 4, 3, 2], [5, 4, 3, 2]])
    elig = np.ones_like(s1, dtype=bool)
    positives = [[0, 1], [2], [0, 1, 2, 3], [0]]
    clusters = ["a", "a", "b", "c"]
    alpha = 0.45
    bounds = []
    for a, b in path:
        missed = [sum(s1[r, p] < a or s2[r, p] < b for p in ps) / len(ps)
                  for r, ps in enumerate(positives)]
        bounds.append((1 + (missed[0] + missed[1]) / 2 + missed[2] + missed[3]) / 4)
    j = max(i for i, upper in enumerate(bounds) if upper <= alpha)
    result = calibrate_joint_cascade(s1, s2, elig, positives, path,
                                     cluster_ids_cal=clusters, alpha=alpha)
    assert result["certified"] and not result["full_set_fallback"]
    assert result["path_index"] == j < len(path) - 1
    assert (result["lambda1"], result["lambda2"]) == path[j]
    assert result["crc_upper"] == pytest.approx(bounds[j])
    assert result["crc_upper"] <= alpha < bounds[j + 1]


def test_permanent_misses_including_nonfinite_stage_scores():
    s1 = np.array([[10, 9, 8, -np.inf, np.nan, np.inf, 5, 4]])
    s2 = np.array([[2, 2, 2, 2, 2, 2, -np.inf, np.nan]])
    elig = np.array([[0, 1, 1, 1, 1, 1, 1, 1]])
    pos = [[0, 1, 2, 3, 4, 5, 6, 7]]
    # +inf occupies rank 1 and remains ineligible. Column 2 is clipped.
    ranks = rank_index(s1)
    result = calibrate_joint_cascade(s1, s2, elig, pos, [(-np.inf, -np.inf), (9, 2)],
                                     alpha=0.9, max_k1=3, ranks_cal=ranks)
    assert not result["certified"] and result["full_set_fallback"]
    assert result["path_index"] == -1
    assert (result["lambda1"], result["lambda2"]) == (-math.inf, -math.inf)
    assert result["calibration_fnr"] == 7 / 8
    assert result["crc_upper"] == (1 + 7 / 8) / 2
    metrics = evaluate_joint_cascade_losses(
        s1, s2, elig, pos, -np.inf, -np.inf, max_k1=3, ranks_eval=ranks,
    )
    assert metrics["L_1"] == 6 / 8
    assert metrics["L_total"] == 7 / 8
    assert metrics["L_add"] == 1 / 8
    assert metrics["stage1_work_fraction"] == 2 / 8
    assert metrics["stage3d_work_fraction"] == 1 / 8
    uncapped = evaluate_joint_cascade_losses(s1, s2, elig, pos, -np.inf, -np.inf)
    assert uncapped["L_total"] == 6 / 8
    assert uncapped["L_1"] == 3 / 8


@pytest.mark.parametrize("path", [[], [(0, 0), (-1, 1)], [(0, 0), (1, -1)], [(0, np.nan)]])
def test_invalid_path_is_rejected(path):
    with pytest.raises(ValueError, match="path must be"):
        calibrate_joint_cascade([[1]], [[1]], [[1]], [[0]], path)


def test_cluster_weighting_and_eligible_queries():
    scores = np.ones((4, 1))
    elig = [[1], [1], [0], [0]]
    pos = [[0], [0], [0], []]
    for labels in ({0: 1, "1": "1", 2: 7}, [1, "1", 7, "excluded"]):
        result = calibrate_joint_cascade(scores, scores, elig, pos, [(-np.inf, -np.inf)],
                                         alpha=2 / 3, cluster_ids_cal=labels)
        assert result["n_units"] == 2
        assert result["n_eligible_queries"] == 3
        assert result["certified"]
        assert result["calibration_fnr"] == 0.5
        assert result["crc_upper"] == 2 / 3
    with pytest.raises(KeyError, match="2"):
        fit_joint_staircase(scores, scores, elig, pos, cluster_ids_dev={0: "a", 1: "a"})
    with pytest.raises(ValueError, match="one cluster label"):
        fit_joint_staircase(scores, scores, elig, pos, cluster_ids_dev=[0, 0, 1])
    with pytest.raises(ValueError, match="no joint cascade query"):
        calibrate_joint_cascade([[1]], [[1]], [[1]], [[]], [(0, 0)])


def test_min_k1_overrides_threshold_with_column_order_on_ties():
    s1 = [[-2.0, -2.0, -4.0]]
    s2 = [[5.0, 5.0, 5.0]]
    elig, pos = [[1, 1, 1]], [[0]]
    path = [(-math.inf, -math.inf), (math.inf, 5)]
    result = calibrate_joint_cascade(s1, s2, elig, pos, path, alpha=0.5, min_k1=1)
    assert result["certified"] and result["path_index"] == 1
    metrics = evaluate_joint_cascade_losses(s1, s2, elig, pos, math.inf, 5, min_k1=1)
    assert metrics["L_1"] == metrics["L_total"] == 0
    assert metrics["mean_cands_stage1"] == 1
    assert metrics["mean_3d_pass"] == 1
    clipped = evaluate_joint_cascade_losses(s1, s2, elig, pos, math.inf, 5,
                                            min_k1=3, max_k1=1)
    assert clipped["mean_cands_stage1"] == 1


def test_1d_gate_accepts_legacy_and_stage1_pre3d_dumps(tmp_path):
    rows = [
        ("qname", "tname", "Lq", "Lt", "fwd", "score_1d", "elig3d"),
        ("0", "a", "4", "9", "12", "6", "1"),
        ("0", "b", "4", "4", "15", "10", "1"),
        ("1", "c", "9", "9", "3", "-1", "0"),
    ]
    legacy = tmp_path / "legacy.tsv"
    stage1 = tmp_path / "stage1.tsv"
    legacy.write_text("".join("\t".join(row) + "\n" for row in rows))
    stage1.write_text("".join("\t".join((*row, s1)) + "\n"
                              for row, s1 in zip(rows, ("s1", "0.125", "0.5", "0.25"))))
    pos = {0: ["a", "b"], "1": ["c"]}
    kwargs = dict(cluster_by_query={0: "a", "1": "b"}, alpha_add=0.5)
    results = [calibrate_1d_gate(path, pos, **kwargs) for path in (legacy, stage1)]
    assert results[0] == results[1]
    assert results[0]["certified"] and results[0]["lambda_"] == 5
    assert results[0]["crc_upper"] == 0.5


def test_joint_validates_elig3d_and_reports_permanent_misses():
    s = np.array([[5.0, 4.0], [3.0, 2.0]])
    pos = [[0, 1], [0]]
    path = [(-math.inf, -math.inf), (3.0, 2.0)]
    for bad_elig in (
        np.array([[1.0, np.nan], [1.0, 1.0]]),
        np.array([[1, 2], [1, 1]]),
        np.array([[1 + 0j, 0j], [1 + 0j, 1 + 0j]]),
    ):
        with pytest.raises(ValueError, match="elig3d"):
            calibrate_joint_cascade(s, s, bad_elig, pos, path, alpha=0.5)
        with pytest.raises(ValueError, match="elig3d"):
            fit_joint_staircase(s, s, bad_elig, pos)

    clean = calibrate_joint_cascade(s, s, np.array([[1, 1], [1, 1]], dtype=np.int8), pos, path, alpha=0.5)
    assert clean["base_calibration_fnr"] == 0.0
    assert not clean["has_permanent_misses"]

    perm_miss = calibrate_joint_cascade(s, s, [[1, 0], [1, 1]], pos, path, alpha=0.5)
    assert perm_miss["base_calibration_fnr"] == pytest.approx(0.25)
    assert perm_miss["has_permanent_misses"]


@pytest.mark.parametrize("normalized", [False, True])
def test_diag_stage1_split_c1_and_joint_calibration(normalized):
    from zerop.calibrate import clipped_mask, fnr_crc_threshold, per_query_znorm

    raw = np.tile([53.0, 3.0, -8.0, -39.0], (24, 1)) + np.arange(24)[:, None] * 0.25
    s1 = per_query_znorm(raw) if normalized else raw
    s2 = np.tile([12.0, 2.0, 7.0, 1.0], (24, 1))
    elig = np.ones_like(s2, dtype=bool)
    positives = [[0]] * len(s1)
    dev, cal, test = slice(0, 8), slice(8, 16), slice(16, 24)
    path = fit_joint_staircase(s1[dev], s2[dev], elig[dev], positives[dev], n_grid1=8, n_grid2=8)["path"]
    c1 = fnr_crc_threshold(s1[cal], positives[cal], alpha=0.2, k_min=0, k_max=4)
    assert c1["certified"] and c1["lambda_"] > 1
    selected = clipped_mask(s1[test], rank_index(s1[test]), c1["lambda_"], 0, 4)
    assert selected[:, 0].all() and not selected[:, 1:].any()
    fit = calibrate_joint_cascade(s1[cal], s2[cal], elig[cal], positives[cal], path, alpha=0.2)
    assert fit["certified"] and fit["lambda1"] > 1
    replay = evaluate_joint_cascade_losses(s1[test], s2[test], elig[test], positives[test],
                                           fit["lambda1"], fit["lambda2"])
    assert replay["L_total"] == 0 and replay["mean_3d_pass"] == 1
