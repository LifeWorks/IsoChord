"""Stage-1 exclusive-fold conformal calibration, z-norm, and CQR fixtures."""
from __future__ import annotations

import numpy as np
import pytest

from zerop.calibrate import (
    CQR_STAGE1_FEATURES, build_scop_positives, clipped_mask, cqr_stage1_features,
    evaluate_cqr_from_stage1, fit_cqr_from_stage1, fnr_crc_threshold, per_query_znorm, rank_index,
)


@pytest.mark.parametrize("level, expected", [
    ("fold_excl", [[3], [3], [3], [0, 1, 2], [], []]),
    ("sfam_excl", [[2], [2], [0, 1], [], [], []]),
    ("fam", [[1], [0], [], [], [], []]),
    ("fold_incl", [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2], [], []]),
    ("sfam_incl", [[1, 2], [0, 2], [0, 1], [], [], []]),
])
def test_build_scop_positives(level, expected):
    labels = ["a.1.1.1", "a.1.1.1", "a.1.1.2", "a.1.2.1", "b.1.1.1", "a.10.1.1"]
    positives, folds = build_scop_positives(labels, level)
    assert [ids.tolist() for ids in positives] == expected
    np.testing.assert_array_equal(folds, ["a.1", "a.1", "a.1", "a.1", "b.1", "a.10"])


@pytest.mark.parametrize("n_quantiles", [None, 2001])
def test_exclusive_fold_crc_calibration_and_validation(n_quantiles):
    labels = ["a.1.1.1", "a.1.1.1", "a.1.1.2", "a.1.2.1", "a.2.1.1", "a.2.2.1",
              "b.1.1.1", "b.1.2.1", "c.1.1.1"]
    positives, folds = build_scop_positives(labels)
    scores = np.zeros((len(labels), len(labels)))
    scores[:3, :3] = 10
    scores[:3, 3] = [1, 3, 3]
    scores[3, :3] = [1, 3, 3]
    scores[4, 5] = scores[5, 4] = 3
    scores[6, 7], scores[7, 6] = 3, 2
    np.fill_diagonal(scores, -np.inf)
    cal, held = slice(0, 6), slice(6, None)
    assert set(folds[cal]).isdisjoint(folds[held])
    result = fnr_crc_threshold(scores[cal], positives[cal], alpha=0.45, cluster_ids_cal=folds[cal],
                               k_min=0, k_max=len(labels), n_quantiles=n_quantiles)
    assert result["certified"] and result["n_units"] == 2
    assert result["lambda_"] == 3
    assert result["calibration_fnr"] == pytest.approx(1 / 6)
    assert result["crc_upper"] == pytest.approx((1 + 1 / 3) / 3)
    mask = clipped_mask(scores[held], rank_index(scores[held]), result["lambda_"], 0, len(labels))
    assert [row[pos].tolist() for row, pos in zip(mask, positives[held], strict=True)] == [[True], [False], []]


def test_per_query_znorm_fp64_eligibility_and_empty_rows():
    scores = np.array([[15, 4, -8, np.inf, 2, np.nan], [8, 8, 8, 9000, 8, 42],
                       [np.nan, -np.inf, np.nan, np.nan, -np.inf, 99]], dtype=np.float32)
    mask = np.array([1, 1, 1, 0, 1, 0], dtype=bool)
    got = per_query_znorm(scores, self_tids=[0, 1, -1], alignable=mask)
    oracle = np.array([4, -8, 2], dtype=np.float64)
    np.testing.assert_allclose(got[0, [0, 1, 2, 4]],
                               (scores[0, [0, 1, 2, 4]] - oracle.mean()) / oracle.std())
    np.testing.assert_equal(got[1], [0, 0, 0, 9000, 0, 42])
    np.testing.assert_equal(got[2], scores[2])
    np.testing.assert_equal(per_query_znorm([[3.0]]), [[0.0]])
    np.testing.assert_allclose(per_query_znorm([[8.0, 8.0000002]]), [[-0.1, 0.1]], atol=1e-8)
    shifted = np.array([[1e8, 1e8+1, 1e8-1, 1e8+2]], dtype=np.float64)
    np.testing.assert_allclose(per_query_znorm(shifted), (shifted-shifted.mean())/shifted.std())
    with pytest.raises(ValueError, match="one target column"):
        per_query_znorm(scores, self_tids=[9, 1, 0])


def test_cqr_unbounded_stage1_fit_and_evaluation():
    n = 30
    s1 = np.tile(np.linspace(-60, 80, 6), (n, 1)) + np.linspace(-3, 3, n)[:, None]
    lq = np.repeat([48, 75, 120], 10)[:, None]
    lt = np.array([96, 185, 120, 105, 64, 21])
    s2 = 40.0 + np.arange(s1.size).reshape(s1.shape) % 17
    rank = np.broadcast_to(np.arange(5, -1, -1), s1.shape)
    s3 = s2 * (0.35 + 0.003 * s1 + 0.002 * (np.arange(s1.size).reshape(s1.shape) % 7))
    dev = np.r_[0:6, 10:16, 20:26]
    cal = np.r_[6:9, 16:19, 26:29]
    test = [9, 19, 29]
    model = fit_cqr_from_stage1(s1, s2, s3, query_lengths=lq, target_lengths=lt, s1_rank=rank,
                                dev=dev, cal=cal, alpha=0.2)
    x = cqr_stage1_features(s1, s2, lq, lt, rank)
    assert tuple(model["features"]) == CQR_STAGE1_FEATURES
    np.testing.assert_array_equal(x[..., 6], s1)
    np.testing.assert_array_equal(x[..., 7], np.log1p(rank))
    np.testing.assert_allclose(model["center"], x[dev].reshape(-1, 8).mean(axis=0))
    np.testing.assert_allclose(model["scale"], np.maximum(1e-12, x[dev].reshape(-1, 8).std(axis=0)))
    altered_s3 = s3.copy()
    altered_s3[cal] *= 0.8
    altered = fit_cqr_from_stage1(s1, s2, altered_s3, query_lengths=lq, target_lengths=lt, s1_rank=rank,
                                  dev=dev, cal=cal, alpha=0.2)
    assert all(model[field] == altered[field] for field in ("center", "scale", "bias", "w1", "w2"))
    assert model["bin_eta"] != altered["bin_eta"]
    args = dict(query_lengths=lq[test], target_lengths=lt, s1_rank=rank[test])
    bounds = evaluate_cqr_from_stage1(model, s1[test], s2[test], **args)
    clipped_stage1 = evaluate_cqr_from_stage1(model, np.clip(s1[test], -1, 1), s2[test], **args)
    assert np.max(np.abs(bounds - clipped_stage1)) > 1
    xy = x[test]
    z = (xy - model["center"]) / model["scale"]
    b = np.searchsorted(model["min_len_bin_edges"], np.minimum(lq[test], lt), side="left")
    expected = s2[test] * np.clip(model["bias"] + z @ model["w1"] + z**2 @ model["w2"]
                                  + np.asarray(model["bin_eta"])[b], 0, 1)
    np.testing.assert_allclose(bounds, expected)
    assert np.all((0 <= bounds) & (bounds <= s2[test]))
    with pytest.raises(ValueError, match="must be disjoint"):
        fit_cqr_from_stage1(s1, s2, s3, query_lengths=lq, target_lengths=lt, s1_rank=rank,
                            dev=dev, cal=[0, 7])


def test_cqr_sparse_bin_uses_full_upper_bound():
    score = np.linspace(1, 10, 12)
    model = fit_cqr_from_stage1(score*20, score, 0.5*score, query_lengths=15,
                                target_lengths=25, s1_rank=0, dev=np.arange(10), cal=[10], alpha=0.05)
    np.testing.assert_equal(evaluate_cqr_from_stage1(model, -80, 10, query_lengths=90,
                                                    target_lengths=140, s1_rank=8), 10)
