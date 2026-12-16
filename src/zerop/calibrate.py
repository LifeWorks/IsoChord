"""Calibration of 0p scores: conformal risk control, Learn-then-Test FDR and Venn-Abers.

Ports of the methods used in the paper (Boger et al., Nat. Commun. 2025 conventions):

* :func:`fnr_crc_threshold` -- exact-breakpoint conformal risk control for the per-query
  false-negative rate of the clipped candidate set C_q(lam) = {rank <= k_min} U {s >= lam, rank <= k_max},
  optionally aggregated over fold clusters.
* :func:`ltt_fdr_threshold` -- Learn-then-Test FDR control (CLT p-values).
* :func:`venn_abers` -- exact simplified Venn-Abers (isotonic PAV) probability bands.
* :class:`SVALookup` -- precomputed SCOPe/CATH Venn-Abers lookup tables shipped with the package.
* :class:`Stage2CRCLookup` -- precomputed SCOPe/CATH Stage-2 score cutoffs for conformal FNR control.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from importlib import resources

import numpy as np

from . import constants as K


SCOP_POSITIVE_LEVELS = ("fold_excl", "sfam_excl", "fam", "fold_incl", "sfam_incl")


def build_scop_positives(labels, level="fold_excl"):
    """Return positive column indices per domain and its fold ID.

    Supply a full SCOP(e) classification such as ``a.1.2.3`` for each domain
    in matrix order. Its first two, three and four fields identify the fold,
    superfamily and family. Exclusive levels exclude the next finer group.
    Every level excludes the query itself. Fold IDs are the CRC cluster IDs
    for all five levels, including family and superfamily calibration.
    """
    if level not in SCOP_POSITIVE_LEVELS:
        raise ValueError(f"positive level must be one of {', '.join(SCOP_POSITIVE_LEVELS)}")
    parts = [label.split(".") for label in labels]
    if any(len(label) != 4 or not all(label) for label in parts):
        raise ValueError("each SCOP label must be a four-field classification (e.g. a.1.2.3)")
    fold, sfam, fam = (
        np.array([".".join(label[:depth]) for label in parts], dtype=str)
        for depth in (2, 3, 4)
    )
    group, excluded = {
        "fold_excl": (fold, sfam),
        "sfam_excl": (sfam, fam),
        "fam": (fam, None),
        "fold_incl": (fold, None),
        "sfam_incl": (sfam, None),
    }[level]
    members = defaultdict(list)
    for i, label in enumerate(group):
        members[label].append(i)
    members = {label: np.asarray(ids, dtype=np.intp) for label, ids in members.items()}
    positives = []
    for i, label in enumerate(group):
        ids = members[label]
        keep = ids != i if excluded is None else excluded[ids] != excluded[i]
        positives.append(ids[keep])
    return positives, fold


def per_query_znorm(scores, *, self_tids=None, alignable=None):
    """Return GPU-style Stage-1 z-scores, using FP64 population moments.

    Square all-vs-all inputs default to diagonal self IDs. Pass one target
    column per query in ``self_tids`` (use -1 when absent) for other ID layouts.
    Rectangular inputs default to no self matches. Finite, alignable non-self
    entries determine the moments. The same transform applies to a finite self
    score so admission can independently include it. If no eligible target
    contributes, finite alignable scores become zero.
    """
    scores = np.asarray(scores)
    if scores.ndim != 2:
        raise ValueError("scores must be a 2-D matrix")
    nq, nt = scores.shape
    if self_tids is None:
        self_tids = np.arange(nq) if nq == nt else np.full(nq, -1)
    self_tids = np.asarray(self_tids)
    if (self_tids.shape != (nq,) or self_tids.dtype.kind not in "iu"
            or np.any((self_tids < -1) | (self_tids >= nt))):
        raise ValueError("self_tids must contain one target column or -1 per query")
    if alignable is None:
        alignable = np.ones(nt, dtype=bool)
    alignable = np.asarray(alignable, dtype=bool)
    if alignable.shape != (nt,):
        raise ValueError("alignable must contain one flag per target")

    out = scores.astype(np.float64, copy=True)
    for row, self_tid in zip(out, self_tids):
        valid = np.isfinite(row) & alignable
        eligible = valid.copy()
        if self_tid >= 0:
            eligible[self_tid] = False
        sample = row[eligible]
        if sample.size:
            mu = sample.mean()
            sd = max(1e-6, sample.std())
            row[valid] = (row[valid] - mu) / sd
        else:
            row[valid] = 0.0
    return out


CQR_STAGE1_FEATURES = (
    "score_1d", "score_1d/sqrt(min_len)", "score_1d/min_len", "min_len/max_len",
    "log(min_len)", "log(max_len)", "s1", "log1p(s1_rank)",
)
_CQR_FULL_BOUND = np.finfo(np.float64).max

#: Shipped cross-database Mondrian CQR models for ``--bnb-cqr`` (alpha = 0.05), fit on the MIT
#: ``--rescore3d`` score ``sw * sqrt(TM_ms * lrLDDT)`` (aa14, ca_reflect, 55*cos - 20, Stage-1
#: top-1000). ``scope_a005`` is fit on SCOPe40 (use it on other galleries, e.g. CATH S40);
#: ``cath_a005`` is fit on CATH S40 (use it on e.g. SCOPe40). Checks: tests/test_cqr_tmms.py.
CQR_MODELS = {
    "scope_a005": "cqr_mondrian_scope_tmms_a005_20261211_97f7ee5f.json",
    "cath_a005": "cqr_mondrian_cath_tmms_a005_20261211_97f7ee5f.json",
}


def cqr_model_path(name: str = "cath_a005") -> str:
    """Filesystem path of a shipped ``--bnb-cqr`` model JSON (a ``CQR_MODELS`` key)."""
    if name not in CQR_MODELS:
        raise KeyError(f"unknown CQR model {name!r}; choose from {sorted(CQR_MODELS)}")
    return str(resources.files("zerop.data").joinpath("cqr", CQR_MODELS[name]))


def cqr_stage1_features(s1, s2, query_lengths, target_lengths, s1_rank):
    """Build the native Mondrian feature order from scores and zero-based ranks.

    Lengths and ranks must broadcast to the shape of the paired scores.
    Stage-1 scores retain their original units.
    """
    s1, s2, lq, lt, rank = np.broadcast_arrays(
        *[np.asarray(x, dtype=np.float64) for x in (s1, s2, query_lengths, target_lengths, s1_rank)]
    )
    lo, hi = np.minimum(lq, lt), np.maximum(lq, lt)
    if (not np.all(np.isfinite(lo) & np.isfinite(hi) & (lo > 0))
            or not np.all(np.isfinite(rank) & (rank >= 0) & (rank == np.floor(rank)))):
        raise ValueError("CQR requires positive finite lengths and nonnegative integer ranks")
    return np.stack((s2, s2 / np.sqrt(lo), s2 / lo, lo / hi, np.log(lo), np.log(hi),
                     s1, np.log1p(rank)), axis=-1)


def _cqr_predict(features, model):
    z = (features - model["center"]) / model["scale"]
    return model["bias"] + z @ model["w1"] + (z * z) @ model["w2"]


def fit_cqr_from_stage1(s1, s2, s3, *, query_lengths, target_lengths, s1_rank,
                        dev, cal, eligible=None, alpha=0.05, min_len_bin_edges=(50, 100)):
    """Fit a one-sided Mondrian CQR model for Stage-3 scores using Stage-1 and SW.

    All pair inputs broadcast to the score shape. ``dev`` and ``cal`` are
    disjoint integer row-index sequences (or boolean row masks). A matrix row
    is one query, and a 1-D input treats each pair as one row. Use
    ``eligible`` to select pairs with an observed Stage-3 score. Fitting uses
    a quadratic upper quantile of s3 / s2 on development rows and calibrates
    residual order statistics on the calibration rows in each length bin.
    The output uses the ``--bnb-cqr`` JSON schema. Fitting requires SciPy.
    """
    if not 0 < alpha < 1:
        raise ValueError("CQR alpha must be in (0, 1)")
    edges = np.asarray(min_len_bin_edges, dtype=np.float64)
    if (edges.ndim != 1 or not np.all(np.isfinite(edges) & (edges > 0))
            or not np.all(edges[1:] > edges[:-1])):
        raise ValueError("CQR length-bin edges must be positive, finite and strictly increasing")
    s1, s2, s3 = map(np.asarray, (s1, s2, s3))
    if s1.ndim not in (1, 2) or s2.shape != s1.shape or s3.shape != s1.shape:
        raise ValueError("CQR stage scores must be matching 1-D or 2-D arrays")
    n = len(s1)

    def split_rows(rows):
        rows = np.asarray(rows)
        if rows.dtype == np.bool_ and rows.shape == (n,):
            return np.flatnonzero(rows)
        if rows.ndim != 1 or rows.dtype.kind not in "iu" or np.any((rows < 0) | (rows >= n)):
            raise ValueError("CQR split must specify valid row indices")
        if len(np.unique(rows)) != len(rows):
            raise ValueError("CQR split contains duplicate rows")
        return rows

    dev, cal = split_rows(dev), split_rows(cal)
    if np.intersect1d(dev, cal).size:
        raise ValueError("CQR development and calibration rows must be disjoint")
    use = np.isfinite(s1) & np.isfinite(s2) & np.isfinite(s3) & (s2 > 0)
    if eligible is not None:
        use &= np.broadcast_to(np.asarray(eligible, dtype=bool), s1.shape)
    lq, lt, rank = [np.broadcast_to(x, s1.shape) for x in (query_lengths, target_lengths, s1_rank)]

    def select(rows):
        where = use[rows]
        one = s2[rows][where]
        y = s3[rows][where].astype(np.float64) / one
        if not len(y):
            raise ValueError("each CQR split needs eligible pairs with positive SW scores")
        if np.any((y < 0) | (y > 1 + 1e-6)):
            raise ValueError("CQR Stage-3 scores must be in [0, Stage-2 score] for the multiplier model")
        q_len, t_len = lq[rows][where], lt[rows][where]
        x = cqr_stage1_features(s1[rows][where], one, q_len, t_len, rank[rows][where])
        return x, np.minimum(y, 1), np.minimum(q_len, t_len)

    x_dev, y_dev, _ = select(dev)
    x_cal, y_cal, lengths_cal = select(cal)
    center = x_dev.mean(axis=0)
    scale = np.maximum(x_dev.std(axis=0), 1e-12)
    z = (x_dev - center) / scale
    design = np.column_stack((np.ones(len(z)), z, z * z))

    # Regularized, smoothed pinball loss for the additive quadratic quantile.
    try:
        from scipy.optimize import minimize
    except ImportError as exc:
        raise ImportError("fit_cqr_from_stage1 requires scipy") from exc

    penalty = np.diag([0.0] + [1e-5] * (design.shape[1] - 1))
    eig, basis = np.linalg.eigh(design.T @ design / len(design) + penalty)
    whiten = (basis / np.sqrt(eig)) @ basis.T
    fit_design = design @ whiten
    fit_penalty = whiten.T @ penalty @ whiten

    def objective(coef):
        residual = y_dev - fit_design @ coef
        distance = np.hypot(residual, 0.002)
        side = 0.5 - alpha
        gradient = fit_design.T @ (-0.5 * residual / distance - side) / len(residual)
        regularization = fit_penalty @ coef
        return (np.mean(0.5 * distance + side * residual) + 0.5 * (coef @ regularization),
                gradient + regularization)

    start = np.zeros(design.shape[1])
    start[0] = np.quantile(y_dev, 1 - alpha)
    fit = minimize(objective, np.linalg.solve(whiten, start), jac=True, method="L-BFGS-B",
                   options={"maxiter": 350, "ftol": 1e-11, "gtol": 2e-7})
    if not fit.success or not np.all(np.isfinite(fit.x)):
        raise RuntimeError(f"CQR fit failed: {fit.message}")
    coef = whiten @ fit.x
    model = dict(schema="zerop_cqr_quad_mondrian_v1", alpha=float(alpha),
                 features=list(CQR_STAGE1_FEATURES), center=center.tolist(), scale=scale.tolist(),
                 bias=float(coef[0]), w1=coef[1:9].tolist(), w2=coef[9:].tolist(),
                 min_len_bin_edges=edges.tolist())
    residuals = y_cal - _cqr_predict(x_cal, model)
    bins = np.searchsorted(edges, lengths_cal, side="left")
    eta = []
    for b in range(len(edges) + 1):
        values = residuals[bins == b]
        k = math.ceil((len(values) + 1) * (1 - alpha))
        # A bin without the required order statistic falls back to the full
        # [0, s2] bound. The finite sentinel is compatible with the JSON schema.
        eta.append(float(np.partition(values, k - 1)[k - 1]) if k <= len(values) else float(_CQR_FULL_BOUND))
    model["bin_eta"] = eta
    return model


def evaluate_cqr_from_stage1(model, s1, s2, *, query_lengths, target_lengths, s1_rank):
    """Evaluate calibrated 3D score upper bounds with the model's original Stage-1 units."""
    if (model["schema"] != "zerop_cqr_quad_mondrian_v1"
            or tuple(model["features"]) != CQR_STAGE1_FEATURES):
        raise ValueError("invalid Mondrian CQR model schema or feature order")
    features = cqr_stage1_features(s1, s2, query_lengths, target_lengths, s1_rank)
    lengths = np.minimum(query_lengths, target_lengths)
    bins = np.searchsorted(model["min_len_bin_edges"], lengths, side="left")
    eta = np.asarray(model["bin_eta"])[bins]
    upper = _cqr_predict(features, model) + np.where(eta == _CQR_FULL_BOUND, 0.0, eta)
    return np.maximum(s2, 0) * np.where(eta == _CQR_FULL_BOUND, 1.0, np.clip(upper, 0, 1))


# ---------------------------------------------------------------------------
# Conformal risk control (FNR) on clipped candidate sets
# ---------------------------------------------------------------------------
def rank_index(S):
    """rank[r, c] = 1-based rank of column c in row r (score desc, column asc on ties)."""
    S = np.asarray(S)
    n, N = S.shape
    order = np.argsort(-S, axis=1, kind="stable")
    ranks = np.empty((n, N), np.int32)
    rows = np.broadcast_to(np.arange(n)[:, None], (n, N))
    ranks[rows, order] = np.broadcast_to(np.arange(1, N + 1, dtype=np.int32)[None, :], (n, N))
    return ranks


def clipped_mask(S, ranks, lam, k_min: int = 32, k_max: int = 4096):
    fin = np.isfinite(S)
    return fin & (((S >= lam) & (ranks <= k_max)) | (ranks <= k_min))


def _fnr_crc_cutoffs(pos_scores, always, npos, alpha_values, clusters, n_quantiles):
    """Search a monotone CRC grid using only the per-query positive scores."""
    npos = np.asarray(npos, dtype=np.float64)
    if not len(npos):
        raise ValueError("no calibration query has a positive")
    finite = np.concatenate(pos_scores)
    if n_quantiles is None:
        grid = np.r_[-np.inf, np.unique(finite), np.inf]
    else:
        if n_quantiles < 2:
            raise ValueError("n_quantiles must be at least 2")
        if finite.size:
            quantiles = np.quantile(finite, np.linspace(0, 1, n_quantiles))
            grid = np.unique(quantiles.astype(np.result_type(finite.dtype, np.float32)))
        else:
            grid = np.array([-np.inf])
    if clusters is None:
        unit_index, sizes = np.arange(len(npos)), np.ones(len(npos), dtype=np.intp)
    else:
        unit_ids = {label: i for i, label in enumerate(sorted(set(clusters)))}
        unit_index = np.array([unit_ids[label] for label in clusters], dtype=np.intp)
        sizes = np.bincount(unit_index)
    n_units = len(sizes)
    cache = {}

    def risk(cutoff):
        if cutoff not in cache:
            counts = np.fromiter((row.searchsorted(cutoff, side="left") for row in pos_scores),
                                 dtype=np.intp, count=len(npos))
            losses = (always + counts) / npos
            unit_losses = np.bincount(unit_index, weights=losses, minlength=n_units) / sizes
            cache[cutoff] = (unit_losses.mean(), (1.0 + unit_losses.sum()) / (n_units + 1))
        return cache[cutoff]

    results = []
    for alpha in alpha_values:
        lo, hi = 0, len(grid)
        while lo < hi:
            i = (lo + hi) // 2
            if risk(grid[i])[1] <= alpha:
                lo = i + 1
            else:
                hi = i
        cutoff = grid[lo - 1] if lo else -np.inf
        fnr, upper = risk(cutoff)
        results.append(dict(alpha=float(alpha), lambda_=float(cutoff), n_units=n_units,
                            calibration_fnr=float(fnr), crc_upper=float(upper), certified=bool(lo)))
    return results


def fnr_crc_from_positive_scores(positive_scores, alphas, *, cluster_ids=None, n_quantiles=None):
    """Calibrate an unclipped cutoff for each alpha from ragged positive scores.

    Empty rows are ineligible. Nonfinite positive scores are permanent misses.
    By default use all finite breakpoints. Supply ``n_quantiles=2001`` for the
    SCOPe40 report's calibration-positive quantile grid.
    """
    eligible = [(i, np.asarray(scores)) for i, scores in enumerate(positive_scores) if len(scores)]
    rows = [scores for _, scores in eligible]
    finite = [np.sort(row[np.isfinite(row)]) for row in rows]
    npos = np.array([len(row) for row in rows])
    always = npos - [len(row) for row in finite]
    clusters = None if cluster_ids is None else [cluster_ids[i] for i, _ in eligible]
    return _fnr_crc_cutoffs(finite, always, npos, alphas, clusters, n_quantiles)


def fnr_crc_threshold(scores_cal, pos_indices_cal, alpha: float, *, cluster_ids_cal=None,
                      k_min: int = 32, k_max: int = 4096, ranks_cal=None, n_quantiles=None):
    """Largest lambda whose CRC upper bound on the expected FNR is <= alpha.

    scores_cal: (n_cal, N) score matrix; pos_indices_cal: list of arrays of true-positive columns.
    A positive is missed iff rank > k_max or (score < lam and rank > k_min).

    To match the paper's primary unclipped fold-cluster conformal evaluation, pass
    ``cluster_ids_cal=<fold_ids>``, ``k_min=0``, and ``k_max=gallery_size``.
    Pass ``n_quantiles=2001`` to use the report's grid instead of exact breakpoints.
    """
    scores_cal = np.asarray(scores_cal)
    unclipped = ranks_cal is None and k_min == 0 and k_max >= scores_cal.shape[1]
    if unclipped:
        positives = [scores_cal[r, np.asarray(p, dtype=np.intp)] for r, p in enumerate(pos_indices_cal)]
        result, = fnr_crc_from_positive_scores(
            positives, [alpha], cluster_ids=cluster_ids_cal, n_quantiles=n_quantiles,
        )
        return dict(result, k_min=k_min, k_max=k_max)
    ranks_cal = rank_index(scores_cal) if ranks_cal is None else ranks_cal
    use = [r for r, pos in enumerate(pos_indices_cal) if len(pos) > 0]
    if not use:
        raise ValueError("no calibration query has a positive")
    pos_scores, always, npos = [], [], []
    for r in use:
        p = np.asarray(pos_indices_cal[r], dtype=np.int64)
        rk = ranks_cal[r, p]
        s = scores_cal[r, p]
        fin_p = np.isfinite(s)
        band = fin_p & (rk > k_min) & (rk <= k_max)
        pos_scores.append(np.sort(s[band]))
        always.append(int((~fin_p | (rk > k_max)).sum()))
        npos.append(len(p))
    clusters = None if cluster_ids_cal is None else [cluster_ids_cal[r] for r in use]
    result, = _fnr_crc_cutoffs(pos_scores, np.asarray(always), npos, [alpha], clusters, n_quantiles)
    return dict(result, k_min=k_min, k_max=k_max)


# ---------------------------------------------------------------------------
# Joint Stage-1 / 1D-to-3D conformal calibration
# ---------------------------------------------------------------------------
def _joint_inputs(s1, s2, elig3d, positives, clusters, min_k1, max_k1, ranks):
    s1, s2, elig3d = map(np.asarray, (s1, s2, elig3d))
    if s1.ndim != 2 or s2.shape != s1.shape or elig3d.shape != s1.shape:
        raise ValueError("joint cascade inputs must be matching 2-D matrices")
    if elig3d.dtype != np.bool_:
        if np.iscomplexobj(elig3d):
            raise ValueError("elig3d must contain boolean or finite 0/1 values")
        if elig3d.dtype.kind in ("i", "u"):
            if not np.all((elig3d == 0) | (elig3d == 1)):
                raise ValueError("elig3d must contain boolean or finite 0/1 values")
            elig3d = elig3d != 0
        else:
            try:
                elig_f = np.asarray(elig3d, dtype=np.float64)
            except (TypeError, ValueError) as exc:
                raise ValueError("elig3d must contain boolean or finite 0/1 values") from exc
            if not np.all((elig_f == 0.0) | (elig_f == 1.0)):
                raise ValueError("elig3d must contain boolean or finite 0/1 values")
            elig3d = elig_f != 0.0
    if len(positives) != len(s1):
        raise ValueError("expected one positive-index list per query")
    if min_k1 < 0 or max_k1 < 0:
        raise ValueError("Stage-1 rank limits must be nonnegative")
    if ranks is not None:
        ranks = np.asarray(ranks)
        if ranks.shape != s1.shape:
            raise ValueError("ranks must match the score matrix shape")

    counts = np.fromiter(map(len, positives), dtype=np.intp, count=len(s1))
    use = np.flatnonzero(counts)
    if not len(use):
        raise ValueError("no joint cascade query has a positive")
    counts = counts[use]
    if clusters is None:
        groups = [[i] for i in range(len(use))]
    else:
        if hasattr(clusters, "items"):
            labels = {str(k): str(v) for k, v in clusters.items()}
            labels = [labels[str(r)] for r in use]
        else:
            labels = np.asarray(clusters, dtype=object)
            if labels.shape != (len(s1),):
                raise ValueError("expected one cluster label per query")
            labels = [str(v) for v in labels[use]]
        by_cluster = {}
        for i, label in enumerate(labels):
            by_cluster.setdefault(label, []).append(i)
        groups = list(by_cluster.values())
    return s1, s2, elig3d, ranks, use, counts, groups


def _joint_rank_masks(s1, ranks, min_k1, max_k1):
    finite = np.isfinite(s1)
    if ranks is None and (min_k1 or max_k1):
        ranks = rank_index(s1)
    if max_k1:
        finite &= ranks <= max_k1
    return finite, ranks <= min_k1 if min_k1 else False


def _joint_positive_scores(s1, s2, elig3d, ranks, use, counts, positives, min_k1, max_k1):
    row = np.repeat(use, counts)
    col = np.concatenate([np.asarray(positives[r], dtype=np.intp) for r in use])
    if np.any((col < 0) | (col >= s1.shape[1])):
        raise ValueError("positive target index outside the gallery")
    a, b = s1[row, col], s2[row, col]
    if ranks is not None:
        rank = ranks[row, col]
    elif min_k1 or max_k1:
        rank = np.concatenate([
            rank_index(s1[r:r + 1])[0, positives[r]] for r in use
        ])
    else:
        rank = None
    avail1, floor = _joint_rank_masks(a, rank, min_k1, max_k1)
    avail2 = avail1 & (elig3d[row, col] != 0) & np.isfinite(b)
    # A floor score admits Stage-1 candidates even at a +inf threshold. The
    # availability masks still exclude permanent misses from both stages.
    return np.where(floor, np.inf, a), b, avail1, avail2


def _joint_grid(positives, work_sample, size):
    """Share the finite grid budget between positive breakpoints and work quantiles."""
    def quantiles(values, count):
        if not len(values) or not count:
            return np.empty(0)
        return np.quantile(values, np.linspace(0, 1, count), method="nearest")

    n_pos = ((size + 1) // 2 if len(work_sample) else size) if len(positives) else 0
    return np.r_[-np.inf, np.unique(np.r_[quantiles(positives, n_pos),
                                         quantiles(work_sample, size - n_pos)])]


def _joint_binner(grid):
    """Build a lookup for exact threshold bins, with search for ambiguous bins."""
    def search(scores):
        return np.searchsorted(grid, scores, side="right") - 1

    if len(grid) < 16 or grid.dtype.kind != "f" or grid.dtype.itemsize < 4:
        return search
    lo, hi = grid[1], grid[-1]
    width = float(hi) - float(lo)
    size = 4096
    scale = size / width
    limits = np.finfo(grid.dtype)
    if width > float(limits.max) or not float(limits.tiny) <= scale <= float(limits.max):
        return search
    scale = grid.dtype.type(scale)
    table = search(np.linspace(lo, hi, size + 1, dtype=grid.dtype))
    next_threshold = np.r_[grid[1:], np.inf]

    def bins(scores):
        index = np.minimum((np.clip(scores, lo, hi) - lo) * scale, size).astype(np.intp)
        result = table[index]
        # A lookup bucket can straddle actual thresholds. Check both ends of
        # the proposed interval to preserve exact ties and handle rounding.
        ambiguous = (scores < grid[result]) | (scores >= next_threshold[result])
        result[ambiguous] = search(scores[ambiguous])
        return result

    return bins


def _joint_work_hist(s1, s2, elig3d, ranks, use, grid1, grid2, min_k1, max_k1):
    # Bin each candidate by the largest threshold it survives. Reverse
    # cumulative sums then give counts for the entire grid in one pass.
    n1, n2 = len(grid1), len(grid2)
    stage1 = np.zeros(n1, dtype=np.int64)
    stage3d = np.zeros((n1, n2), dtype=np.int64)
    bins1, bins2 = _joint_binner(grid1), _joint_binner(grid2)
    for start in range(0, len(use), 64):
        rows = use[start:start + 64]
        a, b = s1[rows], s2[rows]
        rk = None if ranks is None else ranks[rows]
        avail1, floor = _joint_rank_masks(a, rk, min_k1, max_k1)
        i = bins1(a[avail1])
        if min_k1:
            i[floor[avail1]] = n1 - 1
        stage1 += np.bincount(i, minlength=n1)
        b = b[avail1]
        avail2 = (elig3d[rows][avail1] != 0) & np.isfinite(b)
        j = bins2(b[avail2])
        stage3d += np.bincount(i[avail2] * n2 + j, minlength=n1 * n2).reshape(n1, n2)
    return stage1, stage3d


def _joint_survival(hist):
    """Sum a two-dimensional histogram over the upper-right quadrant."""
    return hist[::-1, ::-1].cumsum(axis=0).cumsum(axis=1)[::-1, ::-1]


def fit_joint_staircase(
    s1_dev, s2_stat_dev, elig3d_dev, pos_indices_dev, *,
    cluster_ids_dev=None, min_k1: int = 0, max_k1: int = 0,
    n_grid1: int = 96, n_grid2: int = 96, work_per_stage1_cand: float = 0.4,
    ranks_dev=None,
) -> dict:
    """Learn a nested threshold path using only dev queries with positives.

    Scores and the eligibility mask have shape (queries, gallery). Positives are
    given as gallery column indices per query. Cluster labels can be an array
    indexed by query row or a mapping from integer/string row IDs. Each cluster
    contributes equally to dev loss. Work is averaged over eligible query rows;
    the default ``work_per_stage1_cand=0.4`` reflects the empirical AVX-512 VNNI-256
    1D SW vs. 2-pass TM-align per-pair cost ratio (~0.4) so the staircase does
    not over-widen Stage 1.
    A zero maximum means no rank cap. Default ranks use descending scores and
    ascending gallery columns to break ties.

    Each grid starts at -inf and contains up to its requested number of finite
    thresholds. The returned dev_loss and dev_work arrays are indexed by
    (grid1 index, grid2 index). The path advances one grid index per step.
    If ``calibrate_joint_cascade`` selects ``lambda2 == -inf``, callers should omit
    ``--gate-enable`` in CLI/kernel calls because ``--gate-thresh=-inf`` is rejected.
    """
    if n_grid1 < 1 or n_grid2 < 1:
        raise ValueError("joint grid sizes must be positive")
    if not math.isfinite(work_per_stage1_cand) or work_per_stage1_cand < 0:
        raise ValueError("Stage-1 work weight must be finite and nonnegative")
    s1, s2, elig3d, ranks, use, counts, groups = _joint_inputs(
        s1_dev, s2_stat_dev, elig3d_dev, pos_indices_dev, cluster_ids_dev,
        min_k1, max_k1, ranks_dev,
    )
    if ranks is None and (min_k1 or max_k1):
        ranks = rank_index(s1)
    p1, p2, _, avail_pos = _joint_positive_scores(
        s1, s2, elig3d, ranks, use, counts, pos_indices_dev, min_k1, max_k1,
    )
    # A bounded, deterministic sample supplies work quantiles. All eligible
    # candidates contribute to the exact work counts at the resulting grid.
    n_gallery = s1.shape[1]
    sample = np.linspace(0, len(use) * n_gallery - 1,
                         min(65536, len(use) * n_gallery), dtype=np.intp)
    row, col = use[sample // n_gallery], sample % n_gallery
    a, b = s1[row, col], s2[row, col]
    rk = None if ranks is None else ranks[row, col]
    avail1, floor = _joint_rank_masks(a, rk, min_k1, max_k1)
    avail2 = avail1 & (elig3d[row, col] != 0) & np.isfinite(b)
    grid1 = _joint_grid(p1[avail_pos & np.isfinite(p1)], a[avail1 & np.logical_not(floor)], n_grid1)
    grid2 = _joint_grid(p2[avail_pos], b[avail2], n_grid2)

    stage1, stage3d = _joint_work_hist(
        s1, s2, elig3d, ranks, use, grid1, grid2, min_k1, max_k1,
    )
    work = (work_per_stage1_cand * stage1[::-1].cumsum()[::-1, None]
            + _joint_survival(stage3d)) / len(use)

    q_weights = np.empty(len(use))
    for group in groups:
        q_weights[group] = 1.0 / (len(groups) * len(group))
    weights = np.repeat(q_weights / counts, counts)
    i = np.searchsorted(grid1, p1[avail_pos], side="right") - 1
    j = np.searchsorted(grid2, p2[avail_pos], side="right") - 1
    hist = np.bincount(i * len(grid2) + j, weights=weights[avail_pos],
                       minlength=len(grid1) * len(grid2))
    loss = np.clip(1.0 - _joint_survival(hist.reshape(work.shape)), 0.0, 1.0)
    # Keep mathematically equal losses nested through floating point rounding.
    loss = np.maximum.accumulate(np.maximum.accumulate(loss, axis=0), axis=1)

    i, j = 0, 0
    path = [(-math.inf, -math.inf)]
    while (i, j) != (len(grid1) - 1, len(grid2) - 1):
        moves = [(a, b) for a, b in ((i + 1, j), (i, j + 1))
                 if a < len(grid1) and b < len(grid2)]

        def efficiency(move):
            dl = loss[move] - loss[i, j]
            dw = work[i, j] - work[move]
            if dw == 0:
                return (0.0, -dl, dw)
            return (math.inf if dl <= 1e-15 else dw / dl, -dl, dw)

        i, j = max(moves, key=efficiency)
        path.append((float(grid1[i]), float(grid2[j])))
    assert all(a <= c and b <= d for (a, b), (c, d) in zip(path, path[1:]))
    return dict(path=path, grid1=grid1, grid2=grid2, dev_loss=loss, dev_work=work,
                min_k1=min_k1, max_k1=max_k1, n_dev_units=len(groups))


def calibrate_joint_cascade(
    s1_cal, s2_stat_cal, elig3d_cal, pos_indices_cal, path, *,
    cluster_ids_cal=None, alpha: float = 0.10, min_k1: int = 0, max_k1: int = 0,
    ranks_cal=None,
) -> dict:
    """Certify the last feasible point on a dev-fitted path by fold-cluster CRC.

    Query FNR uses all its positives as the denominator, including permanent
    misses (ineligible positives or rank-cap exclusions). CRC uses equal weights
    for eligible clusters (or eligible queries when labels are omitted). Finite-sample
    marginal CRC holds when the most permissive operating point ``(-inf, -inf)``
    satisfies ``L(-inf, -inf) <= alpha`` almost surely. The certificate covers 3D
    admission prior to any downstream ``--max-out`` output truncation, and callers
    should translate a returned ``lambda2 == -inf`` into omitting ``--gate-enable``.
    An uncertified result reports the loss and bound at ``(-inf, -inf)``.
    """
    thresholds = np.asarray(path, dtype=float)
    if (thresholds.ndim != 2 or thresholds.shape[1] != 2 or not len(thresholds)
            or np.isnan(thresholds).any() or np.any(thresholds[1:] < thresholds[:-1])):
        raise ValueError("path must be a non-empty, componentwise nondecreasing sequence of pairs")
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must lie in [0, 1]")
    s1, s2, elig3d, ranks, use, counts, groups = _joint_inputs(
        s1_cal, s2_stat_cal, elig3d_cal, pos_indices_cal, cluster_ids_cal,
        min_k1, max_k1, ranks_cal,
    )
    p1, p2, _, avail = _joint_positive_scores(
        s1, s2, elig3d, ranks, use, counts, pos_indices_cal, min_k1, max_k1,
    )
    # A positive is lost at the first index where either threshold exceeds
    # its score. Bin those indices to compute all per-query losses together.
    n_steps = len(thresholds)
    lost_at = np.minimum(np.searchsorted(thresholds[:, 0], p1, side="right"),
                         np.searchsorted(thresholds[:, 1], p2, side="right"))
    lost_at[~avail] = 0
    rows = np.repeat(np.arange(len(use)), counts)
    loss_events = np.bincount(rows * (n_steps + 1) + lost_at,
                              minlength=len(use) * (n_steps + 1)).reshape(len(use), -1)
    q_losses = loss_events[:, :-1].cumsum(axis=1) / counts[:, None]
    assert np.all(q_losses[:, 1:] >= q_losses[:, :-1])
    unit_losses = np.stack([q_losses[group].mean(axis=0) for group in groups])
    n_units = len(groups)
    permanent = np.bincount(rows[~avail], minlength=len(use)) / counts
    unit_permanent = np.array([permanent[group].mean() for group in groups])
    base_fnr = float(unit_permanent.mean())
    upper = (1.0 + unit_losses.sum(axis=0)) / (n_units + 1.0)
    feasible = np.flatnonzero(upper <= alpha)
    certified = bool(len(feasible))
    if certified:
        j = int(feasible[-1])
        lam1, lam2 = thresholds[j]
        fnr, bound = unit_losses[:, j].mean(), upper[j]
    else:
        j, lam1, lam2 = -1, -math.inf, -math.inf
        fnr, bound = base_fnr, (1.0 + unit_permanent.sum()) / (n_units + 1.0)
    return dict(alpha=float(alpha), lambda1=float(lam1), lambda2=float(lam2), path_index=j,
                n_units=n_units, n_eligible_queries=len(use), calibration_fnr=float(fnr),
                base_calibration_fnr=base_fnr, has_permanent_misses=bool(base_fnr > 0.0),
                crc_upper=float(bound), certified=certified, full_set_fallback=not certified,
                min_k1=min_k1, max_k1=max_k1)


def evaluate_joint_cascade_losses(
    s1_eval, s2_stat_eval, elig3d_eval, pos_indices_eval, lam1, lam2, *,
    cluster_ids_eval=None, min_k1=0, max_k1=0, ranks_eval=None,
) -> dict:
    """Return cluster-mean FNRs and query-mean work on queries with positives.

    L_1 counts Stage-1 misses and L_add counts additional late misses.
    Work fractions use gallery width as denominator for both stages.
    """
    s1, s2, elig3d, ranks, use, counts, groups = _joint_inputs(
        s1_eval, s2_stat_eval, elig3d_eval, pos_indices_eval, cluster_ids_eval,
        min_k1, max_k1, ranks_eval,
    )
    lam1, lam2 = np.array([lam1], dtype=float), np.array([lam2], dtype=float)
    p1, p2, avail1, avail2 = _joint_positive_scores(
        s1, s2, elig3d, ranks, use, counts, pos_indices_eval, min_k1, max_k1,
    )
    kept1 = avail1 & (p1 >= lam1)
    kept_total = avail2 & (p1 >= lam1) & (p2 >= lam2)
    starts = np.r_[0, counts.cumsum()[:-1]]
    q_losses = np.stack([np.add.reduceat(~kept1, starts),
                        np.add.reduceat(~kept_total, starts)], axis=1) / counts[:, None]
    l1, total = np.stack([q_losses[group].mean(axis=0) for group in groups]).mean(axis=0)
    n1 = n3d = 0
    for start in range(0, len(use), 64):
        rows = use[start:start + 64]
        a, b = s1[rows], s2[rows]
        rk = None if ranks is None else ranks[rows]
        avail, floor = _joint_rank_masks(a, rk, min_k1, max_k1)
        admit1 = avail & (floor | (a >= lam1))
        n1 += np.count_nonzero(admit1)
        n3d += np.count_nonzero(admit1 & (elig3d[rows] != 0) & np.isfinite(b) & (b >= lam2))
    denom = len(use) * s1.shape[1]
    return dict(L_total=float(total), L_1=float(l1), L_add=float(total - l1),
                stage1_work_fraction=n1 / denom, stage3d_work_fraction=n3d / denom,
                mean_cands_stage1=n1 / len(use), mean_3d_pass=n3d / len(use),
                n_units=len(groups), n_eligible_queries=len(use))


# ---------------------------------------------------------------------------
# Conformal calibration of the optional 1D -> 3D gate
# ---------------------------------------------------------------------------
def _gate_stat(score: float, lq: int, lt: int, mode: str) -> float:
    """Compute the gate statistic using the C++ kernel's float32 formula (double intermediate cast once to float32 for ``ka_log``)."""
    s = np.float32(score)
    if mode == "raw":
        return float(s)
    if mode == "sqrt_lq":
        return float(np.float32(s / np.sqrt(np.float32(lq))))
    if mode == "sqrt_minl":
        return float(np.float32(s / np.sqrt(np.float32(min(lq, lt)))))
    if mode == "ka_log":
        return float(np.float32(float(s) - 3.0296597 * math.log(float(lq) * float(lt))))
    raise ValueError(f"unknown gate mode {mode!r}")


def calibrate_1d_gate(pre3d_tsv, positives_by_query, cluster_by_query=None, *,
                      alpha_add: float = 0.05, mode: str = "sqrt_minl",
                      eligible_queries=None):
    """Exact fold/cluster conformal risk control for the additive 1D-gate FNR.

    ``pre3d_tsv`` is a seven- or eight-column ``--dump-pre3d`` file. The optional
    trailing Stage-1 score is ignored. Only rows with ``elig3d == 1`` form the
    explicit eligible set ``A``. By default, only queries present in ``pre3d_tsv`` with
    at least one positive target are treated as searched eligible units (or pass
    ``eligible_queries`` explicitly if searched queries with zero rows should be kept).
    When ``cluster_by_query`` is given, every eligible query must have a cluster label.
    The largest float32 breakpoint ``lambda_`` satisfying
    ``(1 + sum_g Lbar_g)/(G + 1) <= alpha_add`` is returned. When no finite
    breakpoint is feasible, falls back to disabling the gate (``lambda_=-math.inf``,
    ``full_set_fallback=True``), which callers should pass as an omitted gate rather
    than ``--gate-thresh=-inf`` and which certifies ``L_add = 0`` whenever
    ``1 / (G + 1) <= alpha_add``.
    """
    if mode not in ("raw", "sqrt_lq", "sqrt_minl", "ka_log"):
        raise ValueError(f"unknown gate mode {mode!r}")
    pos = {str(q): set(map(str, v)) for q, v in positives_by_query.items()}
    vals: dict[str, list[float]] = {q: [] for q in pos}
    seen_queries: set[str] = set()
    with open(pre3d_tsv, newline="") as f:
        for row in csv.reader(f, delimiter="\t"):
            if len(row) < 7:
                continue
            q, t, lq, lt, _, score, elig = row[:7]
            try:
                elig = int(elig)
            except ValueError:
                continue
            seen_queries.add(q)
            if elig != 1 or q not in pos or t not in pos[q]:
                continue
            vals[q].append(_gate_stat(float(score), int(lq), int(lt), mode))

    if eligible_queries is not None:
        eq = {str(q) for q in eligible_queries}
        queries = [q for q in pos if len(pos[q]) > 0 and q in eq]
    else:
        queries = [q for q in pos if len(pos[q]) > 0 and q in seen_queries]

    clusters = ({str(k): v for k, v in cluster_by_query.items()}
                if cluster_by_query is not None else None)
    if clusters is not None:
        missing = [q for q in queries if q not in clusters]
        if missing:
            raise KeyError(f"calibrate_1d_gate: missing cluster label for {len(missing)} queries (e.g. {missing[0]!r})")

    if not queries:
        return dict(mode=mode, alpha_add=float(alpha_add), lambda_=-math.inf,
                    n_units=0, unit_type="cluster" if clusters is not None else "query",
                    n_eligible_queries=0, calibration_l_add=1.0, crc_upper=1.0,
                    certified=False, full_set_fallback=True)

    groups = {}
    for q in queries:
        groups.setdefault(q if clusters is None else clusters[q], []).append(q)
    n_units = len(groups)
    order = [q for group in groups.values() for q in group]
    weights = [np.longdouble(1) / (len(group) * len(pos[q]))
               for group in groups.values() for q in group]
    scores = np.concatenate([np.asarray(vals[q], dtype=float) for q in order])
    weights = np.repeat(weights, [len(vals[q]) for q in order])
    finite = np.isfinite(scores)
    perm = np.argsort(scores[finite], kind="stable")
    grid, starts = np.unique(scores[finite][perm], return_index=True)
    # Strict inequality counts only the losses before each tied breakpoint.
    lost = np.r_[np.longdouble(0), weights[finite][perm].cumsum()][starts]
    lost += weights[np.isneginf(scores)].sum()
    upper = np.asarray((1 + lost) / (n_units + 1), dtype=float)
    feasible = np.flatnonzero(upper <= alpha_add)
    if len(feasible) > 0:
        j = int(feasible[-1])
        lam = float(grid[j])
        crc_upper = float(upper[j])
        calibration_l_add = float(lost[j] / n_units)
        cert = True
        full_set_fallback = False
    else:
        lam = -math.inf
        crc_upper = float(1.0 / (n_units + 1))
        calibration_l_add = 0.0
        cert = bool(crc_upper <= alpha_add)
        full_set_fallback = True
    return dict(mode=mode, alpha_add=float(alpha_add), lambda_=float(lam),
                n_units=int(n_units),
                unit_type="cluster" if cluster_by_query is not None else "query",
                n_eligible_queries=len(queries),
                calibration_l_add=calibration_l_add,
                crc_upper=crc_upper, certified=cert, full_set_fallback=full_set_fallback)


# ---------------------------------------------------------------------------
# Learn-then-Test FDR
# ---------------------------------------------------------------------------
def _clt_p_value(r_hat, std_hat, n, alpha):
    return 0.5 * (1.0 + math.erf(((r_hat - alpha) / (std_hat / math.sqrt(n))) / math.sqrt(2.0)))


def ltt_select_mask(scores, lhat: float):
    """Selection mask matching :func:`ltt_fdr_threshold`: finite scores >= ``lhat``."""
    s = np.asarray(scores, dtype=np.float64)
    return np.isfinite(s) & (s >= float(lhat))


def ltt_fdr_threshold(sims_cal, labels_cal, alpha: float, delta: float = 0.5, N: int = 100):
    """Smallest lambda such that every lambda' >= lambda has CLT p-value <= delta for FDR <= alpha.

    Non-finite entries are excluded from both calibration and selection; apply the returned
    ``lhat`` with :func:`ltt_select_mask` (``np.isfinite(scores) & (scores >= lhat)``).
    """
    if N < 1:
        raise ValueError(f"N must be >= 1, got {N}")
    sims = np.asarray(sims_cal, dtype=np.float64)
    labels = np.asarray(labels_cal, dtype=bool)
    if sims.ndim != 2 or labels.shape != sims.shape:
        raise ValueError(f"sims_cal and labels_cal must be matching 2-D arrays, got {sims.shape} and {labels.shape}")
    fin = np.isfinite(sims)
    n = len(labels)
    if n == 0 or not fin.any():
        return dict(lhat=float("inf"), cal_risk=0.0, n=int(n), certified=False)
    lambdas = np.linspace(float(sims[fin].min()), float(sims[fin].max()), N)
    risks, stds = np.empty(N), np.empty(N)
    for j, lam in enumerate(lambdas):
        sel = fin & (sims >= lam)
        per_q = (~labels & sel).sum(1) / np.maximum(sel.sum(1), 1)
        risks[j] = per_q.mean()
        stds[j] = max(per_q.std(), 1e-6)
    pv = np.array([_clt_p_value(r, s, n, alpha) for r, s in zip(risks, stds)])
    below = pv <= delta
    ok = np.array([np.all(below[j:]) for j in range(N)])
    if not ok.any():
        return dict(lhat=float("inf"), cal_risk=0.0, n=int(n), certified=False)
    j = int(np.argmax(ok))
    return dict(lhat=float(lambdas[j]), cal_risk=float(risks[j]), n=int(n), certified=True)


# ---------------------------------------------------------------------------
# Venn-Abers
# ---------------------------------------------------------------------------
def _pav_blocks(sum_y, w):
    """Pool-adjacent-violators reduction for non-decreasing isotonic regression."""
    m = len(sum_y)
    bs, bw = np.empty(m), np.empty(m)
    bc = np.empty(m, dtype=np.int64)
    top = 0
    for i in range(m):
        s_cur, w_cur, c_cur = float(sum_y[i]), float(w[i]), 1
        while top > 0 and bs[top - 1] * w_cur >= s_cur * bw[top - 1]:
            top -= 1
            s_cur += bs[top]
            w_cur += bw[top]
            c_cur += int(bc[top])
        bs[top], bw[top], bc[top] = s_cur, w_cur, c_cur
        top += 1
    return bs[:top], bw[:top], bc[:top]


def venn_abers_point(x_cal, y_cal, x0: float):
    """Exact simplified Venn-Abers (p0, p1) = (low, high) for a single test score x0."""
    out = []
    for y0 in (0.0, 1.0):
        xa = np.append(np.asarray(x_cal, np.float64), x0)
        ya = np.append(np.asarray(y_cal, np.float64), y0)
        order = np.argsort(xa, kind="mergesort")
        xs, ys = xa[order], ya[order]
        ux, idx = np.unique(xs, return_index=True)
        sy = np.add.reduceat(ys, idx)
        cnt = np.diff(np.append(idx, len(xs))).astype(np.float64)
        bs, bw, bc = _pav_blocks(sy, cnt)
        vals = np.repeat(bs / bw, bc)
        out.append(float(vals[int(np.searchsorted(ux, x0))]))
    return out[0], out[1]


def venn_abers(x_cal, y_cal, x_test, n_grid: int = 384):
    """Vectorised simplified Venn-Abers: exact at ``n_grid`` calibration quantiles, linear in between.

    Returns (p_low, p_high, p) arrays for ``x_test``, with p = p_high / (1 - p_low + p_high).
    """
    x_cal = np.asarray(x_cal, np.float64)
    y_cal = np.asarray(y_cal, np.float64)
    x_test = np.asarray(x_test, np.float64)
    grid = np.unique(np.concatenate([np.quantile(x_cal, np.linspace(0.0, 1.0, n_grid)),
                                     [x_test.min(), x_test.max()]]))
    order = np.argsort(x_cal, kind="mergesort")
    xs, ys = x_cal[order], y_cal[order]
    ux, idx = np.unique(xs, return_index=True)
    sy_base = np.add.reduceat(ys, idx)
    cnt_base = np.diff(np.append(idx, len(xs))).astype(np.float64)

    # PAV is associative, so calibration blocks strictly between two grid nodes can be pre-reduced.
    g_l = np.searchsorted(ux, grid, side="left")
    g_r = np.searchsorted(ux, grid, side="right")
    c_sy, c_w, slot = [], [], {}
    cur = 0
    for j in range(len(grid)):
        lo, hi = int(g_l[j]), int(g_r[j])
        if cur < lo:
            bs, bw, _ = _pav_blocks(sy_base[cur:lo], cnt_base[cur:lo])
            c_sy += list(bs)
            c_w += list(bw)
        slot[j] = len(c_sy)
        if lo < hi:
            c_sy.append(float(sy_base[lo:hi].sum()))
            c_w.append(float(cnt_base[lo:hi].sum()))
            cur = hi
        else:
            c_sy.append(0.0)
            c_w.append(0.0)
            cur = lo
    if cur < len(ux):
        bs, bw, _ = _pav_blocks(sy_base[cur:], cnt_base[cur:])
        c_sy += list(bs)
        c_w += list(bw)
    c_sy, c_w = np.array(c_sy), np.array(c_w)

    p_hi, p_lo = np.empty(len(grid)), np.empty(len(grid))
    for j in range(len(grid)):
        sl = slot[j]
        for y0, arr in ((1.0, p_hi), (0.0, p_lo)):
            sy, w = c_sy.copy(), c_w.copy()
            sy[sl] += y0
            w[sl] += 1.0
            keep = w > 0
            pos = int(np.sum(keep[:sl]))
            bs, bw, bc = _pav_blocks(sy[keep], w[keep])
            b = int(np.searchsorted(np.cumsum(bc), pos, side="right"))
            arr[j] = bs[b] / bw[b]
    lo_t = np.interp(x_test, grid, p_lo)
    hi_t = np.interp(x_test, grid, p_hi)
    denom = 1.0 - lo_t + hi_t
    return lo_t, hi_t, np.where(denom > 0, hi_t / denom, 0.5)


def ece(probs, y, n_bins: int = 15) -> float:
    probs, y = np.asarray(probs), np.asarray(y, np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    e = 0.0
    for b in range(n_bins):
        hi = probs <= bins[b + 1] if b == n_bins - 1 else probs < bins[b + 1]
        m = (probs >= bins[b]) & hi
        if m.any():
            e += m.mean() * abs(float(probs[m].mean()) - float(y[m].mean()))
    return float(e)


# ---------------------------------------------------------------------------
# Precomputed lookup tables
# ---------------------------------------------------------------------------
#: Default tables: pure-MIT ``--rescore3d`` score ``sw * sqrt(TM_ms * lrLDDT)`` (span-normalised
#: clean-room TM, ``cpp/zerop_tm_ms.h``); refit code in benchmarks/sva_refit/.
#: ``*_legacy`` tables: paper-v1 ``--rescore3d-legacy`` score ``sw * sqrt(TM * LDDT)``
#: (Foldseek 2-pass TM-align, all-pair LDDT). Both sets use ca_reflect descriptors,
#: ``55*cos - 20`` and the same SCOPe40 q1000 / CATH S40 calibration pairs.
SVA_TABLES = {
    "scope_aa14": "sva_lookup_scope_q1000_ca_reflect_mit3d_tmms_aa14_20261211_97f7ee5f.csv",
    "scope_aa00": "sva_lookup_scope_q1000_ca_reflect_mit3d_tmms_aa00_20261211_97f7ee5f.csv",
    "cath_aa14": "sva_lookup_cath_ca_reflect_mit3d_tmms_aa14_20261211_97f7ee5f.csv",
    "cath_aa00": "sva_lookup_cath_ca_reflect_mit3d_tmms_aa00_20261211_97f7ee5f.csv",
    "scope_aa14_legacy": "sva_lookup_scope_q1000_0p_polymer_null_swrev3d_aa14.csv",
    "scope_aa00_legacy": "sva_lookup_scope_q1000_0p_polymer_null_swrev3d_aa00.csv",
    "cath_aa14_legacy": "sva_lookup_cath_0p_polymer_null_swrev3d_aa14.csv",
    "cath_aa00_legacy": "sva_lookup_cath_0p_polymer_null_swrev3d_aa00.csv",
}
SVA_MODES = ("mit", "legacy")
CRC_TABLES = ("scope_aa14_legacy", "scope_aa00_legacy", "cath_aa14_legacy", "cath_aa00_legacy")
CRC_LEVELS = ("sfam_excl", "fold_excl", "superfamily", "fold")
_CRC_LEVEL_ALIASES = {
    "sfam": "superfamily", "hom": "superfamily", "homology": "superfamily",
    "top": "fold", "topology": "fold", "hom_excl": "sfam_excl", "top_excl": "fold_excl",
}
_SVA_COLS = ("fam_p_low", "fam_p_high", "fam_p", "sfam_p_low", "sfam_p_high", "sfam_p",
             "fold_p_low", "fold_p_high", "fold_p")
_CATH_TO_CANON = {
    "fam_p_low": "s35_p_low", "fam_p_high": "s35_p_high", "fam_p": "s35_p",
    "sfam_p_low": "hom_p_low", "sfam_p_high": "hom_p_high", "sfam_p": "hom_p",
    "fold_p_low": "top_p_low", "fold_p_high": "top_p_high", "fold_p": "top_p",
}


def normalize_crc_level(level: str) -> str:
    """Return the canonical SCOPe hierarchy level for a CRC lookup."""
    level = level.strip().lower()
    canonical = _CRC_LEVEL_ALIASES.get(level, level)
    if canonical not in CRC_LEVELS:
        raise ValueError(f"Unknown CRC level {level!r}. Choose from {', '.join(CRC_LEVELS)}.")
    return canonical


def default_cal_table(aa_weight: float | None, panel: str = "scope", *, mode: str = "mit") -> str:
    """Choose the calibration table for the panel, amino-acid weight and 3D score."""
    if panel not in ("scope", "cath"):
        raise ValueError(f"Unknown calibration panel {panel!r}. Choose scope or cath.")
    table = sva_table_name(f"{panel}_aa00" if aa_weight == 0.0 else f"{panel}_aa14", mode)
    if aa_weight is not None and aa_weight != 0.0 and not abs(aa_weight - K.AA_WEIGHT) < 1e-6:
        print(f"Warning: no calibration table for aa_weight={aa_weight:g}. Using {table}, "
              f"which was calibrated at aa_weight={K.AA_WEIGHT:g}.", file=sys.stderr)
    return table


class Stage2CRCLookup:
    """Certified Stage-2 cutoffs from 999 SCOPe40 and 1,000 CATH S40 calibration queries.

    The tables use ``ca_reflect`` descriptors, a ``55*cos - 20`` base
    substitution score, int8 ``swrev3d`` rescoring, and Stage-1 top4096. Callers must identify their score as legacy.
    """

    def __init__(self, table: str = "scope_aa14_legacy", *, mode: str = "mit"):
        if mode != "legacy":
            raise ValueError("Stage-2 CRC requires legacy 2-pass TM-align scores. MIT scores need a CRC refit.")
        if table not in CRC_TABLES:
            raise ValueError(f"Unknown calibration table {table!r}. Choose from {', '.join(CRC_TABLES)}.")
        self.table = table
        data = resources.files("zerop.data").joinpath("crc", "stage2_crc_thresholds.json")
        with data.open(encoding="utf-8") as stream:
            self._levels = json.load(stream)[table]

    def threshold(self, alpha: float, level: str = "sfam_excl") -> dict:
        """Use the largest certified grid point at or below the requested FNR."""
        if not math.isfinite(alpha) or not 0.0 < alpha < 1.0:
            raise ValueError(f"FNR alpha must be finite and in (0, 1), got {alpha}.")
        level = normalize_crc_level(level)
        data = self._levels[level]
        certified = {float(a): entry for a, entry in data["alphas"].items() if entry["certified"]}
        grid_alpha = max((a for a in certified if a <= alpha + 1e-12), default=None)
        if grid_alpha is None:
            hint = (f"Use alpha >= {min(certified):g} for this table and level."
                    if certified else "Try level sfam_excl.")
            raise ValueError(f"FNR alpha {alpha:g} is uncertifiable for {self.table}/{level} "
                             f"(min_achievable_crc_bound={data['min_achievable_crc_bound']:g}). {hint}")
        entry = certified[grid_alpha]
        return dict(threshold=float(entry["threshold"]), alpha_requested=float(alpha),
                    alpha_certified=grid_alpha, level=level, table=self.table,
                    cal_cfnr=float(entry["cal_cfnr"]), crc_upper=float(entry["crc_upper"]),
                    mean_k_cal=float(entry["mean_k_cal"]), median_k_cal=float(entry["median_k_cal"]),
                    n_clusters=int(data["n_clusters"]), n_eligible_queries=int(data["n_eligible_queries"]))


def sva_table_name(table: str = "scope_aa14", mode: str = "mit") -> str:
    """Return the ``SVA_TABLES`` key for a panel/weight name and a 3D score mode.

    ``mode="mit"`` (default ``--rescore3d``) or ``mode="legacy"`` (``--rescore3d-legacy``).
    ``table`` may already carry the ``_legacy`` suffix; it must then agree with ``mode``.
    """
    if mode not in SVA_MODES:
        raise ValueError(f"mode must be one of {SVA_MODES} (got {mode!r})")
    base = table[:-len("_legacy")] if table.endswith("_legacy") else table
    if table != base and mode != "legacy":
        raise ValueError(f"table {table!r} is a legacy table but mode={mode!r}")
    key = base + "_legacy" if mode == "legacy" else base
    if key not in SVA_TABLES:
        raise KeyError(f"unknown SVA table {table!r}; choose from {sorted(SVA_TABLES)}")
    return key


class SVALookup:
    """Map 3D-rescored 0p scores to calibrated hierarchy probabilities using a shipped
    Simplified Venn-Abers lookup table.

    Default tables (``scope_aa14``, ``scope_aa00``, ``cath_aa14``, ``cath_aa00``) are fit on the
    pure-MIT ``--rescore3d`` score ``sw * sqrt(TM_ms * lrLDDT)``. The ``*_legacy`` tables
    (or ``mode="legacy"``) are fit on the paper-v1 ``--rescore3d-legacy`` score (Foldseek
    2-pass TM-align x all-pair LDDT). All tables use ``ca_reflect`` descriptors and a
    ``55*cos - 20`` base substitution score. Select the development panel (SCOPe40 q1000 or
    CATH S40), amino-acid weight (1.4 or 0.0) and 3D mode matching the search.
    """

    def __init__(self, table: str = "scope_aa14", csv_path=None, mode: str | None = None):
        if csv_path is None:
            key = sva_table_name(table, mode or ("legacy" if table.endswith("_legacy") else "mit"))
            self.table = key
            fh = resources.files("zerop.data").joinpath("sva", SVA_TABLES[key]).open("r")
        else:
            self.table = None
            fh = open(csv_path)
        with fh:
            reader = csv.DictReader(fh)
            fields = set(reader.fieldnames or ())
            col_map = {c: (c if c in fields else _CATH_TO_CANON[c]) for c in _SVA_COLS}
            rows = [[float(r["score"])] + [float(r[col_map[c]]) for c in _SVA_COLS] for r in reader]
        arr = np.asarray(rows, dtype=np.float64)
        self.grid = arr[:, 0]
        self.cols = {c: arr[:, i + 1] for i, c in enumerate(_SVA_COLS)}

    def predict(self, scores):
        s = np.asarray(scores, dtype=np.float64)
        out = {k: np.interp(s, self.grid, v) for k, v in self.cols.items()}
        for suf in ("_p_low", "_p_high", "_p"):   # keep fam <= sfam <= fold
            out["sfam" + suf] = np.maximum(out["sfam" + suf], out["fam" + suf])
            out["fold" + suf] = np.maximum(out["fold" + suf], out["sfam" + suf])
        return out
