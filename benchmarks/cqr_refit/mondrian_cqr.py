#!/usr/bin/env python3
"""Evaluate score pruning on ca_reflect probe dumps and export quadratic CQR models.

Copy of the paper m-CQR script with paths taken from the environment. The fit, splits, seeds and metrics are unchanged.

Env: ZEROP_CQR_DIR (data/{scope,cath}_probe1000_{pre3d,3d}.tsv and data/scope_probe1000.qlist from
run_cqr.py dump; models/ and the receipt are written here), ZEROP_CQR_EVALSET_DIR
(evalset_scope_all.json, evalset_cath.json), ZEROP_CQR_SVA_MODE (mit | legacy: the shipped aa14
SVA table whose p = 0.5 crossings set the fixed-cutoff taus; default mit).
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import hashlib
import heapq
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

# Fit independent splits in separate processes and keep each fit single-threaded.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numba
import numpy as np
import pandas as pd
import scipy
from scipy.optimize import minimize
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(os.environ["ZEROP_CQR_DIR"])
EVAL_ROOT = Path(os.environ["ZEROP_CQR_EVALSET_DIR"])
REPO = Path(__file__).resolve().parents[2]
SVA_ROOT = REPO / "src" / "zerop" / "data" / "sva"
SVA_MODE = os.environ.get("ZEROP_CQR_SVA_MODE", "mit")
sys.path.insert(0, str(REPO / "src"))
from zerop.calibrate import SVA_TABLES  # noqa: E402
SEED = 77
N_SPLITS = 10
WIDTH = 1000
CSLS = 0.0
ALPHAS = (0.01, 0.05, 0.10)
KS = (10, 50, 100)
EDGES = (70.0, 110.0, 170.0, 260.0)
BINS = ("(0,70]", "(70,110]", "(110,170]", "(170,260]", "(260,inf)")
RATIOS = ("<=0.6", ">0.6")
FEATURES = (
    "score_1d", "score_1d/sqrt(min_len)", "score_1d/min_len", "min_len/max_len",
    "log(min_len)", "log(max_len)", "s1", "log1p(s1_rank)",
)
CONFIGS = {
    "scope": ("evalset_scope_all.json", ("SFam", "Fold"), "scope40", "scope_q1000"),
    "cath": ("evalset_cath.json", ("Hom", "Top"), "cath_s40", "cath"),
}
HGB = dict(loss="quantile", max_iter=80, max_leaf_nodes=31, min_samples_leaf=30,
           learning_rate=0.1, early_stopping=False, random_state=SEED)
QUAD_SMOOTHING = 0.002
QUAD_RIDGE = 1e-5
SCHEMA = "zerop_cqr_quad_mondrian_v1"
DATA = {}


def file_info(path):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"path": str(path), "sha256": digest}


def load_cutoffs(levels, requested_db, shipped_db):
    key = ("scope" if shipped_db.startswith("scope") else "cath") + "_aa14"
    requested = path = SVA_ROOT / SVA_TABLES[key + ("_legacy" if SVA_MODE == "legacy" else "")]
    table = pd.read_csv(path, float_precision="round_trip")
    scores = table["score"].to_numpy()
    columns = ["fam_p", "sfam_p", "fold_p"]
    probabilities = table[columns].to_numpy()
    # Check nesting so inverting the knots matches the lookup's interpolated hierarchy.
    if not (np.isfinite(scores).all() and np.all(np.diff(scores) > 0)
            and np.isfinite(probabilities).all() and np.all(np.diff(probabilities, axis=1) >= 0)):
        raise ValueError(f"Invalid or non-nested SVA table: {path}")
    knots = {}
    provenance = file_info(path)
    for index, level in enumerate(levels, 1):
        p = probabilities[:, index]
        if not (np.all(np.diff(p) >= -1e-12) and p[0] < 0.5 <= p[-1]):
            raise ValueError(f"No invertible crossing for {level}: {path}")
        hi = int(np.flatnonzero(p >= 0.5)[0])
        lo = hi - 1
        tau = scores[lo] + (0.5 - p[lo]) * (scores[hi] - scores[lo]) / (p[hi] - p[lo])
        knots[level] = {"tau": float(tau), **provenance, "requested_path": str(requested),
                        "probability_column": columns[index],
                        "bracket": [[float(scores[i]), float(p[i])] for i in (lo, hi)]}
    return knots


def rounding_radius(values, digits):
    magnitude = np.abs(values)
    order = np.floor(np.log10(np.where(magnitude > 0, magnitude, 1)))
    return np.where(magnitude > 0, 0.5 * 10 ** (order - digits + 1), 0)


def score_audit(one, score, lddt, tm, eligible):
    x, y, l, t = (v[eligible] for v in (one, score, lddt, tm))
    residual = np.abs(y - x * np.sqrt(l * t))
    dx, dy, dl, dt = (rounding_radius(v, d) for v, d in zip((x, y, l, t), (9, 6, 6, 6), strict=True))
    lower = (x - dx) * np.sqrt(np.maximum(l - dl, 0) * np.maximum(t - dt, 0))
    upper = (x + dx) * np.sqrt((l + dl) * (t + dt))
    arithmetic = 4 * np.finfo(np.float32).eps * x
    excess = (lower - arithmetic > y + dy) | (y - dy > upper + arithmetic)
    return {"n_pairs": len(one), "n_eligible_pairs": int(eligible.sum()),
            "max_abs_score_3d_minus_score_1d_times_g3d": float(residual.max()),
            "n_outside_tsv_rounding_and_float32_envelope": int(excess.sum()),
            "max_score_3d_minus_score_1d_eligible": float(np.max(y - x))}


@dataclass
class Dataset:
    names: np.ndarray
    clusters: np.ndarray
    one: np.ndarray
    score: np.ndarray
    g: np.ndarray
    eligible: np.ndarray
    features: np.ndarray
    bins: np.ndarray
    target: np.ndarray
    truth_order: np.ndarray
    gallery: np.ndarray
    self_target: np.ndarray
    levels: tuple
    cutoffs: dict
    audit: dict
    inputs: dict


def load_data(db):
    eval_name, levels, requested_sva, shipped_sva = CONFIGS[db]
    paths = {"pre3d": ROOT / "data" / f"{db}_probe1000_pre3d.tsv",
             "3d": ROOT / "data" / f"{db}_probe1000_3d.tsv", "evalset": EVAL_ROOT / eval_name}
    labels = json.loads(paths["evalset"].read_text())
    keys = ["q", "t"]
    options = dict(sep="\t", header=None, float_precision="round_trip", index_col=keys)
    pre = pd.read_csv(paths["pre3d"], names=[*keys, "lq", "lt", "fwd", "score_1d", "eligible", "s1"], **options)
    post = pd.read_csv(paths["3d"], names=[*keys, "score_3d", "lddt", "tm"], **options)
    if not pre.index.is_unique or not post.index.is_unique or len(pre) != len(post):
        raise ValueError(f"{db}: incomplete or duplicate pair join")
    indices = post.index.get_indexer(pre.index)
    if np.any(indices < 0):
        raise ValueError(f"{db}: missing pair keys in 3D dump")

    shape = (1000, WIDTH)
    query_names = pre.index.get_level_values("q").to_numpy().reshape(shape)
    names = query_names[:, 0]
    if len(np.unique(names)) != len(names) or not np.all(query_names == names[:, None]):
        raise ValueError(f"{db}: expected one contiguous block of 1000 pairs per query")
    if db == "scope":
        paths["query_list"] = ROOT / "data" / "scope_probe1000.qlist"
        expected = paths["query_list"].read_text().split()
    else:
        expected = labels["queries"]
    if set(names) != set(expected):
        raise ValueError(f"{db}: unexpected probe panel")

    label_rows = {name: i for i, name in enumerate(labels["queries"])}
    query_idx = [label_rows[name] for name in names]
    clusters = np.asarray(labels["cluster_ids"])[query_idx]
    target_map = labels["targets"]
    target = np.asarray([target_map[t] for t in pre.index.get_level_values("t")], dtype=np.int32)
    target = target.reshape(shape)
    self_target = np.asarray([target_map[q] for q in names], dtype=np.int32)
    if np.any(target == self_target[:, None]):
        raise ValueError(f"{db}: found self candidates")
    gallery = np.zeros((len(names), len(target_map)), dtype=np.uint8)
    for bit, level in enumerate(levels):
        for row, label_row in enumerate(query_idx):
            gallery[row, labels["positives"][level][label_row]] |= 1 << bit
    if np.any(gallery[np.arange(len(names)), self_target]) or np.any(gallery == 1):
        raise ValueError(f"{db}: unexpected hierarchy or self positives")

    one = pre.score_1d.to_numpy()
    flags = pre.eligible.to_numpy()
    eligible = flags == 1
    score, lddt, tm = post.to_numpy().T[:, indices]
    if (not np.isfinite(pre.to_numpy()).all() or not np.isfinite(post.to_numpy()).all()
            or not np.all(np.isin(flags, (0, 1))) or np.any(one[eligible] <= 0)
            or np.any(score[~eligible] != 0) or np.any(score < 0)
            or np.any((lddt < 0) | (tm < 0) | (lddt * tm > 1))):
        raise ValueError(f"{db}: unexpected score, geometry or eligibility convention")
    audit = score_audit(one, score, lddt, tm, eligible)
    audit.update(n_queries=len(names), n_clusters=len(np.unique(clusters)),
                 n_tm_above_one=int(np.count_nonzero(tm > 1)))
    if audit["max_score_3d_minus_score_1d_eligible"] > 0 or audit["n_outside_tsv_rounding_and_float32_envelope"]:
        raise ValueError(f"{db}: score formula audit failed: {audit}")
    s1 = pre.s1.to_numpy()
    if np.any(np.diff(s1.reshape(shape), axis=1) > 0):
        raise ValueError(f"{db}: unordered Stage-1 dump")
    lq, lt = pre["lq"].to_numpy(), pre["lt"].to_numpy()
    short, long = np.minimum(lq, lt), np.maximum(lq, lt)
    if np.any(short <= 0):
        raise ValueError(f"{db}: nonpositive lengths")
    features = np.column_stack((one, one / np.sqrt(short), one / short, short / long,
                                np.log(short), np.log(long), s1,
                                np.tile(np.log1p(np.arange(WIDTH)), len(names))))
    # lower_bound on ascending edges gives right-inclusive bins.
    bins = np.searchsorted(EDGES, short, side="left").astype(np.uint8)
    one, score, g, eligible, bins = (v.reshape(shape) for v in (one, score, np.sqrt(lddt * tm), eligible, bins))
    truth = np.lexsort((target, -score, ~eligible), axis=1).astype(np.int32)
    return Dataset(names, clusters, one, score, g, eligible, features.reshape(*shape, len(FEATURES)),
                   bins, target, truth, gallery, self_target, levels,
                   load_cutoffs(levels, requested_sva, shipped_sva), audit,
                   {key: file_info(path) for key, path in paths.items()})


def split_rows(clusters, split=None):
    units = np.unique(clusters)
    if split is None:
        rng = np.random.default_rng(SEED)
        dev_end = int(len(units) * 2 / 3 + 0.5)
        cal_end = len(units)
    else:
        rng = np.random.default_rng(np.random.SeedSequence([SEED, split]))
        dev_end = int(len(units) * 0.5 + 0.5)
        cal_end = dev_end + int(len(units) * 0.25 + 0.5)
    units = rng.permutation(units)
    return tuple(np.flatnonzero(np.isin(clusters, group)) for group in
                 (units[:dev_end], units[dev_end:cal_end], units[cal_end:]))


def conformal_quantile(residuals, alpha, fallback):
    n = len(residuals)
    # ceil((n + 1) * (1 - alpha)) at the three requested integer percentiles.
    rank = ((n + 1) * (100 - round(100 * alpha)) + 99) // 100
    eta = float(np.partition(residuals, rank - 1)[rank - 1]) if rank <= n else fallback
    return {"eta": eta, "n_cal_pairs": n, "rank": rank, "used_fallback": rank > n}


@dataclass
class Quadratic:
    center: np.ndarray
    scale: np.ndarray
    beta: np.ndarray

    def predict(self, x):
        z = (x - self.center) / self.scale
        w1, w2 = np.split(self.beta[1:], 2)
        return self.beta[0] + z @ w1 + (z * z) @ w2

    def export(self, alpha, shifts):
        w1, w2 = np.split(self.beta[1:], 2)
        return {"schema": SCHEMA, "alpha": alpha, "features": list(FEATURES),
                "center": self.center.tolist(), "scale": self.scale.tolist(),
                "bias": float(self.beta[0]), "w1": w1.tolist(), "w2": w2.tolist(),
                "min_len_bin_edges": list(EDGES), "bin_eta": [shifts[b]["eta"] for b in BINS]}


def fit_quadratic(x, g, quantile):
    """Fit the standardized additive basis using smoothed pinball loss."""
    center = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 1e-12)
    z = (x - center) / scale
    design = np.column_stack((np.ones(len(z)), z, z * z))
    penalty = np.eye(design.shape[1]) * QUAD_RIDGE
    penalty[0, 0] = 0
    # Precondition correlated score and length columns in the optimizer only.
    spectrum, vectors = np.linalg.eigh((design.T @ design) / len(z) + penalty)
    whiten = (vectors / np.sqrt(spectrum)) @ vectors.T
    whitened_design = design @ whiten
    whitened_penalty = whiten.T @ penalty @ whiten

    def loss_gradient(beta):
        residual = g - whitened_design @ beta
        distance = np.sqrt(residual * residual + QUAD_SMOOTHING**2)
        side = quantile - 0.5
        loss = np.mean(0.5 * distance + side * residual)
        gradient = whitened_design.T @ (-0.5 * residual / distance - side) / len(z)
        penalty_grad = whitened_penalty @ beta
        return loss + 0.5 * (beta @ penalty_grad), gradient + penalty_grad

    start = np.zeros(design.shape[1])
    start[0] = np.quantile(g, quantile)
    fit = minimize(loss_gradient, np.linalg.solve(whiten, start), jac=True, method="L-BFGS-B",
                   options={"maxiter": 350, "ftol": 1e-11, "gtol": 2e-7})
    if not fit.success or not np.isfinite(fit.x).all():
        raise RuntimeError(f"Quadratic fit at quantile {quantile} failed: {fit.message}")
    return Quadratic(center, scale, whiten @ fit.x), {"iterations": int(fit.nit), "status": str(fit.message)}


def fit_source(source, dev, cal):
    """Fit both regressors and both shifts per alpha, using only source rows."""
    dev_mask = source.eligible[dev]
    cal_mask = source.eligible[cal]
    x_dev, g_dev = source.features[dev][dev_mask], source.g[dev][dev_mask]
    x_cal, g_cal = source.features[cal][cal_mask], source.g[cal][cal_mask]
    cal_bins = source.bins[cal][cal_mask]
    fits = {}
    for alpha in ALPHAS:
        quad, quad_info = fit_quadratic(x_dev, g_dev, 1 - alpha)
        gbdt = HistGradientBoostingRegressor(quantile=1 - alpha, **HGB).fit(x_dev, g_dev)
        for family, model, info in (("quad", quad, quad_info), ("gbdt", gbdt, {"iterations": gbdt.n_iter_})):
            residuals = g_cal - model.predict(x_cal)
            global_shift = conformal_quantile(residuals, alpha, fallback=None)
            bin_shifts = {name: conformal_quantile(residuals[cal_bins == b], alpha, fallback=1.0)
                          for b, name in enumerate(BINS)}
            for calibration, shift in [(global_shift, residuals), *(
                    (bin_shifts[name], residuals[cal_bins == b]) for b, name in enumerate(BINS))]:
                eta = calibration["eta"]
                calibration["cal_residual_miscoverage"] = (
                    ratio(np.count_nonzero(shift > (np.inf if eta is None else eta)), len(shift)))
            fits[family, alpha] = (model, info, global_shift, bin_shifts)
    return fits


@numba.njit
def replay(order, eligible, score, upper, target, k):
    """Keep true-score top K of visited candidates, with gallery-index ties."""
    visited = np.zeros(eligible.shape, dtype=np.bool_)
    for r in range(len(order)):
        heap = [(0.0, np.int64(0))]
        heap.pop()
        for i in order[r]:
            if not eligible[r, i]:
                continue
            if len(heap) == k and upper[r, i] < heap[0][0]:
                break
            visited[r, i] = True
            item = (score[r, i], -np.int64(target[r, i]))
            if len(heap) < k:
                heapq.heappush(heap, item)
            elif item > heap[0]:
                heapq.heapreplace(heap, item)
    return visited


@numba.njit
def roc5(order, visited, target, gallery, self_target, totals):
    """Normalized average TP count at the first five level-specific FPs."""
    out = np.empty((len(order), 2))
    for r in range(len(order)):
        fp = np.zeros(2, dtype=np.int32)
        reached = np.zeros(2, dtype=np.int32)
        area = np.zeros(2, dtype=np.int32)
        seen = np.zeros(gallery.shape[1], dtype=np.bool_)
        seen[self_target[r]] = True
        for c in range(order.shape[1] + gallery.shape[1]):
            if c < order.shape[1]:
                i = order[r, c]
                if not visited[r, i]:
                    continue
                t = target[r, i]
                seen[t] = True
            else:
                t = c - order.shape[1]
                if seen[t]:
                    continue
            bits = gallery[r, t]
            for level in range(2):
                if fp[level] == 5:
                    continue
                if bits & (1 << level):
                    reached[level] += 1
                else:
                    fp[level] += 1
                    area[level] += reached[level]
            if fp[0] == 5 and fp[1] == 5:
                break
        for level in range(2):
            total = totals[r, level]
            out[r, level] = ((area[level] + (5 - fp[level]) * reached[level]) / (5 * total)
                             if total else np.nan)
    return out


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def average(values):
    valid = [v for v in values if v is not None]
    return float(np.mean(valid)) if valid else None


def counts_metric(denominator_mask, numerator_mask, denominator_key, numerator_key, rate_key):
    n = int(denominator_mask.sum())
    misses = int(np.count_nonzero(denominator_mask & numerator_mask))
    return {denominator_key: n, numerator_key: misses, rate_key: ratio(misses, n)}


class Panel:
    def __init__(self, data, rows):
        self.one = data.one[rows]
        self.score = data.score[rows]
        self.eligible = data.eligible[rows]
        self.bins = data.bins[rows]
        self.target = data.target[rows]
        self.truth = data.truth_order[rows]
        self.gallery = data.gallery[rows]
        self.self_target = data.self_target[rows]
        self.totals = np.column_stack(((self.gallery & 1 != 0).sum(1), (self.gallery & 2 != 0).sum(1)))
        self.cluster = np.unique(data.clusters[rows], return_inverse=True)[1]
        self.levels = data.levels
        self.cutoffs = data.cutoffs
        self.n_eligible = int(self.eligible.sum())
        self.bin_masks = {name: self.bins == b for b, name in enumerate(BINS)}
        short_ratio = data.features[rows, :, 3] <= 0.6
        self.ratio_masks = {RATIOS[0]: short_ratio, RATIOS[1]: ~short_ratio}
        self.top_truth = {}
        for k in KS:
            order = self.truth[:, :k]
            self.top_truth[k] = order, np.take_along_axis(self.eligible, order, axis=1)
        top50_order, top50_eligible = self.top_truth[50]
        top50_bins = np.take_along_axis(self.bins, top50_order, axis=1)
        self.top50_masks = {name: (top50_bins == b) & top50_eligible for b, name in enumerate(BINS)}

    def calls(self, visited):
        n = int(visited.sum())
        return {"n_3d_calls": n, "mean_3d_calls": n / len(self.one),
                "speedup_3d_calls": ratio(self.n_eligible, n)}

    def retrieval(self, visited):
        metrics = roc5(self.truth, visited, self.target, self.gallery, self.self_target, self.totals)
        return {level: average(values[np.isfinite(values)]) for level, values in zip(self.levels, metrics.T)}

    def miscoverage(self, upper):
        miss = self.score > upper
        result = {}
        for name, mask in {"overall": np.ones_like(self.eligible), **self.bin_masks, **self.ratio_masks}.items():
            def compute(selected):
                return counts_metric(selected, miss, "n_pairs", "n_miscovered", "miscoverage_rate")
            result[name] = {**compute(mask), "eligible_only": compute(mask & self.eligible)}
        return result

    def branch_and_bound(self, upper):
        order = np.argsort(-upper, axis=1, kind="stable")
        result = {}
        for k, (truth, eligible) in self.top_truth.items():
            visited = replay(order, self.eligible, self.score, upper, self.target, k)
            missed = eligible & ~np.take_along_axis(visited, truth, axis=1)
            per_query = np.divide(missed.sum(1), eligible.sum(1),
                                  where=eligible.any(1), out=np.zeros(len(truth)))
            entry = {**self.calls(visited), "topk_miss_rate": float(per_query.mean()),
                     "n_true_topk_items": int(eligible.sum()), "n_missed_topk_items": int(missed.sum()),
                     "roc5": self.retrieval(visited)}
            if k == 50:
                entry["by_min_len_bin"] = {
                    name: counts_metric(mask, missed, "n_true_topk_items", "n_missed_topk_items", "topk_miss_rate")
                    for name, mask in self.top50_masks.items()}
            result[str(k)] = entry
        return result

    def fixed_cutoffs(self, upper):
        result = {}
        for level, cutoff in self.cutoffs.items():
            tau = cutoff["tau"]
            visited = self.eligible & (upper >= tau)
            positive = self.score >= tau
            missed = positive & ~visited
            totals = np.bincount(self.cluster, weights=positive.sum(1))
            losses = np.bincount(self.cluster, weights=missed.sum(1))
            active = totals > 0
            result[level] = {"tau": tau, **self.calls(visited),
                             **counts_metric(positive, missed, "n_pairs_ge_tau", "n_missed_ge_tau", "fnr_pairs_ge_tau"),
                             "n_clusters_ge_tau": int(active.sum()),
                             "fnr_cluster_ge_tau": average(losses[active] / totals[active])}
        return result

    def measure(self, method, alpha, upper, fit=None, calibration=None):
        return {"method": method, "alpha": alpha, "fit": fit, "calibration": calibration,
                "miscoverage": self.miscoverage(upper), "topk": self.branch_and_bound(upper),
                "fixed_sva": self.fixed_cutoffs(upper)}


def describe_split(data, rows):
    clusters = np.unique(data.clusters[rows])
    return {"n_queries": len(rows), "queries": data.names[rows].tolist(),
            "n_clusters": len(clusters), "clusters": clusters.tolist(),
            "n_eligible_pairs": int(data.eligible[rows].sum())}


def evaluate_job(job):
    started = time.monotonic()
    name, source_db, target_db, dev, cal, test = job
    source = DATA[source_db]
    fits = fit_source(source, dev, cal)
    # For transfer, target features and labels first enter this job here.
    target = DATA[target_db]
    panel = Panel(target, test)
    exact = panel.measure("exact_bnb", None, np.where(panel.eligible, panel.one, 0),
                          fit={"n_parameters": 0})
    if (exact["miscoverage"]["overall"]["n_miscovered"]
            or any(row["n_missed_topk_items"] for row in exact["topk"].values())
            or any(row["n_missed_ge_tau"] for row in exact["fixed_sva"].values())):
        raise RuntimeError(f"{name}: exact bound lost hits")
    methods = [exact]
    x_test = target.features[test][panel.eligible]
    test_bins = panel.bins[panel.eligible]
    models = {}
    for (family, alpha), (model, info, global_shift, bin_shifts) in fits.items():
        fit_info = {"quantile": 1 - alpha, "n_dev_pairs": int(source.eligible[dev].sum()), **info}
        if family == "quad":
            exported = model.export(alpha, bin_shifts)
            fit_info["n_regression_parameters"] = len(model.beta)
            fit_info["regression"] = {k: exported[k] for k in ("center", "scale", "bias", "w1", "w2")}
            if source_db != target_db and alpha in (0.01, 0.05):
                alpha_id = {0.01: "001", 0.05: "005"}[alpha]
                models[f"cqr_mondrian_{source_db}_a{alpha_id}.json"] = exported
        pred = model.predict(x_test)
        for calibration, shifts in (("global", global_shift), ("mondrian", bin_shifts)):
            if calibration == "global":
                eta = np.inf if shifts["eta"] is None else shifts["eta"]
            else:
                eta = np.asarray([shifts[b]["eta"] for b in BINS])[test_bins]
            upper = np.zeros_like(panel.one)
            upper[panel.eligible] = panel.one[panel.eligible] * np.clip(pred + eta, 0, 1)
            methods.append(panel.measure(f"{family}_{calibration}", alpha, upper, fit_info, shifts))
    return {
        "id": name, "source": source_db, "target": target_db,
        "dev": describe_split(source, dev), "cal": describe_split(source, cal),
        "test": describe_split(target, test),
        "unpruned": {**panel.calls(panel.eligible), "roc5": panel.retrieval(panel.eligible),
                     "roc5_queries_with_positives": dict(zip(panel.levels, (panel.totals > 0).sum(0).tolist()))},
        "methods": methods, "wall_seconds": time.monotonic() - started,
    }, models


def make_jobs():
    jobs = []
    for db, data in DATA.items():
        for split in range(N_SPLITS):
            dev, cal, test = split_rows(data.clusters, split)
            jobs.append((f"{db}_{split + 1:02d}", db, db, dev, cal, test))
    for source, target in (("scope", "cath"), ("cath", "scope")):
        dev, cal, _ = split_rows(DATA[source].clusters)
        jobs.append((f"{source}_to_{target}", source, target, dev, cal, np.arange(len(DATA[target].names))))
    return jobs


def write_json(path, value):
    pending = path.with_suffix(".json.part")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


PANEL_NAMES = {
    "scope": "SCOPe",
    "cath": "CATH",
    "scope_to_cath": "SCOPe → CATH",
    "cath_to_scope": "CATH → SCOPe",
}
LEARNED_METHODS = ("quad_global", "quad_mondrian", "gbdt_global", "gbdt_mondrian")


def average_fields(rows, *fields):
    return {key: average([row[key] for row in rows]) for key in fields}


def aggregate_runs(runs):
    """Apply equal split weights to rate summaries; retain raw counts in runs."""
    methods = []
    for rows in zip(*(run["methods"] for run in runs), strict=True):
        first = rows[0]
        coverage = {}
        for name in first["miscoverage"]:
            cells = [row["miscoverage"][name] for row in rows]
            coverage[name] = {
                **average_fields(cells, "miscoverage_rate"),
                "eligible_only": average_fields([cell["eligible_only"] for cell in cells], "miscoverage_rate"),
            }
        topk = {}
        for k, result in first["topk"].items():
            cells = [row["topk"][k] for row in rows]
            topk[k] = {**average_fields(cells, "mean_3d_calls", "speedup_3d_calls", "topk_miss_rate"),
                       "roc5": average_fields([cell["roc5"] for cell in cells], *result["roc5"])}
            if k == "50":
                topk[k]["by_min_len_bin"] = {
                    name: average_fields([cell["by_min_len_bin"][name] for cell in cells], "topk_miss_rate")
                    for name in BINS}
        fixed = {
            level: average_fields([row["fixed_sva"][level] for row in rows], "mean_3d_calls",
                                  "speedup_3d_calls", "fnr_pairs_ge_tau", "fnr_cluster_ge_tau")
            for level in first["fixed_sva"]}
        methods.append({"method": first["method"], "alpha": first["alpha"], "miscoverage": coverage,
                        "topk": topk, "fixed_sva": fixed})
    unpruned = [run["unpruned"] for run in runs]
    return {"n_runs": len(runs), "methods": methods,
            "unpruned": {**average_fields(unpruned, "mean_3d_calls"),
                         "roc5": average_fields([row["roc5"] for row in unpruned], *unpruned[0]["roc5"])}}


def summarize(receipt):
    """Write the aggregate receipt and its Markdown summary from complete runs."""
    if receipt["status"] != "complete" or len(receipt["runs"]) != receipt["expected_runs"]:
        raise ValueError("A complete evaluation receipt is required")
    panels = {
        db: aggregate_runs([r for r in receipt["runs"].values() if r["source"] == r["target"] == db])
        for db in CONFIGS}
    panels.update({name: aggregate_runs([receipt["runs"][name]])
                   for name in PANEL_NAMES if name not in panels})
    receipt["aggregate"] = panels
    results = {name: {(r["method"], r["alpha"]): r for r in panel["methods"]} for name, panel in panels.items()}

    def number(value, places=1):
        return f"{value:.{places}f}" if value is not None else "—"

    def percent(value):
        return f"{100 * value:.2f}%" if value is not None else "—"

    def table(header, rows):
        return ["| " + " | ".join(row) + " |" for row in (header, ["---"] * len(header), *rows)]

    def coverage(rows, family, alpha, name):
        return tuple(rows[family + suffix, alpha]["miscoverage"][name]["miscoverage_rate"]
                     for suffix in ("_global", "_mondrian"))

    def top_cell(row):
        return f'{number(row["mean_3d_calls"])} / {number(row["speedup_3d_calls"], 2)}× / {percent(row["topk_miss_rate"])}'

    def roc_cell(row):
        return " / ".join(number(v, 3) for v in row.values())

    alpha = 0.05
    shortest = {db: coverage(rows, "quad", alpha, BINS[0]) for db, rows in results.items()}
    short_intro = ", ".join(
        f"{PANEL_NAMES[db]} {percent(before)} → {percent(after)}" for db, (before, after) in shortest.items())
    above = [PANEL_NAMES[db] for db, (_, after) in shortest.items() if after > alpha]
    above_text = ", ".join(above[:-1]) + " and " + above[-1] if len(above) > 1 else "".join(above)
    verdict = (f"The shortest bin remained above 5% on {above_text}."
               if above else "The shortest bin reached at most 5% on all four panels.")
    lines = [
        "# Mondrian length-binned CQR", "",
        "SCOPe1000 and CATH1000 each contributed one million Stage-1 candidates. All runs used "
        "`ca_reflect (55 cos - 20)`, `--rev --comp-bias --rescore3d --topk 1000`, and `csls = 0.0`.", "",
        f"At α = 0.05, quadratic score miscoverage for min length ≤70 was {short_intro} "
        f"(global → Mondrian). {verdict}", "",
        "Within-database tables average 10 cluster-disjoint 50/25/25 dev/cal/test splits. Each transfer "
        "uses the seed-77 source cluster split (approximately 2/3 dev and 1/3 cal) and tests all 1,000 "
        "target queries. Fitting and calibration use eligible source pairs. The two variants of each family "
        "share a quantile fit. The quadratic uses smoothed pinball loss with a small L2 penalty. "
        "The transfer fits also produce the four quadratic JSON exports.", "",
        "## Score miscoverage", "",
        "Each cell gives global → Mondrian miscoverage, measured as the fraction of dumped pairs with "
        "`score_3d > U`. Exact BnB had 0% miscoverage in every run and slice. The receipt includes "
        "eligible-only rates. These are empirical rates on clustered pairs and under transfer between databases.", "",
    ]
    slice_names = ("overall", *BINS, *RATIOS)
    rows = [
        [PANEL_NAMES[db], f"{a:.2f}", family, *(
            " → ".join(percent(v) for v in coverage(methods, family, a, name)) for name in slice_names)]
        for db, methods in results.items() for a in ALPHAS for family in ("quad", "gbdt")]
    lines += table(["Panel", "α", "Fit", "Overall", "≤70", "71–110", "111–170", "171–260", ">260",
                    "Ratio ≤0.6", "Ratio >0.6"], rows)
    lines += ["", "## Top-50 branch-and-bound", "",
              "Cells give mean 3D calls per query / speedup over unpruned eligible calls / mean per-query "
              "fraction of true Top-50 hits missed. Candidates are visited in descending bound order.", ""]
    rows = []
    for db, methods in results.items():
        for a in ALPHAS:
            rows.append([PANEL_NAMES[db], f"{a:.2f}", top_cell(methods["exact_bnb", None]["topk"]["50"]),
                         *(top_cell(methods[m, a]["topk"]["50"]) for m in LEARNED_METHODS)])
    lines += table(["Panel", "α", "Exact", "Quad global", "Quad Mondrian", "GBDT global", "GBDT Mondrian"], rows)
    lines += ["", "At α = 0.05, bin miss rates use true Top-50 items in each bin as the denominator. "
              "ROC5 uses level-specific false positives and the full-gallery positive count, with fine / broad "
              "ordered as SFam / Fold for SCOPe and Hom / Top for CATH.", ""]
    rows = []
    for db, methods in results.items():
        for m, a in (("exact_bnb", None), *((m, alpha) for m in LEARNED_METHODS)):
            top = methods[m, a]["topk"]["50"]
            rows.append([PANEL_NAMES[db], m, roc_cell(top["roc5"]),
                         *(percent(top["by_min_len_bin"][name]["topk_miss_rate"]) for name in BINS)])
    lines += table(["Panel", "Method", "ROC5 fine / broad", "≤70", "71–110", "111–170", "171–260", ">260"], rows)
    lines += ["", "## Fixed SVA P = 0.5 cutoffs", "",
              "The aa14 tables ship under the `scope_q1000` and `cath` filenames. The receipt records "
              "the paths, score cutoffs, and interpolation brackets. The table gives calls per query / call "
              "speedup / pair FNR / mean cluster FNR at α = 0.05. Cluster FNR averages clusters with at least "
              "one cutoff-positive pair.", ""]

    def fixed_cell(row):
        return (f'{number(row["mean_3d_calls"])} / {number(row["speedup_3d_calls"], 2)}× / '
                f'{percent(row["fnr_pairs_ge_tau"])} / {percent(row["fnr_cluster_ge_tau"])}')

    rows = []
    for db, methods in results.items():
        for level in methods["exact_bnb", None]["fixed_sva"]:
            rows.append([PANEL_NAMES[db], level, fixed_cell(methods["exact_bnb", None]["fixed_sva"][level]),
                         *(fixed_cell(methods[m, alpha]["fixed_sva"][level]) for m in LEARNED_METHODS)])
    lines += table(["Panel", "Cutoff", "Exact", "Quad global", "Quad Mondrian", "GBDT global", "GBDT Mondrian"], rows)
    lines += ["", "<details>", "<summary>Top-10 and Top-100 at α = 0.05</summary>", "",
              "Cells give calls / speedup / misses / ROC5 fine / broad.", ""]
    rows = []
    for db, methods in results.items():
        for k in ("10", "100"):
            cells = [methods[m, a]["topk"][k] for m, a in (("exact_bnb", None), *((m, alpha) for m in LEARNED_METHODS))]
            rows.append([PANEL_NAMES[db], k, *(f"{top_cell(c)} / {roc_cell(c['roc5'])}" for c in cells)])
    lines += table(["Panel", "K", "Exact", "Quad global", "Quad Mondrian", "GBDT global", "GBDT Mondrian"], rows)
    lines += ["", "</details>", "", "The [JSON receipt](mondrian_cqr_receipt.json) includes every "
              "method, α, K, threshold, and length slice, with per-run split membership, denominators, "
              "calibration ranks and shifts, and aggregate tables.", "", "## Model exports", "",
              "The four files in `models/` use `zerop_cqr_quad_mondrian_v1`. Standardize each feature as "
              "`z = (x - center) / scale`. Compute `q_hat = bias + sum(w1*z + w2*z*z)`, "
              "select the right-inclusive bin with `std::lower_bound`, and use "
              "`U = score_1d * clamp(q_hat + bin_eta[bin], 0, 1)` for eligible candidates.", "",
              "## Reproduce", "", "```bash",
              "ZEROP_CQR_DIR=... ZEROP_CQR_EVALSET_DIR=... python3 -B mondrian_cqr.py --workers 10",
              "```", ""]
    (ROOT / "summary.md").write_text("\n".join(lines))
    write_json(ROOT / "mondrian_cqr_receipt.json", receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--report-only", action="store_true", help="Regenerate summary from the complete receipt.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    path = ROOT / "mondrian_cqr_receipt.json"
    if args.report_only:
        summarize(json.loads(path.read_text()))
        return
    global DATA
    DATA = {db: load_data(db) for db in CONFIGS}
    for db, data in DATA.items():
        print(db, data.audit, {level: v["tau"] for level, v in data.cutoffs.items()}, flush=True)
    jobs = make_jobs()

    # Compile the Numba kernels before forking.
    sample = Panel(DATA["scope"], np.arange(1))
    sample.retrieval(sample.eligible)
    replay(sample.truth, sample.eligible, sample.score, sample.one, sample.target, 10)
    receipt = {
        "status": "running", "expected_runs": len(jobs), "seed": SEED, "csls": CSLS,
        "scoring": "ca_reflect (55 cos - 20), --rev --comp-bias --rescore3d --topk 1000",
        "sva_aa_weight": 1.4, "sva_mode": SVA_MODE, "features": list(FEATURES), "alphas": list(ALPHAS), "top_k": list(KS),
        "min_len_bin_edges": list(EDGES), "min_len_bins": list(BINS), "length_ratio_slices": list(RATIOS),
        "software": {"python": sys.version.split()[0], "executable": sys.executable,
                     "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
                     "scikit_learn": sklearn.__version__, "numba": numba.__version__},
        "regressors": {"quad": {"loss": "smoothed pinball", "smoothing_width": QUAD_SMOOTHING,
                                "l2_penalty": QUAD_RIDGE}, "gbdt": HGB},
        "protocol": {
            "within": "Ten draws per database, 50/25/25 by cluster with individual splits disjoint. "
                      "SeedSequence([77, split_index]) using zero-based indices.",
            "transfer": "default_rng(77) on sorted source clusters, rounded 2/3 dev and the remainder cal. "
                        "Fit and calibrate on source eligible pairs only, then score all target queries. "
                        "Quadratic exports use these same source fits and Mondrian shifts.",
            "features": "Computed at the 1D-to-3D boundary; rank is zero-based pre3d row order within query.",
            "calibration": "Finite-sample ceil((n+1)*(1-alpha)) order statistic of eligible residuals; "
                           "unavailable rank uses numeric 1.0 in a bin or the exact bound for global.",
            "miscoverage": "Strict score_3d > U on all dumped pairs (eligible-only rates also reported). "
                           "Ineligible scores are known zero and assigned U=0.",
            "topk": "Eligible candidates in descending U, pre3d rank breaks U ties. Stop at U < heap-min score "
                    "once the heap fills. True score ties use ascending gallery index. Overall misses are "
                    "query-macro averages. Bin rates pool true Top-50 items within each bin.",
            "roc5": "Rank all observed hits by descending 3D score then ascending gallery index, followed by "
                    "the remaining nonself gallery in index order. Average cumulative TPs at the first five "
                    "level-specific FPs divided by the full-gallery positive count. Omit zero-positive queries.",
            "fixed_sva": "First p=0.5 crossing, interpolated from shipped target-table point probabilities. "
                         "Pair FNR pools positives; cluster FNR averages the pair FNR of clusters with "
                         "at least one positive. Uses the same bound as Top-K.",
            "speedup": "Unpruned eligible 3D calls divided by visited calls.",
            "aggregate": "Within-database metrics average defined split-level rates with equal split weights.",
        },
        "datasets": {db: {"audit": d.audit, "inputs": d.inputs, "cutoffs": d.cutoffs} for db, d in DATA.items()},
        "models": {}, "runs": {},
    }
    write_json(path, receipt)
    models_dir = ROOT / "models"
    models_dir.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("fork")) as pool:
        pending = {pool.submit(evaluate_job, job): job[0] for job in jobs}
        for future in as_completed(pending):
            name = pending[future]
            run, models = future.result()
            receipt["runs"][name] = run
            for filename, model in models.items():
                model_path = models_dir / filename
                write_json(model_path, model)
                receipt["models"][str(model_path.relative_to(ROOT))] = {
                    "sha256": file_info(model_path)["sha256"], "source_run": name,
                    "alpha": model["alpha"],
                }
            write_json(path, receipt)
            print(f"{len(receipt['runs']):2}/{len(jobs)} {name} finished in {run['wall_seconds']:.1f} s", flush=True)
    receipt["status"] = "complete"
    receipt["runs"] = {key: receipt["runs"][key] for key, *_ in jobs}
    receipt["models"] = dict(sorted(receipt["models"].items()))
    summarize(receipt)


if __name__ == "__main__":
    main()
