"""Shared helpers for the MIT SVA refit: labels, score loading, table construction, metrics.

Table construction is the exact m20 recipe (analyze_sva_lookup.py:build_lookup_for_method):
60,000-pair subsample (seed 20261117), 180 quantile knots + 96 uniform p50..p99.9 knots rounded to
4 decimals, largest-gap filling to exactly 276 knots, Venn-Abers at n_grid=256, then
Fam <= SFam <= Fold enforcement. The Venn-Abers call is zerop.calibrate.venn_abers.
"""
import os
import sys
from pathlib import Path

import numpy as np

# Labels come from ZEROP_SVA_LABELS (an npz written by export_labels.py) when set, so the fit and
# evaluation can run on a cluster node. Otherwise ZEROP_PANEL_ROOT: paper panel root
# (0p_paper_panelAB) holding scripts/panel_common.py.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from zerop.calibrate import venn_abers  # noqa: E402

LEVELS = ("fam", "sfam", "fold")
COLS = ("score", "fam_p_low", "fam_p_high", "fam_p", "sfam_p_low", "sfam_p_high", "sfam_p",
        "fold_p_low", "fold_p_high", "fold_p")
_ES = {}


class _NpzEvalSet:
    """The EvalSet fields used here (ids, di, labels, queries, alignable, N), read from an npz."""

    def __init__(self, z, bench):
        self.ids = [str(x) for x in z[f"{bench}__ids"]]
        self.labels = [tuple(str(v) for v in row) for row in z[f"{bench}__labels"]]
        self.queries = [str(x) for x in z[f"{bench}__queries"]]
        self.alignable = z[f"{bench}__alignable"].astype(bool)
        self.di = {n: i for i, n in enumerate(self.ids)}
        self.N = len(self.ids)


def evalset(bench):
    """scope_q1000 / scope_all / cath EvalSet (labels: [fam, sfam, fold] or [S35, H, T])."""
    if bench not in _ES:
        if os.environ.get("ZEROP_SVA_LABELS"):
            with np.load(os.environ["ZEROP_SVA_LABELS"]) as z:
                _ES[bench] = _NpzEvalSet(z, bench)
        else:
            sys.path.insert(0, os.path.join(os.environ["ZEROP_PANEL_ROOT"], "scripts"))
            import panel_common as P
            _ES[bench] = P.make_evalset(bench)
    return _ES[bench]


def load_pairs(tsv, bench, queries=None):
    """Read q, t, score, TM, LDDT columns. Keep unique non-self labelled pairs, file order.

    Returns dict(q=query names, sc=score, tm, ld, y={fam,sfam,fold}, qfold=query fold labels).
    Matches venn_abers_fast_all.load_tsv: first occurrence of (q, t) wins.
    """
    es = evalset("scope_all" if bench.startswith("scope") else "cath")
    qset = None if queries is None else set(queries)
    seen = set()
    qs, ts, sc, tm, ld = [], [], [], [], []
    with open(tsv) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 3:
                continue
            q, t = p[0], p[1]
            if q == t or q not in es.di or t not in es.di or (qset is not None and q not in qset):
                continue
            if (q, t) in seen:
                continue
            seen.add((q, t))
            qs.append(es.di[q]); ts.append(es.di[t]); sc.append(float(p[2]))
            tm.append(float(p[3]) if len(p) > 3 else np.nan)
            ld.append(float(p[4]) if len(p) > 4 else np.nan)
    qi, ti = np.asarray(qs), np.asarray(ts)
    lab = np.asarray(es.labels)
    y = {lv: (lab[qi, k] == lab[ti, k]).astype(np.float64) for k, lv in enumerate(LEVELS)}
    return dict(qi=qi, ti=ti, sc=np.asarray(sc), tm=np.asarray(tm), ld=np.asarray(ld), y=y, qfold=lab[qi, 2])


def build_table(sc, y):
    """276-knot SVA table (dict of COLS -> arrays) with the m20 construction."""
    rng = np.random.default_rng(20261117)
    idx = np.arange(len(sc))
    if len(idx) > 60000:
        idx = rng.choice(idx, size=60000, replace=False)
    grid = np.unique(np.round(np.concatenate([
        np.quantile(sc[idx], np.linspace(0.0, 1.0, 180)),
        np.linspace(float(np.percentile(sc[idx], 50)), float(np.percentile(sc[idx], 99.9)), 96),
    ]), 4))
    while len(grid) < 276:
        gaps = np.diff(grid)
        j = int(np.argmax(gaps))
        xnew = round(float((grid[j] + grid[j + 1]) / 2.0), 4)
        if xnew <= grid[j] or xnew >= grid[j + 1]:
            xnew = float(np.nextafter(grid[j], grid[j + 1], dtype=np.float64))
        grid = np.unique(np.sort(np.concatenate([grid, [xnew]])))
    if len(grid) != 276:
        raise RuntimeError(f"lookup grid has {len(grid)} knots, expected 276")
    out = {"score": grid}
    for lv in LEVELS:
        lo, hi, p = venn_abers(sc[idx], y[lv][idx], grid, n_grid=256)
        out[f"{lv}_p_low"], out[f"{lv}_p_high"], out[f"{lv}_p"] = lo, hi, p
    for suf in ("_p_low", "_p_high", "_p"):
        out["sfam" + suf] = np.maximum(out["sfam" + suf], out["fam" + suf])
        out["fold" + suf] = np.maximum(out["fold" + suf], out["sfam" + suf])
    return out


def write_csv(table, path):
    import csv
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(COLS)
        for i in range(len(table["score"])):
            w.writerow([float(table[c][i]) for c in COLS])


def ece15(p, y, n_bins=15):
    """15-bin ECE, identical to venn_abers_fast_all.ece_15."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    cnt = np.bincount(idx, minlength=n_bins).astype(np.float64)
    sp = np.bincount(idx, weights=p, minlength=n_bins)
    sy = np.bincount(idx, weights=y, minlength=n_bins)
    m = cnt > 0
    return float(np.sum(np.abs(sp[m] - sy[m])) / float(len(y)))


COND_THRESHOLDS = (0.5, 0.7)


class _Pooled:
    """Pooled 15-bin calibration sums over one or more prediction sets (all pairs and p >= thr)."""

    def __init__(self, n_bins=15):
        self.n_bins = n_bins
        self.sums = {t: dict(cnt=np.zeros(n_bins), sp=np.zeros(n_bins), sy=np.zeros(n_bins), sse=0.0)
                     for t in (0.0,) + COND_THRESHOLDS}

    def add(self, p, y):
        bins = np.linspace(0.0, 1.0, self.n_bins + 1)
        idx = np.clip(np.digitize(p, bins) - 1, 0, self.n_bins - 1)
        for t, d in self.sums.items():
            m = p >= t
            d["cnt"] += np.bincount(idx[m], minlength=self.n_bins)
            d["sp"] += np.bincount(idx[m], weights=p[m], minlength=self.n_bins)
            d["sy"] += np.bincount(idx[m], weights=y[m], minlength=self.n_bins)
            d["sse"] += float(np.sum((p[m] - y[m]) ** 2))

    def result(self):
        out = {}
        for t, d in self.sums.items():
            n = float(d["cnt"].sum())
            key = "all" if t == 0.0 else f"p_ge_{t:.2f}"
            if n == 0:
                out[key] = dict(n_pairs=0)
                continue
            mp, my = float(d["sp"].sum()) / n, float(d["sy"].sum()) / n
            out[key] = dict(n_pairs=int(n), mean_p=mp, pos_rate=my, bias=mp - my,
                            ece15=float(np.sum(np.abs(d["sp"] - d["sy"]))) / n, brier=d["sse"] / n)
        return out


def conditional_metrics(p, y):
    """15-bin ECE, mean p, observed rate, bias (mean p - rate) and Brier for all pairs and for
    pairs with p >= 0.50 and p >= 0.70. Conditional ECE is normalised by the subset size."""
    pool = _Pooled()
    pool.add(np.asarray(p, np.float64), np.asarray(y, np.float64))
    return pool.result()


def auc_roc(y, s):
    from scipy.stats import rankdata
    npos = float(y.sum()); nneg = float(len(y) - npos)
    if npos == 0 or nneg == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y > 0].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def heldout_metrics(lut, sc, y, base_rate):
    """Apply a shipped-style lookup (zerop.calibrate.SVALookup) to held-out scores.

    BSS uses the calibration-set base rate as the reference forecast (same convention as m20).
    Also reports per-query mean-rate stratified ECE is not used; pair-level metrics only.
    """
    pred = lut.predict(sc)
    res = {}
    for lv in LEVELS:
        p, lo, hi, yy = pred[f"{lv}_p"], pred[f"{lv}_p_low"], pred[f"{lv}_p_high"], y[lv]
        brier = float(np.mean((p - yy) ** 2))
        ref = float(np.mean((base_rate[lv] - yy) ** 2))
        res[lv] = dict(ece15=ece15(p, yy), brier=brier, base_rate_brier=ref, bss=1.0 - brier / ref,
                       width_mean=float(np.mean(hi - lo)), mean_p=float(p.mean()), pos_rate=float(yy.mean()),
                       auroc_raw=auc_roc(yy, sc), conditional=conditional_metrics(p, yy))
    res["n_pairs"] = int(len(sc))
    return res


def fold_split_metrics(sc, y, qfold, n_seeds=20, cap=40000):
    """m20 protocol: 20 whole-fold-disjoint 50/50 splits (seeds 1000..1019), 40k cal cap,
    venn_abers n_grid=384, mean ECE/Brier/BSS/width over splits.

    ``qfold`` is the grouping label (SCOPe query fold, CATH query topology). ``pooled`` pools the
    20 test halves: ECE/bias/Brier for all pairs and the conditional p >= 0.50 / 0.70 subsets.
    """
    _, qf_int = np.unique(qfold, return_inverse=True)
    nf = int(qf_int.max()) + 1
    res = {}
    for lv in LEVELS:
        yy = y[lv]
        eces, briers, refs, widths = [], [], [], []
        pool = _Pooled()
        for seed in range(n_seeds):
            rng = np.random.default_rng(1000 + seed)
            perm = np.arange(nf)
            rng.shuffle(perm)
            in_cal = np.zeros(nf, dtype=bool)
            in_cal[perm[: nf // 2]] = True
            cm = in_cal[qf_int]
            tm = ~cm
            cal_idx = np.flatnonzero(cm)
            if len(cal_idx) > cap:
                cal_idx = rng.choice(cal_idx, size=cap, replace=False)
            lo, hi, p = venn_abers(sc[cal_idx], yy[cal_idx], sc[tm], n_grid=384)
            yt = yy[tm]
            eces.append(ece15(p, yt))
            briers.append(float(np.mean((p - yt) ** 2)))
            refs.append(float(np.mean((float(yy[cm].mean()) - yt) ** 2)))
            widths.append(float(np.mean(hi - lo)))
            pool.add(p, yt)
        b, r = float(np.mean(briers)), float(np.mean(refs))
        res[lv] = dict(ece15_mean=float(np.mean(eces)), ece15_sd=float(np.std(eces)), brier_mean=b,
                       base_rate_brier_mean=r, bss=1.0 - b / r, width_mean=float(np.mean(widths)),
                       auroc_raw=auc_roc(yy, sc), pos_rate=float(yy.mean()), pooled=pool.result())
    res["n_pairs"] = int(len(sc))
    res["n_groups"] = int(nf)
    return res
