#!/usr/bin/env python3
"""Fit the 4 MIT SVA tables, then evaluate MIT vs legacy calibration (held-out
results: tests/data/sva_mit_heldout_20261211_97f7ee5f.json).

Env: ZEROP_PANEL_ROOT (paper panel root) or ZEROP_SVA_LABELS (export_labels.py npz),
ZEROP_SVA_REFIT_DIR (scratch dir), ZEROP_SVA_REFIT_ID (<YYYYMMDD>_<sha8> receipt suffix; default
20261209_2338ebc1, the TM_irls2 refit). The legacy calibration score TSVs (m20 run) go in
$ZEROP_SVA_REFIT_DIR/m20_ref/scores/. Optional ZEROP_SVA_OLD_MIT_DIR: directory with the previous
MIT CSVs, applied to the new MIT scores as a misuse control. ZEROP_SVA_WORKERS: pool size (12).

usage: fit_and_eval.py fit        # writes the 4 MIT CSVs into the repo + fit receipt
       fit_and_eval.py eval       # all metrics -> receipts/sva_refit_metrics_<id>.json
"""
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_k] = "1"
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sva_common as C  # noqa: E402
from zerop.calibrate import SVA_TABLES, SVALookup  # noqa: E402

S = Path(os.environ["ZEROP_SVA_REFIT_DIR"])        # scratch: cands/ scores/ receipts/ m20_ref/scores/
W = Path(__file__).resolve().parents[2]
M20 = S / "m20_ref" / "scores"
DATE, SHA8 = os.environ.get("ZEROP_SVA_REFIT_ID", "20261209_2338ebc1").split("_")
OLD_MIT = os.environ.get("ZEROP_SVA_OLD_MIT_DIR")
WORKERS = int(os.environ.get("ZEROP_SVA_WORKERS", "12"))
BENCH = {"scope": "scope_q1000", "cath": "cath"}
AAS = ("aa14", "aa00")


def cal_tsv(key, mode, aa):
    if mode == "legacy":
        return M20 / f"{BENCH[key]}_swrev3d_ca_reflect_matched_kq_{aa}_fp32.tsv"
    return S / "scores" / f"cal_{BENCH[key]}_{mode}_{aa}.tsv"


def held_tsv(key, mode, aa):
    return S / "scores" / f"heldout_{key}_{mode}_{aa}.tsv"


def fit():
    rec = {}
    for key in BENCH:
        for aa in AAS:
            d = C.load_pairs(cal_tsv(key, "mit", aa), BENCH[key])
            tab = C.build_table(d["sc"], d["y"])
            name = SVA_TABLES[f"{key}_{aa}"]
            out = W / "src" / "zerop" / "data" / "sva" / name
            C.write_csv(tab, out)
            rec[f"{key}_{aa}"] = dict(csv=name, n_pairs=int(len(d["sc"])), n_knots=int(len(tab["score"])),
                                      score_min=float(tab["score"][0]), score_max=float(tab["score"][-1]),
                                      pos_rate={lv: float(d["y"][lv].mean()) for lv in C.LEVELS},
                                      source_tsv=str(cal_tsv(key, "mit", aa)))
            print(f"[fit] {key}_{aa}: {len(d['sc'])} pairs -> {name}", flush=True)
    (S / "receipts" / f"sva_refit_fit_{DATE}_{SHA8}.json").write_text(json.dumps(rec, indent=2) + "\n")


def _foldsplit(args):
    split, key, mode, aa = args
    if split == "cal":
        d = C.load_pairs(cal_tsv(key, mode, aa), BENCH[key])
    else:   # held-out queries: SCOPe fold-disjoint / CATH topology-disjoint 50/50 splits
        d = C.load_pairs(held_tsv(key, mode, aa), key)
    return (split, key, mode, aa), C.fold_split_metrics(d["sc"], d["y"], d["qfold"])


def _pmax(pa, pb):
    out = {}
    for lv in C.LEVELS:
        dd = np.abs(pa[f"{lv}_p"] - pb[f"{lv}_p"])
        out[lv] = dict(max=float(dd.max()), p99=float(np.quantile(dd, 0.99)), mean=float(dd.mean()))
    out["max_all_levels"] = max(out[lv]["max"] for lv in C.LEVELS)
    return out


def _join(a, b):
    """Rows of b aligned to a on (query, target); returns index arrays into a and b."""
    ka = a["qi"].astype(np.int64) * 1_000_000 + a["ti"]
    kb = b["qi"].astype(np.int64) * 1_000_000 + b["ti"]
    common, ia, ib = np.intersect1d(ka, kb, return_indices=True)
    return ia, ib


def evaluate():
    t0 = time.time()
    res = dict(meta=dict(date=DATE, code_commit=SHA8, tables={k: v for k, v in SVA_TABLES.items()},
                         calibration="SCOPe40 q1000 (999 q) and CATH S40 (1,000 q) matched-k_q fp32 pairs",
                         heldout="SCOPe40 held-out 10,203 q and CATH S40 unseen-topology 6,146 q; default search "
                                 "path: int8, Stage-1 top-1000, --max-out 1000, --cos-shift -20",
                         bss_reference="calibration-panel base rate (constant forecast)"))
    # 1) 20-split whole-fold-disjoint protocol on the calibration panels (m20 protocol)
    # 1b) the same protocol on the held-out queries (groups: SCOPe query fold, CATH query topology)
    tasks = [("heldout", k, m, aa) for k in BENCH for m in ("mit", "legacy") for aa in AAS]
    tasks += [("cal", k, m, aa) for k in BENCH for m in ("mit", "legacy", "mitvec") for aa in AAS]
    with mp.get_context("fork").Pool(WORKERS) as pool:
        rows = pool.map(_foldsplit, tasks, chunksize=1)
    res["cal_foldsplit20"] = {f"{k}_{aa}_{m}": v for (sp, k, m, aa), v in rows if sp == "cal"}
    res["heldout_groupsplit20"] = {f"{k}_{aa}_{m}": v for (sp, k, m, aa), v in rows if sp == "heldout"}
    print(f"[eval] fold-split done {time.time() - t0:.0f}s", flush=True)

    res["heldout"], res["vec3d_dp"], res["misuse_legacy_table_on_mit"] = {}, {}, {}
    for key in BENCH:
        for aa in AAS:
            name = f"{key}_{aa}"
            cal_mit = C.load_pairs(cal_tsv(key, "mit", aa), BENCH[key])
            cal_leg = C.load_pairs(cal_tsv(key, "legacy", aa), BENCH[key])
            cal_vec = C.load_pairs(cal_tsv(key, "mitvec", aa), BENCH[key])
            base = {lv: float(cal_mit["y"][lv].mean()) for lv in C.LEVELS}
            base_leg = {lv: float(cal_leg["y"][lv].mean()) for lv in C.LEVELS}
            lut_mit, lut_leg = SVALookup(name), SVALookup(name, mode="legacy")

            # 2) held-out generalization
            h = {}
            hm = C.load_pairs(held_tsv(key, "mit", aa), key)
            hl = C.load_pairs(held_tsv(key, "legacy", aa), key)
            hv = C.load_pairs(held_tsv(key, "mitvec", aa), key)
            h["mit_table_on_mit_scalar"] = C.heldout_metrics(lut_mit, hm["sc"], hm["y"], base)
            h["mit_table_on_mit_vec3d"] = C.heldout_metrics(lut_mit, hv["sc"], hv["y"], base)
            h["legacy_table_on_legacy"] = C.heldout_metrics(lut_leg, hl["sc"], hl["y"], base_leg)
            h["legacy_table_on_mit_scalar_MISUSE"] = C.heldout_metrics(lut_leg, hm["sc"], hm["y"], base)
            if OLD_MIT:
                old = Path(OLD_MIT) / next(f for f in os.listdir(OLD_MIT)
                                           if f.startswith(f"sva_lookup_{BENCH[key]}_ca_reflect_mit3d_{aa}_"))
                h["old_mit_table_on_mit_scalar_MISUSE"] = C.heldout_metrics(SVALookup(csv_path=old), hm["sc"],
                                                                            hm["y"], base)
                h["old_mit_table_csv"] = old.name
            h["n_queries"] = int(len(np.unique(hm["qi"])))
            res["heldout"][name] = h

            # 3) scalar vs --vec3d |dp| with the shipped MIT table, on identical pairs
            dp = {}
            for tag, a, b in (("cal", cal_mit, cal_vec), ("heldout", hm, hv)):
                ia, ib = _join(a, b)
                dsc = np.abs(a["sc"][ia] - b["sc"][ib])
                dp[tag] = dict(n_pairs=int(len(ia)), max_abs_dscore=float(dsc.max()),
                               max_rel_dscore=float(np.max(dsc / np.maximum(np.abs(a["sc"][ia]), 1.0))),
                               dp=_pmax(lut_mit.predict(a["sc"][ia]), lut_mit.predict(b["sc"][ib])))
            # table fit on vec3d scores vs table fit on scalar scores, both evaluated on the scalar grid
            tab_v = C.build_table(cal_vec["sc"], cal_vec["y"])
            g = lut_mit.grid
            dp["table_fit_vec3d_vs_scalar_on_grid"] = max(
                float(np.max(np.abs(np.interp(g, tab_v["score"], tab_v[f"{lv}_p"]) - lut_mit.cols[f"{lv}_p"])))
                for lv in C.LEVELS)
            res["vec3d_dp"][name] = dp
            print(f"[eval] {name} done {time.time() - t0:.0f}s", flush=True)
    res["seconds"] = round(time.time() - t0, 1)
    out = S / "receipts" / f"sva_refit_metrics_{DATE}_{SHA8}.json"
    out.write_text(json.dumps(res, indent=2) + "\n")
    print(f"[eval] wrote {out}", flush=True)


if __name__ == "__main__":
    {"fit": fit, "eval": evaluate}[sys.argv[1]]()
