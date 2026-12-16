#!/usr/bin/env python3
"""Evaluation 2: cas_hard (9 Divergent Class 2 Effector Pairs) + cas_biology (30 Catalytic Correspondences).

Chains (5 unique structures, 9 divergent pairs):
  - 4oo8A : SpCas9 chain A (L=1301, Type II, Cas9/IscB lineage, RuvC + HNH)
  - 4oo8D : SpCas9 chain D (L=1163, Type II, HNH catalytic loop unmodeled)
  - 5id6A : LbCas12a chain A (L=1190 ATOM-only MSE-stripped db_index space, Type V-A, Cas12a/TnpB lineage)
  - 8cszD : OgeuIscB chain D (L=494, ancestral Cas9 transposon nuclease, RuvC + HNH)
  - 8exaA : ISDra2 TnpB chain A (L=341, ancestral Cas12 transposon nuclease, RuvC)

Strict rules enforced:
  - csls = 0.0 everywhere
  - 0 neural weights (no learned or neural comparison rows)
  - 0 fitted dataset scalars on vc_clean55_polymer_null & vc_clean55_unitless
"""
import os as _zp_os, sys as _zp_sys  # paper_repro path shim (see _paths.py)
_zp_root = _zp_os.path.dirname(_zp_os.path.dirname(_zp_os.path.abspath(__file__)))
_zp_sys.path[:0] = [_zp_root] + [_zp_os.path.join(_zp_root, _d) for _d in sorted(_zp_os.listdir(_zp_root))
                    if _zp_os.path.isdir(_zp_os.path.join(_zp_root, _d)) and not _d.startswith(('_', '.'))]
from _paths import P as _P  # noqa: E402
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np

PANEL_ROOT = Path(_P("PANEL"))
MD_DIR = PANEL_ROOT / "multidomain_bench"
CAS_DIR = PANEL_ROOT / "cas_bench"
sys.path.insert(0, str(MD_DIR))
sys.path.insert(0, str(PANEL_ROOT / "scripts"))
sys.path.insert(0, _P("LIB"))

import md_common as M                  # noqa: E402
import panel_common as P               # noqa: E402
from conformal_crc import level_fnr_crc  # noqa: E402
from sva_lookup import SVALookup as LegacySVALookup  # noqa: E402
from zerop.calibrate import SVALookup     # noqa: E402
from zerop.pool import domain_vector      # noqa: E402

BENCH_CAS_HARD = Path((_P("NSA_REPO") + "/benchmarks/cas_hard"))
BIO_DIR = Path(os.environ.get("ZEROP_CAS_BIO_DIR", _P("NSA_REPO") + "/evals/cas_biology"))
PANEL_CAS_HARD = Path(os.environ.get("ZEROP_CAS_PANEL_DIR", _P("NSA_REPO") + "/fastcoop/panels/cas_hard"))


def parse_atom_only_pdb(path):
    """Parse ATOM-only residues (matching cas_hard dom PDBs where 5id6A drops 19 HETATM MSE -> L=1190)."""
    order, tab, names = [], {}, {}
    for line in open(path, errors="replace"):
        if line.startswith("ENDMDL"):
            break
        if not line.startswith("ATOM  "):
            continue
        rn = line[17:20].strip()
        atom = line[12:16].strip()
        if atom not in ("N", "CA", "C"):
            continue
        key = (line[21], int(line[22:26]), line[26])
        if key not in tab:
            tab[key] = {}
            names[key] = rn
            order.append(key)
        if atom not in tab[key]:
            tab[key][atom] = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
    out = []
    for k in order:
        if all(a in tab[k] for a in ("N", "CA", "C")):
            bb = np.array([tab[k]["N"], tab[k]["CA"], tab[k]["C"]], dtype=np.float64)
            aa1 = M.AA3_TO_1.get(names[k], "A")
            out.append({"key": k, "aa1": aa1, "bb": bb})
    return out


def lddt_aligned_and_fair(ca_q, ca_t, pairs, thresholds=(0.5, 1.0, 2.0, 4.0), radius=15.0):
    """Return (lddt_aligned, lddt_fair): aligned-pair lDDT and whole-chain length-fair symmetric lDDT."""
    if len(pairs) < 2:
        return 0.0, 0.0
    P_arr = np.asarray(pairs, dtype=np.int64)
    ca_q = np.asarray(ca_q, dtype=np.float64)
    ca_t = np.asarray(ca_t, dtype=np.float64)

    # 1. Aligned-subset lDDT (Mariani / structural_quality.py: query-side neighbors among aligned residues)
    Pa = ca_q[P_arr[:, 0]]
    Pb = ca_t[P_arr[:, 1]]
    Da = np.linalg.norm(Pa[:, None, :] - Pa[None, :, :], axis=-1)
    Db = np.linalg.norm(Pb[:, None, :] - Pb[None, :, :], axis=-1)
    iu_al = np.triu_indices(len(P_arr), 1)
    mask_al = (Da[iu_al] < radius) & (Da[iu_al] > 1e-6)
    if int(mask_al.sum()) > 0:
        diff_al = np.abs(Da[iu_al][mask_al] - Db[iu_al][mask_al])
        lddt_al = float(np.mean([np.mean(diff_al < t) for t in thresholds]))
    else:
        lddt_al = 0.0

    # 2. Whole-chain length-fair symmetric lDDT
    fair_parts = []
    for X, Y, a, b in ((ca_q, ca_t, 0, 1), (ca_t, ca_q, 1, 0)):
        DX = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=-1)
        iu = np.triu_indices(len(X), 1)
        denom = int((DX[iu] < radius).sum())
        if denom == 0:
            fair_parts.append(0.0)
            continue
        ia, ib = P_arr[:, a], P_arr[:, b]
        da = DX[np.ix_(ia, ia)]
        db = np.linalg.norm(Y[ib][:, None, :] - Y[ib][None, :, :], axis=-1)
        m = da[iu_al] < radius
        diff = np.abs(da[iu_al][m] - db[iu_al][m])
        fair_parts.append(float(np.mean([np.sum(diff < t) for t in thresholds])) / float(denom))
    return lddt_al, float(np.mean(fair_parts))


def shift4_prec_rec(pred_pairs, ref_pairs):
    ps = set(map(tuple, pred_pairs))
    rs = set(map(tuple, ref_pairs))
    if not ps:
        return 0.0, 0.0
    if not rs:
        return 0.0, 0.0

    def hit(i, j, target_set):
        for di in range(-4, 5):
            for dj in range(-4, 5):
                if (i + di, j + dj) in target_set:
                    return True
        return False

    p4 = sum(1 for (i, j) in ps if hit(i, j, rs)) / float(len(ps))
    r4 = sum(1 for (i, j) in rs if hit(i, j, ps)) / float(len(rs))
    return p4, r4


def score_biology_one_pair(path_pairs, ca_q, ca_t, corrs):
    """Exact replica of cas_biology/check.py for a single pair."""
    p_dict = {int(i): int(j) for i, j in path_pairs}
    L1, L2 = len(ca_q), len(ca_t)
    W = 5
    # Kabsch superposition of query onto target using aligned pairs
    if len(p_dict) >= 3:
        P_pts = np.array([ca_q[i] for i in p_dict], dtype=np.float64)
        Q_pts = np.array([ca_t[j] for j in p_dict.values()], dtype=np.float64)
        pc, qc = P_pts.mean(0), Q_pts.mean(0)
        U, _, Vt = np.linalg.svd((P_pts - pc).T @ (Q_pts - qc))
        d = np.sign(np.linalg.det(Vt.T @ U.T))
        R = Vt.T @ np.diag([1.0, 1.0, float(d)]) @ U.T
        tvec = qc - R @ pc
    else:
        R, tvec = None, None

    per = []
    for c in corrs:
        qi, tj = int(c["q"]), int(c["t"])
        got = p_dict.get(qi)
        delta = None if got is None else int(got - tj)
        verdict = (
            "unaligned" if got is None
            else "exact" if delta == 0
            else "within2" if abs(delta) <= 2
            else "missed"
        )
        qs = [q for q in range(qi - W, qi + W + 1) if 0 <= q < L1]
        hit = sum(1 for q in qs if p_dict.get(q) is not None and abs(p_dict[q] - tj) <= W)
        win_frac = hit / float(len(qs)) if qs else 0.0
        ind_dist = (
            float(np.linalg.norm(R @ ca_q[qi] + tvec - ca_t[tj]))
            if R is not None else None
        )
        per.append({
            "site": c["site"],
            "q_label": c["q_label"],
            "t_label": c["t_label"],
            "q": qi,
            "t": tj,
            "aligned_to": got,
            "delta": delta,
            "verdict": verdict,
            "window_frac": round(win_frac, 4),
            "induced_ca_dist_A": round(ind_dist, 3) if ind_dist is not None else None,
        })
    return per


def run_foldseek_easy_variants(pdb_dir, pairs_list, threads, work_dir):
    """Run Stock Foldseek easy-search across native fspref (stringent e=0.001 & unfiltered e=inf) and exhaustive."""
    out = {}
    configs = [
        ("Stock_Foldseek_fspref_3Di_AA_stringentE001", 2, 0, "0.001"),
        ("Stock_Foldseek_fspref_3Di_AA_einf", 2, 0, "inf"),
        ("Stock_Foldseek_fspref_3Di_einf", 0, 0, "inf"),
        ("Stock_Foldseek_3Di_exhaustive", 0, 1, "inf"),
        ("Stock_Foldseek_3Di_AA_exhaustive", 2, 1, "inf"),
    ]
    q_names = sorted({q for q, _ in pairs_list})
    t_names = sorted({t for _, t in pairs_list})
    q_dir = work_dir / "fs_q"
    t_dir = work_dir / "fs_t"
    q_dir.mkdir(exist_ok=True)
    t_dir.mkdir(exist_ok=True)
    for nm in q_names:
        dst = q_dir / f"{nm}.pdb"
        if not dst.exists():
            dst.symlink_to(pdb_dir / f"{nm}.pdb")
    for nm in t_names:
        dst = t_dir / f"{nm}.pdb"
        if not dst.exists():
            dst.symlink_to(pdb_dir / f"{nm}.pdb")

    for arm_name, atype, exh, ev in configs:
        tsv = work_dir / f"easy_{arm_name}.tsv"
        tmp = work_dir / f"tmp_{arm_name}"
        if tmp.exists():
            subprocess.run(["rm", "-rf", str(tmp)], check=True)
        cmd = P.fs_argv(
            M.BIN_FS, "easy-search", str(q_dir), str(t_dir), str(tsv), str(tmp),
            "--alignment-type", str(atype),
            "-e", str(ev),
            "--max-seqs", "1000",
            "--threads", str(threads),
            "--format-output", "query,target,bits,evalue,qtmscore,ttmscore,alntmscore,alnlen,qstart,qend,tstart,tend,qaln,taln",
        )
        if exh:
            cmd += ["--exhaustive-search", "1"]
        t0 = time.monotonic()
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        dt = time.monotonic() - t0
        scores, paths, meta = {}, {}, {}
        for line in open(tsv):
            p = line.rstrip("\n").split("\t")
            if len(p) < 14:
                continue
            qn, tn = p[0].replace(".pdb", ""), p[1].replace(".pdb", "")
            bits = float(p[2])
            if (qn, tn) in scores and scores[(qn, tn)] >= bits:
                continue
            scores[(qn, tn)] = bits
            paths[(qn, tn)] = M.decode_qaln_taln(p[8], p[10], p[12], p[13])
            meta[(qn, tn)] = {
                "bits": bits,
                "evalue": float(p[3]),
                "qtmscore": float(p[4]),
                "ttmscore": float(p[5]),
                "alntmscore": float(p[6]),
                "alnlen": int(p[7]),
            }
        out[arm_name] = (scores, paths, meta, round(dt, 3))
    return out


def tier0_vec_from_upoly(u_poly, seg):
    return domain_vector(u_poly, seg)


def run_eval2(threads=16):
    t_start = time.monotonic()
    M.verify_binaries()
    work_dir = CAS_DIR / "work_eval2_cas_hard"
    pdb_dir = work_dir / "pdbs"
    work_dir.mkdir(parents=True, exist_ok=True)
    pdb_dir.mkdir(parents=True, exist_ok=True)

    raw_rows = [json.loads(s) for s in (BENCH_CAS_HARD / "pairs.jsonl").read_text().splitlines()]
    panel_rows = {
        r["pair_id"]: r
        for r in map(json.loads, (PANEL_CAS_HARD / "pairs.jsonl").read_text().splitlines())
    }
    expected = json.loads((BIO_DIR / "expected.json").read_text())

    # Deduplicate the 5 chains from dom1/dom2 PDBs and verify exact CA match across all 9 pairs
    chain_entities = {}
    pair_specs = []
    for r in raw_rows:
        pid = r["pair_id"]
        qn, tn = pid.split("_vs_")
        pr = panel_rows[pid]
        for nm, key, exp_L in ((qn, "pdb_dom1", pr["L1"]), (tn, "pdb_dom2", pr["L2"])):
            parsed = parse_atom_only_pdb(BENCH_CAS_HARD / r[key])
            assert len(parsed) == exp_L, f"{pid} {nm}: len {len(parsed)} != {exp_L}"
            bb = np.stack([x["bb"] for x in parsed], axis=0)
            aa_s = "".join(x["aa1"] for x in parsed)
            if nm not in chain_entities:
                chain_entities[nm] = {
                    "name": nm,
                    "bb": bb,
                    "aa_str": aa_s,
                    "seg": M.compute_segments_covalent(bb),
                }
            else:
                ca_diff = float(np.max(np.abs(chain_entities[nm]["bb"][:, 1, :] - bb[:, 1, :])))
                assert ca_diff < 1e-4, f"Duplicate chain CA mismatch for {nm}: {ca_diff}"
        # Verify ref_alignment identical between raw_rows and panel_rows
        assert r["ref_alignment"] == pr["ref_alignment"], f"ref mismatch on {pid}"
        pair_specs.append({
            "pair_id": pid,
            "q": qn,
            "t": tn,
            "L1": pr["L1"],
            "L2": pr["L2"],
            "teacher_z": r["teacher_z"],
            "ref": [tuple(x) for x in pr["ref_alignment"]],
            "correspondences": expected["correspondences"][pid],
        })

    # Verify expected.json db_index & observed_aa on all 5 chains (especially 5id6A 1190-res MSE-stripped!)
    coord_audit = {}
    for ch_name, sites in expected["residues"].items():
        ent = chain_entities[ch_name]
        aa_s = ent["aa_str"]
        coord_audit[ch_name] = {"L": len(aa_s), "sites": {}}
        for sname, sinfo in sites.items():
            dbi = sinfo["db_index"]
            obs = sinfo["observed_aa"]
            if dbi is None:
                coord_audit[ch_name]["sites"][sname] = {"status": "absent_in_model"}
                continue
            got_aa = aa_s[int(dbi)]
            assert got_aa == obs, f"{ch_name} {sname} db_index={dbi}: got {got_aa}, expected {obs}"
            coord_audit[ch_name]["sites"][sname] = {
                "paper_num": sinfo["paper_num"],
                "db_index": int(dbi),
                "observed_aa": got_aa,
                "expected_aa": sinfo["expected_aa"],
                "ca_xyz": [round(float(v), 3) for v in ent["bb"][int(dbi), 1, :]],
            }
    print("[Eval 2] Verified all 5 cas_hard chains & expected.json catalytic db_index residues (incl. 5id6A L=1190)!", flush=True)

    entities = [chain_entities[k] for k in sorted(chain_entities)]
    M.featurize_entities_parallel(entities, workers=min(threads, len(entities)))
    for e in entities:
        M.write_clean_pdb(pdb_dir / f"{e['name']}.pdb", e["bb"], e["aa_str"])
    coords_p, feat_poly_p, feat_ul_p = M.write_coords_and_feats_bin(work_dir, entities)

    pairs_list = [(ps["q"], ps["t"]) for ps in pair_specs]
    aln_set = set(pairs_list)
    q2t = {}
    for qn, tn in pairs_list:
        q2t.setdefault(qn, []).append(tn)

    pairs_tsv = work_dir / "cas_hard_pairs.tsv"
    with open(pairs_tsv, "w") as f:
        for qn, tn in pairs_list:
            f.write(f"{qn}\t{tn}\n")

    db_base = work_dir / "fs_db"
    n2k, fs_entries, max_ca_err = M.build_foldseek_db(pdb_dir, db_base, entities, threads=threads)

    raw_scores, raw_paths, fs_meta_by_arm, timings = {}, {}, {}, {}

    # 1. 0p SW / SWrev / SWrev3d / iter2
    sw_specs = [
        ("0p_polymer_null_sw_aa00", feat_poly_p, "sw", 0.0),
        ("0p_polymer_null_sw_aa14", feat_poly_p, "sw", 1.4),
        ("0p_polymer_null_swrev_aa00", feat_poly_p, "swrev", 0.0),
        ("0p_polymer_null_swrev_aa14", feat_poly_p, "swrev", 1.4),
        ("0p_polymer_null_swrev3d_aa00", feat_poly_p, "swrev3d", 0.0),
        ("0p_polymer_null_swrev3d_aa14", feat_poly_p, "swrev3d", 1.4),
        ("0p_polymer_null_swrev3d_iter2_aa00", feat_poly_p, "swrev3d_iter2", 0.0),
        ("0p_polymer_null_swrev3d_iter2_aa14", feat_poly_p, "swrev3d_iter2", 1.4),
        ("0p_unitless_swrev3d_aa14", feat_ul_p, "swrev3d", 1.4),
    ]
    for arm_name, fp, var, aa in sw_specs:
        sc, pt, dt = M.run_0p_sw_cell(coords_p, fp, pairs_tsv, pairs_tsv, var, aa, threads, work_dir, arm_name)
        raw_scores[arm_name] = sc
        raw_paths[arm_name] = pt
        timings[arm_name] = round(dt, 3)

    # 2. 0p + LoLAlign and Stock 3Di + LoLAlign (md0 & md1, aa=0.0 & 1.4)
    lol_runner = M.LolBatchRunner(entities, fs_entries, threads=threads, legacy_calibrated_arm=True)
    lol_specs = [
        ("0p_polymer_null_lol_md0_aa00", "0p_polymer_null", 0, 0.0),
        ("0p_polymer_null_lol_md0_aa14", "0p_polymer_null", 0, 1.4),
        ("0p_polymer_null_lol_md1_aa00", "0p_polymer_null", 1, 0.0),
        ("0p_polymer_null_lol_md1_aa14", "0p_polymer_null", 1, 1.4),
        ("Stock_3Di_LoLAlign_md0_aa00", "3di", 0, 0.0),
        ("Stock_3Di_LoLAlign_md0_aa14", "3di", 0, 1.4),
        ("Stock_3Di_LoLAlign_md1_aa00", "3di", 1, 0.0),
        ("Stock_3Di_LoLAlign_md1_aa14", "3di", 1, 1.4),
    ]
    for arm_name, atype, md, aa in lol_specs:
        sc, pt, dt = lol_runner.run(q2t, aln_set, atype, md, aa)
        raw_scores[arm_name] = sc
        raw_paths[arm_name] = pt
        timings[arm_name] = round(dt, 3)

    # 3. Stock Foldseek easy-search (default fspref & exhaustive)
    fs_out = run_foldseek_easy_variants(pdb_dir, pairs_list, threads, work_dir)
    for arm_name, (sc, pt, meta, dt) in fs_out.items():
        raw_scores[arm_name] = sc
        raw_paths[arm_name] = pt
        fs_meta_by_arm[arm_name] = meta
        timings[arm_name] = dt

    # 4. Classical 0-neural-weight structural aligners from cas_biology/preds (TMalign & DALI oracle)
    for cls_name, fn in (("TMalign_classical", "TMalign.json"), ("DALI_oracle_ref", "DALI.json")):
        d = json.loads((BIO_DIR / "preds" / fn).read_text())
        raw_scores[cls_name] = {(pid.split("_vs_")[0], pid.split("_vs_")[1]): float("nan") for pid in d["paths"]}
        raw_paths[cls_name] = {
            (pid.split("_vs_")[0], pid.split("_vs_")[1]): [(int(i), int(j)) for i, j in v]
            for pid, v in d["paths"].items()
        }

    # 5. Tier-0 prefilter & conformal survival + SVA calibrated probabilities in SCOPe40 11,202 decoy background!
    es_sc = P.make_evalset("scope_q1000")
    z_sc = np.load(M.CA_REFLECT_DATA / "tier0_vec512_ca_reflect_scope.npz")
    Z_sc = z_sc["Z"].astype(np.float32)
    Z_sc /= np.maximum(np.linalg.norm(Z_sc, axis=1, keepdims=True), 1e-8)
    # Zero-shot SCOPe40 q1000 Fold-CRC thresholds (raw cosine & per-query z-score)
    names_sc = [str(x) for x in z_sc["names"]]
    idx_sc = {nm: i for i, nm in enumerate(names_sc)}
    Z_es = np.zeros((es_sc.N, 512), np.float32)
    for nm, gi in es_sc.di.items():
        if nm in idx_sc:
            Z_es[gi] = Z_sc[idx_sc[nm]]
    q_gi = np.array([es_sc.di[q] for q in es_sc.queries], np.int32)
    S_mono = (Z_es[q_gi] @ Z_es.T).astype(np.float32)
    gmask = es_sc.gallery_mask()
    S_mono[:, ~gmask] = -np.inf
    for r, qi in enumerate(q_gi):
        S_mono[r, qi] = -np.inf
    fold_sc = np.array([es_sc.labels[i][2] for i in range(es_sc.N)])
    pos_fold_sc = [np.flatnonzero((fold_sc == fold_sc[qi]) & gmask & (np.arange(es_sc.N) != qi)) for qi in q_gi]
    q_folds_sc = np.array([fold_sc[qi] for qi in q_gi])
    lam_cos_10 = float(level_fnr_crc(S_mono, pos_fold_sc, alpha=0.10, cluster_ids_cal=q_folds_sc)["lambda_"])
    lam_cos_20 = float(level_fnr_crc(S_mono, pos_fold_sc, alpha=0.20, cluster_ids_cal=q_folds_sc)["lambda_"])
    mu_sc = np.nanmean(np.where(np.isfinite(S_mono), S_mono, np.nan), axis=1, keepdims=True)
    sd_sc = np.maximum(np.nanstd(np.where(np.isfinite(S_mono), S_mono, np.nan), axis=1, keepdims=True), 1e-8)
    Z_mono_sc = np.where(np.isfinite(S_mono), (S_mono - mu_sc) / sd_sc, -np.inf).astype(np.float32)
    lam_z_10 = float(level_fnr_crc(Z_mono_sc, pos_fold_sc, alpha=0.10, cluster_ids_cal=q_folds_sc)["lambda_"])
    lam_z_20 = float(level_fnr_crc(Z_mono_sc, pos_fold_sc, alpha=0.20, cluster_ids_cal=q_folds_sc)["lambda_"])

    Z_cas = {e["name"]: tier0_vec_from_upoly(e["u_poly"], e["seg"]) for e in entities}
    lut_sw_aa14 = SVALookup("scope_aa14_legacy")
    lut_sw_aa00 = SVALookup("scope_aa00_legacy")
    lut_lol_aa14 = LegacySVALookup("scope_q1000", "0p_vc_clean55_lol_md1_aa14")

    tier0_and_sva_per_pair = {}
    for ps in pair_specs:
        pid, qn, tn = ps["pair_id"], ps["q"], ps["t"]
        vq, vt = Z_cas[qn], Z_cas[tn]
        cos_qt = float(np.dot(vq, vt))
        decoy_cos = Z_sc @ vq  # 11,202 SCOPe40 decoys
        rank_vs_scope = int(np.sum(decoy_cos > cos_qt)) + 1
        mu_q = float(np.mean(decoy_cos))
        sd_q = max(float(np.std(decoy_cos)), 1e-8)
        z_qt = (cos_qt - mu_q) / sd_q

        sc_sw14 = raw_scores["0p_polymer_null_swrev3d_aa14"].get((qn, tn), 0.0)
        sc_sw00 = raw_scores["0p_polymer_null_swrev3d_aa00"].get((qn, tn), 0.0)
        sc_lol14 = raw_scores["0p_polymer_null_lol_md1_aa14"].get((qn, tn), 0.0)
        pr_sw14 = lut_sw_aa14.predict([sc_sw14])
        pr_sw00 = lut_sw_aa00.predict([sc_sw00])
        pr_lol14 = lut_lol_aa14.predict([sc_lol14])

        tier0_and_sva_per_pair[pid] = {
            "tier0_cosine": round(cos_qt, 4),
            "tier0_zscore_vs_scope40": round(z_qt, 3),
            "tier0_rank_in_11202_scope40": rank_vs_scope,
            "tier0_in_top1000": rank_vs_scope <= 1000,
            "conformal_pass_Fold_alpha010_cos": cos_qt >= lam_cos_10,
            "conformal_pass_Fold_alpha020_cos": cos_qt >= lam_cos_20,
            "conformal_pass_Fold_alpha010_z": z_qt >= lam_z_10,
            "conformal_pass_Fold_alpha020_z": z_qt >= lam_z_20,
            "sva_swrev3d_aa14": {
                "score": round(sc_sw14, 2),
                "P_Fold": round(float(pr_sw14["fold_p"][0]), 4),
                "P_Fold_band": [round(float(pr_sw14["fold_p_low"][0]), 4), round(float(pr_sw14["fold_p_high"][0]), 4)],
                "P_SFam": round(float(pr_sw14["sfam_p"][0]), 4),
                "P_SFam_band": [round(float(pr_sw14["sfam_p_low"][0]), 4), round(float(pr_sw14["sfam_p_high"][0]), 4)],
            },
            "sva_swrev3d_aa00": {
                "score": round(sc_sw00, 2),
                "P_Fold": round(float(pr_sw00["fold_p"][0]), 4),
                "P_SFam": round(float(pr_sw00["sfam_p"][0]), 4),
            },
            "sva_lol_md1_aa14": {
                "score": round(sc_lol14, 4),
                "P_Fold": round(float(pr_lol14["fold_p"][0]), 4),
                "P_Fold_band": [round(float(pr_lol14["fold_p_low"][0]), 4), round(float(pr_lol14["fold_p_high"][0]), 4)],
                "P_SFam": round(float(pr_lol14["sfam_p"][0]), 4),
                "P_SFam_band": [round(float(pr_lol14["sfam_p_low"][0]), 4), round(float(pr_lol14["sfam_p_high"][0]), 4)],
            },
        }

    arms_order = (
        [x[0] for x in sw_specs]
        + [x[0] for x in lol_specs]
        + list(fs_out.keys())
        + ["TMalign_classical", "DALI_oracle_ref"]
    )

    arm_summaries = {}
    per_pair_full = {ps["pair_id"]: {} for ps in pair_specs}

    for arm in arms_order:
        pt_map = raw_paths[arm]
        sc_map = raw_scores[arm]
        f1s, precs, recs, p4s, r4s = [], [], [], [], []
        tms, rmsds, lddts, lddts_fair, lalis, n_hits = [], [], [], [], [], []
        cat_counts = {"exact": 0, "within2": 0, "missed": 0, "unaligned": 0}
        cat_windows = []
        cat_dists = []
        ruvc_only_exact = 0
        ruvc_only_total = 0
        hnh_only_exact = 0
        hnh_only_total = 0

        for ps in pair_specs:
            pid, qn, tn = ps["pair_id"], ps["q"], ps["t"]
            pred = pt_map.get((qn, tn), [])
            ref = ps["ref"]
            ps_set, rs_set = set(pred), set(ref)
            tp = len(ps_set & rs_set)
            f1 = (2.0 * tp / float(len(ps_set) + len(rs_set))) if (ps_set and rs_set) else 0.0
            prec = (tp / float(len(ps_set))) if ps_set else 0.0
            rec = (tp / float(len(rs_set))) if rs_set else 0.0
            p4, r4 = shift4_prec_rec(pred, ref)

            ca_q = chain_entities[qn]["bb"][:, 1, :]
            ca_t = chain_entities[tn]["bb"][:, 1, :]
            rmsd, tm = M.kabsch_rmsd_tm(ca_q, ca_t, pred, norm_L=min(len(ca_q), len(ca_t)))
            lddt_al, lddt_f = lddt_aligned_and_fair(ca_q, ca_t, pred)

            bio_per = score_biology_one_pair(pred, ca_q, ca_t, ps["correspondences"])
            for b in bio_per:
                cat_counts[b["verdict"]] += 1
                cat_windows.append(b["window_frac"])
                if b["induced_ca_dist_A"] is not None:
                    cat_dists.append(b["induced_ca_dist_A"])
                if b["site"].startswith("HNH"):
                    hnh_only_total += 1
                    if b["verdict"] == "exact":
                        hnh_only_exact += 1
                else:
                    ruvc_only_total += 1
                    if b["verdict"] == "exact":
                        ruvc_only_exact += 1

            f1s.append(f1)
            precs.append(prec)
            recs.append(rec)
            p4s.append(p4)
            r4s.append(r4)
            tms.append(tm)
            rmsds.append(rmsd if np.isfinite(rmsd) else np.nan)
            lddts.append(lddt_al)
            lddts_fair.append(lddt_f)
            lalis.append(len(pred))
            n_hits.append(1 if len(pred) > 0 else 0)

            row_detail = {
                "score": round(float(sc_map.get((qn, tn), float("nan"))), 4) if (qn, tn) in sc_map and np.isfinite(sc_map[(qn, tn)]) else None,
                "n_ali": len(pred),
                "F1_vs_DALI": round(f1, 4),
                "Precision": round(prec, 4),
                "Recall": round(rec, 4),
                "Prec_shift4": round(p4, 4),
                "Rec_shift4": round(r4, 4),
                "TM_induced": round(tm, 4),
                "LDDT_aligned": round(lddt_al, 4),
                "LDDT_fair": round(lddt_f, 4),
                "RMSD_A": round(rmsd, 3) if np.isfinite(rmsd) else None,
                "catalytic_correspondences": bio_per,
            }
            if arm in fs_meta_by_arm and (qn, tn) in fs_meta_by_arm[arm]:
                row_detail["foldseek_meta"] = fs_meta_by_arm[arm][(qn, tn)]
            per_pair_full[pid][arm] = row_detail

        tot_cat = sum(cat_counts.values())
        assert tot_cat == 30, (arm, tot_cat)
        arm_summaries[arm] = {
            "is_dali_oracle_self_f1": (arm == "DALI_oracle_ref"),
            "pairs_returned_of_9": int(sum(n_hits)),
            "mean_n_ali": round(float(np.mean(lalis)), 1),
            "mean_F1_vs_DALI": round(float(np.mean(f1s)), 4),
            "mean_Precision": round(float(np.mean(precs)), 4),
            "mean_Recall": round(float(np.mean(recs)), 4),
            "mean_Prec_shift4": round(float(np.mean(p4s)), 4),
            "mean_Rec_shift4": round(float(np.mean(r4s)), 4),
            "mean_TM_induced": round(float(np.mean(tms)), 4),
            "mean_LDDT_aligned": round(float(np.mean(lddts)), 4),
            "mean_LDDT_fair": round(float(np.mean(lddts_fair)), 4),
            "catalytic_30": {
                "exact": cat_counts["exact"],
                "within2": cat_counts["within2"],
                "exact_or_within2": cat_counts["exact"] + cat_counts["within2"],
                "missed": cat_counts["missed"],
                "unaligned": cat_counts["unaligned"],
                "total": 30,
                "ruvc_exact_of_29": f"{ruvc_only_exact}/{ruvc_only_total}",
                "hnh_exact_of_1": f"{hnh_only_exact}/{hnh_only_total}",
                "mean_motif_window": round(float(np.mean(cat_windows)), 4),
                "median_induced_ca_dist_A": round(float(np.median(cat_dists)), 2) if cat_dists else None,
                "mean_induced_ca_dist_A": round(float(np.mean(cat_dists)), 2) if cat_dists else None,
            },
        }
        s = arm_summaries[arm]
        c = s["catalytic_30"]
        print(
            f"  [Eval 2] {arm:38s} | hits={s['pairs_returned_of_9']}/9 | F1={s['mean_F1_vs_DALI']:.4f} "
            f"P±4={s['mean_Prec_shift4']:.4f} | TM={s['mean_TM_induced']:.4f} LDDT={s['mean_LDDT_aligned']:.4f} | "
            f"Cat exact={c['exact']:2d}/30 (±2={c['within2']:2d}, miss={c['missed']:2d}, unal={c['unaligned']:2d}) "
            f"win={c['mean_motif_window']:.3f} medCA={c['median_induced_ca_dist_A']}A",
            flush=True
        )

    out = {
        "evaluation": "eval2_cas_hard_9pairs_and_cas_biology_30_catalytic_sites",
        "csls": 0.0,
        "neural_weights": 0,
        "fitted_dataset_scalars": 0,
        "n_pairs": 9,
        "n_unique_chains": 5,
        "n_catalytic_correspondences": 30,
        "coordinate_mapping_audit_5id6A_mse_stripped": coord_audit,
        "foldseek_db_max_ca_diff_angstrom": round(max_ca_err, 5),
        "scope40_conformal_lambdas_zeroshot": {
            "Fold_alpha010_cos": round(lam_cos_10, 5),
            "Fold_alpha020_cos": round(lam_cos_20, 5),
            "Fold_alpha010_z": round(lam_z_10, 4),
            "Fold_alpha020_z": round(lam_z_20, 4),
        },
        "timings_seconds": timings,
        "total_seconds": round(time.monotonic() - t_start, 2),
        "arms_order": arms_order,
        "arm_summaries": arm_summaries,
        "tier0_and_sva_per_pair": tier0_and_sva_per_pair,
        "per_pair_details": per_pair_full,
    }
    receipt_p = CAS_DIR / "receipt_eval2_cas_hard_biology.json"
    receipt_p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"[Eval 2] Saved {receipt_p} in {out['total_seconds']:.2f}s", flush=True)
    return out


if __name__ == "__main__":
    run_eval2(threads=16)
