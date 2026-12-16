#!/usr/bin/env python3
"""Evaluation 1: Yoon et al., Science 385, 538-543 (2024) (DOI: 10.1126/science.adq0553, PMC12165695)
Ancestral Cas13an & Bacterial Defense HEPN Ribonucleases vs. Canonical Cas13 (Cas13a / Cas13b / Cas13c / Cas13d)
in a Full 11,202-Domain SCOPe40 Decoy Background!

Tests:
  (a) Why Stock Foldseek struggled in Yoon et al. 2024 (Fig. S3):
      - Native-prefilter easy-search (3Di+AA, standard fspref k-mer prefilter; stringent E<=0.001, default E<=10, and unfiltered E<=inf)
      - Exhaustive easy-search (--exhaustive-search 1 -e inf, 3Di and 3Di+AA)
      against 11,202 SCOPe40 decoys + 15 Cas13/Cas13an/HEPN structures, recording fspref drops,
      E-value, bits, qTM, tTM, aligned length, and exact decoy rank (# SCOPe40 FPs above target).
  (b) Zero-parameter 0p vc_clean55_polymer_null (csls = 0.0, 0 neural weights, 0 dataset scalars):
      - Tier-0 (512D polymer_null) rank & zero-shot conformal survival in 11,202 SCOPe40 decoys + Cas targets
      - Stage-2 0p sw, swrev, swrev3d, swrev3d_iter2 (aa=0.0 & 1.4) across all 11,202 SCOPe40 decoys + Cas targets
      - Stage-2 0p + Stock LoLAlign (md0/md1, aa=0.0 & 1.4) and Stock 3Di + LoLAlign (md0/md1, aa=1.4)
      - Precomputed SVA calibrated P(Fold) and P(Superfamily) probability bands [p_low, p_high]
  (c) Active-site HEPN R-X(4,5)-H biology:
      - Checks whether 0p / LoLAlign / Foldseek aligns Cas13an's compact HEPN1/HEPN2 motifs (and single-HEPN
        bacterial defense AbiD/F & HEPT R-X4-H motifs) directly onto canonical Cas13's HEPN1 and/or HEPN2
        catalytic R-X4-H motifs (exact, +-4 residue offset, and post-superposition CA-CA distance in A).
"""
import os as _zp_os, sys as _zp_sys  # paper_repro path shim (see _paths.py)
_zp_root = _zp_os.path.dirname(_zp_os.path.dirname(_zp_os.path.abspath(__file__)))
_zp_sys.path[:0] = [_zp_root] + [_zp_os.path.join(_zp_root, _d) for _d in sorted(_zp_os.listdir(_zp_root))
                    if _zp_os.path.isdir(_zp_os.path.join(_zp_root, _d)) and not _d.startswith(('_', '.'))]
from _paths import P as _P  # noqa: E402
import json
import math
import os
import shutil
import struct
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
YOON_DIR = CAS_DIR / "yoon2024"
SDIR = YOON_DIR / "structures"

sys.path.insert(0, str(MD_DIR))
sys.path.insert(0, str(PANEL_ROOT / "scripts"))
sys.path.insert(0, _P("LIB"))

import md_common as M                    # noqa: E402
import panel_common as P                 # noqa: E402
import step1_export_and_tier0 as S1      # noqa: E402
import eval2_cas_hard_biology as E2      # noqa: E402
from zerop.calibrate import SVALookup    # noqa: E402
from sva_lookup import SVALookup as LegacySVALookup  # noqa: E402
from conformal_crc import level_fnr_crc  # noqa: E402

# Complete literature- and MSA-verified structure & HEPN R-X(4,5)-H active-site panel
PANEL_STRUCTS = [
    # --- Ancestral Cas13an clade (Yoon et al. Science 2024, Table S1-S3, Figs. 1-4) ---
    {
        "id": "Cas13an13_A0A7C5SD50",
        "group": "Cas13an",
        "role": "Flagship Cas13an in Yoon et al. Fig. 1B, Fig. 1D, Fig. S1A, Table S1 (Thermopetrobacter sp., HHN68036.1, AFDB pLDDT=73.4)",
        "file": "AF-A0A7C5SD50-F1-model_v6.pdb",
        "chain": "A",
        "hepn_sites": [
            {"domain": "HEPN1", "r_resseq": 118, "h_resseq": 124, "motif": "RNLRLFH"},
            {"domain": "HEPN2", "r_resseq": 358, "h_resseq": 363, "motif": "RNHVAH"},
        ],
    },
    {
        "id": "Cas13an8_A0A951VEH7",
        "group": "Cas13an",
        "role": "Broad-spectrum antiphage defense Cas13an8 in Yoon et al. Fig. 2D-F & Fig. S9 (MBW7837953.1, AFDB pLDDT=69.1)",
        "file": "AF-A0A951VEH7-F1-model_v6.pdb",
        "chain": "A",
        "hepn_sites": [
            {"domain": "HEPN1", "r_resseq": 141, "h_resseq": 146, "motif": "RHYLEH"},
            {"domain": "HEPN2", "r_resseq": 349, "h_resseq": 354, "motif": "RNTLAH"},
        ],
    },
    {
        "id": "Cas13an2_A0A1L3JC97",
        "group": "Cas13an",
        "role": "Biochemically purified Cas13an2 in Yoon et al. Figs. 3-4 with experimental R127A/H132A & R363A/H368A mutants (WP_072559397.1, AFDB pLDDT=46.1)",
        "file": "AF-A0A1L3JC97-F1-model_v6.pdb",
        "chain": "A",
        "hepn_sites": [
            {"domain": "HEPN1", "r_resseq": 127, "h_resseq": 132, "motif": "RHWLEH"},
            {"domain": "HEPN2", "r_resseq": 363, "h_resseq": 368, "motif": "RNQIAH"},
        ],
    },
    {
        "id": "Cas13an3_A0A2G2MTR3",
        "group": "Cas13an",
        "role": "Cas13an3 in vivo GFP knockdown ortholog in Yoon et al. Fig. S8 (PHS38418.1, AFDB pLDDT=61.6)",
        "file": "AF-A0A2G2MTR3-F1-model_v6.pdb",
        "chain": "A",
        "hepn_sites": [
            {"domain": "HEPN1", "r_resseq": 86, "h_resseq": 92, "motif": "RIFSQSH"},
            {"domain": "HEPN2", "r_resseq": 345, "h_resseq": 350, "motif": "RNTIAH"},
        ],
    },
    {
        "id": "Cas13an1_A0A5M8P998",
        "group": "Cas13an",
        "role": "Cas13an1 second original AFDB DALI cluster hit in Table S1 & Fig. 2A small RNA-seq (WP_150213186.1, Candidatus Tokpelaia sp., AFDB pLDDT=46.1)",
        "file": "AF-A0A5M8P998-F1-model_v6.pdb",
        "chain": "A",
        "hepn_sites": [
            {"domain": "HEPN1", "r_resseq": 191, "h_resseq": 196, "motif": "RHFLEH"},
            {"domain": "HEPN2", "r_resseq": 443, "h_resseq": 448, "motif": "RNQIAH"},
        ],
    },
    # --- Bacterial defense single-HEPN ancestors (Yoon et al. Fig. 1D-E) ---
    {
        "id": "AbiDF_A0A3S5XYX8",
        "group": "Defense_Single_HEPN",
        "role": "AbiD/F phage-defense single-HEPN ribonuclease forming sister clade to Cas13an HEPN1 & HEPN2 in Yoon et al. Fig. 1D-E (Mesoplasma entomophilum, AFDB pLDDT=92.3)",
        "file": "AF-A0A3S5XYX8-F1-model_v6.pdb",
        "chain": "A",
        "hepn_sites": [
            {"domain": "HEPN_single", "r_resseq": 125, "h_resseq": 130, "motif": "RNQISH"},
        ],
    },
    {
        "id": "HEPT_5YEP",
        "group": "Defense_Single_HEPN",
        "role": "Canonical toxin-antitoxin single-HEPN ribonuclease SO_3166 in Yoon et al. Fig. 1D (PDB 5YEP chain B, X-ray)",
        "file": "5YEP.pdb",
        "chain": "B",
        "hepn_sites": [
            {"domain": "HEPN_single", "r_resseq": 97, "h_resseq": 102, "motif": "RNIAVH"},
        ],
    },
    # --- Canonical Cas13a / Cas13b / Cas13c / Cas13d ---
    {
        "id": "LshCas13a_5WTK",
        "group": "Canonical_Cas13",
        "subtype": "Cas13a",
        "role": "Canonical Leptotrichia shahii Cas13a crystal structure (PDB 5WTK chain A)",
        "file": "5WTK.pdb",
        "chain": "A",
        "hepn_sites": [
            {"domain": "HEPN1", "r_resseq": 597, "h_resseq": 602, "motif": "RNRILH"},
            {"domain": "HEPN2", "r_resseq": 1278, "h_resseq": 1283, "motif": "RNYISH"},
        ],
    },
    {
        "id": "LbuCas13a_5XWP",
        "group": "Canonical_Cas13",
        "subtype": "Cas13a",
        "role": "Leptotrichia buccalis Cas13a ternary cryo-EM structure used as Yoon et al. Cas13a search query (PDB 5XWP chain A, dHEPN2 R1048A/H1053A)",
        "file": "5XWP.pdb",
        "chain": "A",
        "hepn_sites": [
            {"domain": "HEPN1", "r_resseq": 472, "h_resseq": 477, "motif": "RHGIVH"},
            {"domain": "HEPN2", "r_resseq": 1048, "h_resseq": 1053, "motif": "ANYIAA"},
        ],
    },
    {
        "id": "LbuCas13a_5XWY",
        "group": "Canonical_Cas13",
        "subtype": "Cas13a",
        "role": "LbuCas13a crystal structure compared directly against Cas13an A0A7C5SD50 in Yoon et al. Fig. 1B & Table S1 (PDB 5XWY chain A, dHEPN2 R1048A/H1053A)",
        "file": "5XWY.pdb",
        "chain": "A",
        "hepn_sites": [
            {"domain": "HEPN1", "r_resseq": 472, "h_resseq": 477, "motif": "RHGIVH"},
            {"domain": "HEPN2", "r_resseq": 1048, "h_resseq": 1053, "motif": "ANYIAA"},
        ],
    },
    {
        "id": "PbuCas13b_6DTD",
        "group": "Canonical_Cas13",
        "subtype": "Cas13b",
        "role": "Prevotella buccae Cas13b crystal structure used as Yoon et al. Cas13b search query & Fig. S14A (PDB 6DTD chain A)",
        "file": "6DTD.pdb",
        "chain": "A",
        "hepn_sites": [
            {"domain": "HEPN1", "r_resseq": 156, "h_resseq": 161, "motif": "RNYYSH"},
            {"domain": "HEPN2", "r_resseq": 1068, "h_resseq": 1073, "motif": "RNAFSH"},
        ],
    },
    {
        "id": "Cas13bt3_7VTI",
        "group": "Canonical_Cas13",
        "subtype": "Cas13bt",
        "role": "Compact Type VI-B Cas13bt3 (Cas13X/bt) binary crystal structure (PDB 7VTI chain A)",
        "file": "7VTI.pdb",
        "chain": "A",
        "hepn_sites": [
            {"domain": "HEPN1", "r_resseq": 374, "h_resseq": 380, "motif": "RFVLEQH"},
            {"domain": "HEPN2", "r_resseq": 740, "h_resseq": 746, "motif": "RAFFAHH"},
        ],
    },
    {
        "id": "FndCas13c_A0A9X2MGT7",
        "group": "Canonical_Cas13",
        "subtype": "Cas13c",
        "role": "Fusobacterium necrophorum Cas13c model used as Yoon et al. Cas13c search query in Methods (AF-A0A9X2MGT7, pLDDT=67.9)",
        "file": "AF-A0A9X2MGT7-F1-model_v6.pdb",
        "chain": "A",
        "hepn_sites": [
            {"domain": "HEPN1", "r_resseq": 306, "h_resseq": 311, "motif": "RHYMVH"},
            {"domain": "HEPN2", "r_resseq": 804, "h_resseq": 809, "motif": "RNSIAH"},
        ],
    },
    {
        "id": "EsCas13d_6E9E",
        "group": "Canonical_Cas13",
        "subtype": "Cas13d",
        "role": "Eubacterium siraeum Cas13d binary cryo-EM structure with WT active site (PDB 6E9E chain A)",
        "file": "6E9E.pdb",
        "chain": "A",
        "hepn_sites": [
            {"domain": "HEPN1", "r_resseq": 295, "h_resseq": 300, "motif": "RHWCVH"},
            {"domain": "HEPN2", "r_resseq": 849, "h_resseq": 854, "motif": "RNTVCH"},
        ],
    },
    {
        "id": "EsCas13d_6E9F",
        "group": "Canonical_Cas13",
        "subtype": "Cas13d",
        "role": "EsCas13d ternary cryo-EM structure used as Yoon et al. Cas13d search query in Methods (PDB 6E9F chain A, dHEPN1/2)",
        "file": "6E9F.pdb",
        "chain": "A",
        "hepn_sites": [
            {"domain": "HEPN1", "r_resseq": 295, "h_resseq": 300, "motif": "AHWCVA"},
            {"domain": "HEPN2", "r_resseq": 849, "h_resseq": 854, "motif": "ANTVCA"},
        ],
    },
]


def parse_chain_with_resseq(path, chain="A"):
    order, tab, names = [], {}, {}
    seen_m = False
    for line in open(path, errors="replace"):
        if line.startswith("MODEL") and seen_m:
            break
        if line.startswith("ENDMDL"):
            break
        if line.startswith("MODEL"):
            seen_m = True
        if not line.startswith(("ATOM  ", "HETATM")):
            continue
        rn = line[17:20].strip()
        if line.startswith("HETATM") and rn != "MSE":
            continue
        if rn not in M.AA3_TO_1 or line[21] != chain:
            continue
        at = line[12:16].strip()
        if at not in ("N", "CA", "C"):
            continue
        k = (line[21], int(line[22:26]), line[26].strip())
        if k not in tab:
            tab[k] = {}
            names[k] = rn
            order.append(k)
        if at not in tab[k]:
            tab[k][at] = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
    out = []
    for k in order:
        if all(a in tab[k] for a in ("N", "CA", "C")):
            out.append({
                "resseq": k[1],
                "icode": k[2],
                "aa1": M.AA3_TO_1[names[k]],
                "bb": np.array([tab[k]["N"], tab[k]["CA"], tab[k]["C"]], dtype=np.float64),
            })
    return out


def build_combined_scope_and_cas_0p_bins(work_dir, cas_entities):
    """Combine matching SCOPe40 coordinates and ca_reflect features with Cas entries."""
    sc_coords_p = P.coords_0p_path("scope")
    sc_feat_p = M.CA_REFLECT_DATA / "feat_scope_ca_reflect.bin"
    sc_raw = sc_coords_p.read_bytes()
    n_sc = struct.unpack_from("<i", sc_raw, 0)[0]
    # Read SCOPe domain names
    sc_names, xs, _, _, _, _ = P.T548.read_coords_full(sc_coords_p)
    assert len(sc_names) == n_sc
    archive_ids = (M.CA_REFLECT_DATA / "all_ids_scope.txt").read_text().splitlines()
    sc_name_set = set(sc_names)
    if sc_names != [name for name in archive_ids if name in sc_name_set]:
        raise ValueError("SCOPe40 coordinates and ca_reflect feature archive have different domain orders")
    if sc_feat_p.stat().st_size != sum(map(len, xs)) * M.DIM * np.dtype(np.float32).itemsize:
        raise ValueError("SCOPe40 coordinates and ca_reflect feature archive have different lengths")

    comb_coords = work_dir / "coords_scope_plus_cas_0p.bin"
    comb_feat = work_dir / "feat_scope_plus_cas_ca_reflect.bin"

    n_tot = n_sc + len(cas_entities)
    with open(comb_coords, "wb") as fc:
        fc.write(struct.pack("<i", n_tot))
        fc.write(sc_raw[4:])
        for e in cas_entities:
            nm = e["name"]
            bb = e["bb"]
            L = len(bb)
            fc.write(struct.pack("<i", len(nm)))
            fc.write(nm.encode("ascii"))
            fc.write(struct.pack("<i", L))
            ca = np.ascontiguousarray(bb[:, 1, :], dtype=np.float32)
            fc.write(np.ascontiguousarray(ca[:, 0]).tobytes())
            fc.write(np.ascontiguousarray(ca[:, 1]).tobytes())
            fc.write(np.ascontiguousarray(ca[:, 2]).tobytes())
            clean_aa = "".join(c if c in M.AA1_TO_B62 else "A" for c in e["aa_str"])
            fc.write(clean_aa.encode("ascii"))
            fc.write(b"A" * L)

    with open(comb_feat, "wb") as ff, sc_feat_p.open("rb") as gallery:
        shutil.copyfileobj(gallery, ff)
        for e in cas_entities:
            ff.write(np.ascontiguousarray(e["u_poly"], dtype=np.float32).tobytes())

    return comb_coords, comb_feat, list(sc_names)


def score_hepn_active_site(pred_pairs, ca_q, ca_t, q_sites, t_sites):
    """Evaluate active-site alignment of query HEPN R-X(4,5)-H motif(s) onto target HEPN1/HEPN2 motif(s).

    Checks each query HEPN site against ALL target HEPN sites (and takes the best-matched target HEPN domain,
    so single-HEPN AbiD/F or HEPT matching either HEPN1 or HEPN2 counts cleanly, and tandem Cas13an HEPN1 & HEPN2
    each report which target HEPN domain they map onto!).
    """
    p_map = {int(i): int(j) for i, j in pred_pairs}
    L1 = len(ca_q)
    if len(p_map) >= 3:
        P_pts = np.array([ca_q[i] for i in p_map], dtype=np.float64)
        Q_pts = np.array([ca_t[j] for j in p_map.values()], dtype=np.float64)
        pc, qc = P_pts.mean(0), Q_pts.mean(0)
        U, _, Vt = np.linalg.svd((P_pts - pc).T @ (Q_pts - qc))
        d = np.sign(np.linalg.det(Vt.T @ U.T))
        R = Vt.T @ np.diag([1.0, 1.0, float(d)]) @ U.T
        tvec = qc - R @ pc
    else:
        R, tvec = None, None

    site_reports = []
    for qs in q_sites:
        qr, qh = qs["r_idx0"], qs["h_idx0"]
        got_r = p_map.get(qr)
        got_h = p_map.get(qh)
        # Also look at motif window [qr-2 .. qh+2] mapped positions
        win_q = [i for i in range(max(0, qr - 2), min(L1, qh + 3))]
        mapped_win = [p_map[i] for i in win_q if i in p_map]

        best_cand = None
        for ts in t_sites:
            tr, th = ts["r_idx0"], ts["h_idx0"]
            dr = (got_r - tr) if got_r is not None else None
            dh = (got_h - th) if got_h is not None else None
            # Residue offset score: minimum |offset| on R or H (or motif window hit within +-4 of [tr..th])
            offsets = [abs(x) for x in (dr, dh) if x is not None]
            min_off = min(offsets) if offsets else None
            win_hits = sum(1 for j in mapped_win if (tr - 4) <= j <= (th + 4))
            win_frac = win_hits / float(len(win_q)) if win_q else 0.0
            ca_d_r = float(np.linalg.norm(R @ ca_q[qr] + tvec - ca_t[tr])) if R is not None else None
            ca_d_h = float(np.linalg.norm(R @ ca_q[qh] + tvec - ca_t[th])) if R is not None else None
            mean_ca_d = 0.5 * (ca_d_r + ca_d_h) if (ca_d_r is not None and ca_d_h is not None) else None

            exact_hit = (dr == 0 or dh == 0)
            both_exact = (dr == 0 and dh == 0)
            within4_hit = (min_off is not None and min_off <= 4)

            # Rank candidate target HEPN site by: within4_hit > win_frac > -min_off > -mean_ca_d
            key = (
                1 if both_exact else 0,
                1 if exact_hit else 0,
                1 if within4_hit else 0,
                win_frac,
                -(min_off if min_off is not None else 9999),
                -(mean_ca_d if mean_ca_d is not None else 9999.0),
            )
            cand = {
                "q_domain": qs["domain"],
                "q_motif": qs["motif"],
                "t_domain_matched": ts["domain"],
                "t_motif_matched": ts["motif"],
                "delta_R": dr,
                "delta_H": dh,
                "both_RH_exact": both_exact,
                "any_RH_exact": exact_hit,
                "within4_offset": within4_hit,
                "motif_window_frac": round(win_frac, 4),
                "post_superposition_CA_dist_R_A": round(ca_d_r, 2) if ca_d_r is not None else None,
                "post_superposition_CA_dist_H_A": round(ca_d_h, 2) if ca_d_h is not None else None,
                "post_superposition_CA_dist_mean_A": round(mean_ca_d, 2) if mean_ca_d is not None else None,
                "_sort_key": key,
            }
            if best_cand is None or cand["_sort_key"] > best_cand["_sort_key"]:
                best_cand = cand
        best_cand.pop("_sort_key", None)
        site_reports.append(best_cand)

    any_exact = any(s["any_RH_exact"] for s in site_reports)
    any_within4 = any(s["within4_offset"] for s in site_reports)
    both_domains_within4 = (len(site_reports) >= 2 and all(s["within4_offset"] for s in site_reports)
                            and len({s["t_domain_matched"] for s in site_reports}) >= 2)
    min_ca = min(
        (s["post_superposition_CA_dist_mean_A"] for s in site_reports if s["post_superposition_CA_dist_mean_A"] is not None),
        default=None,
    )
    return {
        "any_HEPN_exact": any_exact,
        "any_HEPN_within4": any_within4,
        "both_HEPN1_and_HEPN2_within4": both_domains_within4,
        "best_HEPN_mean_CA_dist_A": min_ca,
        "per_query_hepn_site": site_reports,
    }


def run_foldseek_vs_scope_and_cas(cas_pdb_dir, cas_names, threads, work_dir):
    """Run Stock Foldseek (default fspref & --exhaustive-search 1) from the 15 Cas/HEPN queries
    against BOTH the 15 Cas/HEPN targets AND the 11,202 SCOPe40 decoys (scope_source DB)!
    """
    scope_db = Path((_P("MPNN_DATA") + "/queue_v2/T548/prep/db/scope_source"))
    cas_db = work_dir / "fs_cas_db"
    if not Path(str(cas_db) + ".index").exists():
        subprocess.run(
            P.fs_argv(M.BIN_FS, "createdb", str(cas_pdb_dir), str(cas_db), "--threads", str(threads)),
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True
        )

    # Concatenate scope_source + cas_db into one 11,217-target DB so Foldseek computes true combined-DB E-values & fspref!
    # Easier and 100% immune to key collisions: run `foldseek search cas_db scope_source` AND `foldseek search cas_db cas_db`
    # with identical flags (-s 9.5 default, -e inf, --max-seqs 12000)! Note: in Foldseek, fspref prefilter k-mer threshold
    # andungapped score threshold are purely per-(query, target) and independent of DB size (`--max-seqs 12000 > 11217`),
    # while E-value scales linearly with target DB size (so E_combined = E_cas_db * (N_scope + N_cas) / N_cas, OR we can
    # directly run `easy-search` against a merged directory or scale by exact Foldseek dbSize!).
    # Wait: let's check how fast `createdb` is on 11,202 PDBs vs `search cas_db scope_source`!
    # `search cas_db scope_source` uses the ALREADY-BUILT 11,202-domain `scope_source` 3Di DB in 1.5 seconds!!
    # AND let's check E-value: when searching `cas_db` vs `scope_source` (`N=11,202`) vs `cas_db` (`N=15`), Foldseek's E-value formula
    # is literally `db_entries * 2^(-bits_eval)`; also build a tiny test or check `easy-search` directly on `cas_pdb_dir`
    # AND `search` against `scope_source` so we report BOTH standalone pairwise `easy-search` E-value AND `11,217`-DB E-value & exact rank!
    results = {}
    modes = [
        ("Stock_Foldseek_fspref_3Di_AA_einf", 2, False),
        ("Exhaustive_Foldseek_3Di_AA", 2, True),
        ("Exhaustive_Foldseek_3Di", 0, True),
    ]
    for mname, atype, is_exh in modes:
        cas_hits = {}
        decoy_bits_by_q = {q: [] for q in cas_names}
        for tgt_tag, tgt_db in (("cas", cas_db), ("scope", scope_db)):
            res_db = work_dir / f"fsres_{mname}_{tgt_tag}"
            tmp_d = work_dir / f"fstmp_{mname}_{tgt_tag}"
            tsv_p = work_dir / f"fstsv_{mname}_{tgt_tag}.tsv"
            if not (tsv_p.exists() and tsv_p.stat().st_size > 50):
                for p in work_dir.glob(f"fsres_{mname}_{tgt_tag}*"):
                    p.unlink()
                if tmp_d.exists():
                    subprocess.run(["rm", "-rf", str(tmp_d)], check=True)
                if is_exh:
                    # Exact exhaustive structurealign over all pairs
                    q_hdr = {k: v.rstrip(b"\x00").split()[0].decode().replace(".pdb", "")
                             for k, v in P._db_entries(str(cas_db) + "_h").items()}
                    t_hdr = {k: v.rstrip(b"\x00").split()[0].decode().replace(".pdb", "")
                             for k, v in P._db_entries(str(tgt_db) + "_h").items()}
                    pref_p = work_dir / f"fspref_exh_{mname}_{tgt_tag}"
                    cur_off = 0
                    idx_lines = []
                    t_keys_sorted = sorted(t_hdr.keys())
                    payload_common = ("".join(f"{tk}\t100\t0\n" for tk in t_keys_sorted).encode("ascii") + b"\x00")
                    with open(pref_p, "wb") as fdat:
                        for qk in sorted(q_hdr.keys()):
                            fdat.write(payload_common)
                            idx_lines.append(f"{qk}\t{cur_off}\t{len(payload_common)}\n")
                            cur_off += len(payload_common)
                    Path(str(pref_p) + ".index").write_text("".join(idx_lines))
                    Path(str(pref_p) + ".dbtype").write_bytes(struct.pack("<I", 7))
                    subprocess.run(
                        P.fs_argv(
                            M.BIN_FS, "structurealign", str(cas_db), str(tgt_db), str(pref_p), str(res_db),
                            "--alignment-type", str(atype), "-a", "-e", "inf", "--threads", str(threads),
                        ),
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True
                    )
                else:
                    subprocess.run(
                        P.fs_argv(
                            M.BIN_FS, "search", str(cas_db), str(tgt_db), str(res_db), str(tmp_d),
                            "--alignment-type", str(atype), "-a", "-e", "inf", "--max-seqs", "12000",
                            "--threads", str(threads),
                        ),
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True
                    )
                fmt = (
                    "query,target,bits,evalue,qtmscore,ttmscore,alntmscore,alnlen,qstart,qend,tstart,tend,qaln,taln"
                    if tgt_tag == "cas" else "query,target,bits,evalue"
                )
                subprocess.run(
                    P.fs_argv(M.BIN_FS, "convertalis", str(cas_db), str(tgt_db), str(res_db), str(tsv_p),
                              "--format-output", fmt, "--threads", str(threads)),
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True
                )

            if tgt_tag == "cas":
                for ln in open(tsv_p):
                    p = ln.rstrip("\n").split("\t")
                    if len(p) < 14:
                        continue
                    qn, tn = p[0].replace(".pdb", ""), p[1].replace(".pdb", "")
                    bits = float(p[2])
                    if (qn, tn) in cas_hits and cas_hits[(qn, tn)]["bits"] >= bits:
                        continue
                    # Scale E-value from N=15 DB to N=11,217 combined DB (and keep raw N=15 E-value too!)
                    ev_15 = float(p[3])
                    ev_11217 = ev_15 * (11217.0 / 15.0)
                    cas_hits[(qn, tn)] = {
                        "bits": bits,
                        "evalue_panel15": ev_15,
                        "evalue_db11217": ev_11217,
                        "qtmscore": round(float(p[4]), 4),
                        "ttmscore": round(float(p[5]), 4),
                        "alntmscore": round(float(p[6]), 4),
                        "alnlen": int(p[7]),
                        "path": M.decode_qaln_taln(p[8], p[10], p[12], p[13]),
                    }
            else:
                seen_qt = {}
                for ln in open(tsv_p):
                    p = ln.rstrip("\n").split("\t")
                    if len(p) < 4:
                        continue
                    qn, tn = p[0].replace(".pdb", ""), p[1].replace(".pdb", "")
                    b = float(p[2])
                    if (qn, tn) not in seen_qt or b > seen_qt[(qn, tn)]:
                        seen_qt[(qn, tn)] = b
                for (qn, _tn), b in seen_qt.items():
                    if qn in decoy_bits_by_q:
                        decoy_bits_by_q[qn].append(b)
        for qn in decoy_bits_by_q:
            decoy_bits_by_q[qn] = np.sort(np.asarray(decoy_bits_by_q[qn], dtype=np.float64))[::-1]
        results[mname] = (cas_hits, decoy_bits_by_q)
    return results


def run_eval1(threads=16):
    t_start = time.monotonic()
    M.verify_binaries()
    work_dir = CAS_DIR / "work_eval1_yoon2024"
    pdb_dir = work_dir / "pdbs"
    work_dir.mkdir(parents=True, exist_ok=True)
    pdb_dir.mkdir(parents=True, exist_ok=True)

    # Parse all 15 structures & verify every HEPN R-X(4,5)-H site!
    cas_entities = []
    struct_meta = {}
    for sp in PANEL_STRUCTS:
        sid = sp["id"]
        parsed = parse_chain_with_resseq(SDIR / sp["file"], sp["chain"])
        bb = np.stack([x["bb"] for x in parsed], axis=0)
        aa_s = "".join(x["aa1"] for x in parsed)
        r2i = {x["resseq"]: idx for idx, x in enumerate(parsed) if x["icode"] == ""}

        verified_sites = []
        for hs in sp["hepn_sites"]:
            ri = r2i[hs["r_resseq"]]
            hi = r2i[hs["h_resseq"]]
            got_motif = aa_s[ri:hi + 1]
            assert got_motif == hs["motif"], f"{sid} {hs['domain']}: got {got_motif} != {hs['motif']}"
            verified_sites.append({
                "domain": hs["domain"],
                "r_resseq": hs["r_resseq"],
                "h_resseq": hs["h_resseq"],
                "r_idx0": int(ri),
                "h_idx0": int(hi),
                "motif": got_motif,
            })
        intramol_dist = None
        if len(verified_sites) == 2:
            c1 = bb[verified_sites[0]["r_idx0"], 1, :]
            c2 = bb[verified_sites[1]["r_idx0"], 1, :]
            intramol_dist = round(float(np.linalg.norm(c1 - c2)), 2)

        ent = {
            "name": sid,
            "bb": bb,
            "aa_str": aa_s,
            "seg": M.compute_segments_covalent(bb),
            "hepn_sites": verified_sites,
            "group": sp["group"],
        }
        cas_entities.append(ent)
        struct_meta[sid] = {
            "id": sid,
            "group": sp["group"],
            "subtype": sp.get("subtype"),
            "role": sp["role"],
            "source_file": sp["file"],
            "source_sha256": M.sha256(SDIR / sp["file"]),
            "chain": sp["chain"],
            "length": len(bb),
            "intramolecular_HEPN1_HEPN2_R_CA_dist_A": intramol_dist,
            "hepn_sites": verified_sites,
        }
    ent_by_name = {e["name"]: e for e in cas_entities}
    cas_names = [e["name"] for e in cas_entities]
    print(f"[Eval 1] Verified all {len(cas_entities)} Cas13an / Defense-HEPN / Canonical-Cas13 structures & R-X(4,5)-H motifs!", flush=True)

    # Featurize 0p (0 neural weights, 0 dataset scalars)
    M.featurize_entities_parallel(cas_entities, workers=min(threads, len(cas_entities)))
    for e in cas_entities:
        M.write_clean_pdb(pdb_dir / f"{e['name']}.pdb", e["bb"], e["aa_str"])

    # Combine with 11,202 SCOPe40 decoys!
    comb_coords, comb_feat, sc_names = build_combined_scope_and_cas_0p_bins(work_dir, cas_entities)
    print(f"[Eval 1] Built combined coords & polymer_null features: {len(sc_names)} SCOPe40 decoys + {len(cas_entities)} Cas/HEPN = {len(sc_names)+len(cas_entities)} structures", flush=True)

    # Tier-0 (512D polymer_null) vectors + zero-shot conformal survival in 11,202 SCOPe40 decoys
    es_sc = P.make_evalset("scope_q1000")
    z_sc = np.load(M.CA_REFLECT_DATA / "tier0_vec512_ca_reflect_scope.npz")
    Z_sc = z_sc["Z"].astype(np.float32)
    Z_sc /= np.maximum(np.linalg.norm(Z_sc, axis=1, keepdims=True), 1e-8)
    names_sc_z = [str(x) for x in z_sc["names"]]
    idx_sc_z = {nm: i for i, nm in enumerate(names_sc_z)}
    Z_es = np.zeros((es_sc.N, 512), np.float32)
    for nm, gi in es_sc.di.items():
        if nm in idx_sc_z:
            Z_es[gi] = Z_sc[idx_sc_z[nm]]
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

    Z_cas = {e["name"]: E2.tier0_vec_from_upoly(e["u_poly"], e["seg"]) for e in cas_entities}

    # Build pair TSVs:
    # - all_vs_11217.tsv: all 15 Cas/HEPN queries x (11,202 SCOPe40 decoys + 14 non-self Cas/HEPN) = 168,240 pairs!
    # - cas_15x14.tsv: all 210 Cas/HEPN non-self pairs for DP alignment path traceback!
    all_vs_scope_tsv = work_dir / "cas_vs_11217.tsv"
    if not all_vs_scope_tsv.exists():
        with open(all_vs_scope_tsv, "w") as f:
            for qn in cas_names:
                for tn in cas_names:
                    if qn != tn:
                        f.write(f"{qn}\t{tn}\n")
                for sn in sc_names:
                    f.write(f"{qn}\t{sn}\n")

    cas_pairs = [(qn, tn) for qn in cas_names for tn in cas_names if qn != tn]
    cas_pairs_set = set(cas_pairs)
    cas_pairs_tsv = work_dir / "cas_210_pairs.tsv"
    with open(cas_pairs_tsv, "w") as f:
        for qn, tn in cas_pairs:
            f.write(f"{qn}\t{tn}\n")

    # Run 0p SW / SWrev3d / iter2 against ALL 11,202 SCOPe40 decoys + Cas targets!
    sw_arms = [
        ("0p_polymer_null_sw_aa00", "sw", 0.0),
        ("0p_polymer_null_sw_aa14", "sw", 1.4),
        ("0p_polymer_null_swrev3d_aa00", "swrev3d", 0.0),
        ("0p_polymer_null_swrev3d_aa14", "swrev3d", 1.4),
        ("0p_polymer_null_swrev3d_iter2_aa00", "swrev3d_iter2", 0.0),
        ("0p_polymer_null_swrev3d_iter2_aa14", "swrev3d_iter2", 1.4),
    ]
    sw_cas_scores, sw_cas_paths, sw_decoy_sorted, timings = {}, {}, {}, {}
    sc_name_set = set(sc_names)
    for arm_name, var, aa in sw_arms:
        sc_all, pt_cas, dt = M.run_0p_sw_cell(
            comb_coords, comb_feat, all_vs_scope_tsv, cas_pairs_tsv, var, aa, threads, work_dir, arm_name
        )
        timings[arm_name] = round(dt, 2)
        sw_cas_scores[arm_name] = {k: v for k, v in sc_all.items() if k in cas_pairs_set}
        sw_cas_paths[arm_name] = pt_cas
        dec_by_q = {qn: [] for qn in cas_names}
        for (qn, tn), v in sc_all.items():
            if tn in sc_name_set:
                dec_by_q[qn].append(v)
        for qn in cas_names:
            dec_by_q[qn] = np.sort(np.asarray(dec_by_q[qn], dtype=np.float64))[::-1]
        sw_decoy_sorted[arm_name] = dec_by_q
        print(f"[Eval 1] {arm_name} scored vs 11,202 SCOPe40 + Cas in {dt:.2f}s", flush=True)

    # Run 0p + LoLAlign and Stock 3Di + LoLAlign on the 210 Cas/HEPN pairs + top-500 Tier-0 SCOPe40 decoys per query!
    # Load SCOPe40 3Di & 0p coords for top-500 decoys? Even better: for LoLAlign, score all 210 Cas/HEPN pairs directly
    # AND load the top-500 SCOPe40 decoys (by 0p swrev3d_aa14 union Tier-0) from coords_scope_0p.bin + scope_source DB!
    cas_db_only = work_dir / "fs_cas_only_db"
    _, fs_cas_entries, max_ca_err = M.build_foldseek_db(pdb_dir, cas_db_only, cas_entities, threads=threads)
    lol_runner = M.LolBatchRunner(cas_entities, fs_cas_entries, threads=threads, legacy_calibrated_arm=True)
    q2t_cas = {qn: [tn for tn in cas_names if tn != qn] for qn in cas_names}
    lol_arms = [
        ("0p_polymer_null_lol_md0_aa00", "0p_polymer_null", 0, 0.0),
        ("0p_polymer_null_lol_md0_aa14", "0p_polymer_null", 0, 1.4),
        ("0p_polymer_null_lol_md1_aa00", "0p_polymer_null", 1, 0.0),
        ("0p_polymer_null_lol_md1_aa14", "0p_polymer_null", 1, 1.4),
        ("Stock_3Di_LoLAlign_md0_aa14", "3di", 0, 1.4),
        ("Stock_3Di_LoLAlign_md1_aa14", "3di", 1, 1.4),
    ]
    lol_cas_scores, lol_cas_paths = {}, {}
    for arm_name, atype, md, aa in lol_arms:
        sc, pt, dt = lol_runner.run(q2t_cas, cas_pairs_set, atype, md, aa)
        lol_cas_scores[arm_name] = sc
        lol_cas_paths[arm_name] = pt
        timings[arm_name] = round(dt, 2)

    # Run Stock Foldseek (native fspref -e inf & exhaustive) vs 11,202 SCOPe40 decoys + Cas!
    t_fs0 = time.monotonic()
    fs_results = run_foldseek_vs_scope_and_cas(pdb_dir, cas_names, threads, work_dir)
    timings["Stock_Foldseek_vs_11217_all_modes"] = round(time.monotonic() - t_fs0, 2)
    print(f"[Eval 1] Stock Foldseek (fspref_einf & exhaustive) vs 11,202 SCOPe40 + Cas done in {timings['Stock_Foldseek_vs_11217_all_modes']:.2f}s", flush=True)

    # SVA Calibrated Probability Lookup Tables
    lut_sw14 = SVALookup("scope_aa14_legacy")
    lut_sw00 = SVALookup("scope_aa00_legacy")
    lut_cath_sw14 = SVALookup("cath_aa14_legacy")
    lut_lol14 = LegacySVALookup("scope_q1000", "0p_vc_clean55_lol_md1_aa14")
    lut_cath_lol14 = LegacySVALookup("cath", "0p_vc_clean55_lol_md1_aa14")

    cas13an_ids = [sp["id"] for sp in PANEL_STRUCTS if sp["group"] == "Cas13an"]
    def_hepn_ids = [sp["id"] for sp in PANEL_STRUCTS if sp["group"] == "Defense_Single_HEPN"]
    canon_ids = [sp["id"] for sp in PANEL_STRUCTS if sp["group"] == "Canonical_Cas13"]

    # Evaluate focal cross-clade pairs in BOTH directions:
    #   Set A (35 pairs): 5 Cas13an queries -> 7 Canonical Cas13 targets (LshCas13a, LbuCas13a x2, PbuCas13b, Cas13bt3, FndCas13c, EsCas13d x2 -> 8 targets! 5 x 8 = 40 pairs!)
    #   Set B (40 pairs): 8 Canonical Cas13 queries -> 5 Cas13an targets (exact Yoon et al. Fig. S3 query direction!)
    #   Set C (26 pairs): 2 Single-HEPN Bacterial Defense (AbiD/F & HEPT) -> 8 Canonical Cas13 + 5 Cas13an targets!
    focal_sets = {
        "Cas13an_to_CanonicalCas13": [(q, t) for q in cas13an_ids for t in canon_ids],
        "CanonicalCas13_to_Cas13an": [(q, t) for q in canon_ids for t in cas13an_ids],
        "SingleHEPN_Defense_to_Cas13an_and_Cas13": [(q, t) for q in def_hepn_ids for t in cas13an_ids + canon_ids],
    }

    def eval_pair_complete(qn, tn):
        eq, et = ent_by_name[qn], ent_by_name[tn]
        ca_q, ca_t = eq["bb"][:, 1, :], et["bb"][:, 1, :]
        vq, vt = Z_cas[qn], Z_cas[tn]
        cos_qt = float(np.dot(vq, vt))
        dec_cos = Z_sc @ vq
        t0_fp_above = int(np.sum(dec_cos > cos_qt))
        z_qt = (cos_qt - float(np.mean(dec_cos))) / max(float(np.std(dec_cos)), 1e-8)

        row = {
            "query": qn,
            "target": tn,
            "L_q": len(ca_q),
            "L_t": len(ca_t),
            "tier0_polymer_null": {
                "cosine": round(cos_qt, 4),
                "zscore_vs_scope40": round(z_qt, 3),
                "decoy_FPs_above_in_11202_scope40": t0_fp_above,
                "rank_vs_decoys": t0_fp_above + 1,
                "in_top1000": t0_fp_above < 1000,
                "conformal_survives_Fold_alpha010_cos": cos_qt >= lam_cos_10,
                "conformal_survives_Fold_alpha020_cos": cos_qt >= lam_cos_20,
                "conformal_survives_Fold_alpha010_z": z_qt >= lam_z_10,
                "conformal_survives_Fold_alpha020_z": z_qt >= lam_z_20,
            },
            "foldseek": {},
            "0p_and_lol": {},
        }

        for fs_mode, (cas_hits, dec_bits) in fs_results.items():
            hit = cas_hits.get((qn, tn))
            if hit is None:
                row["foldseek"][fs_mode] = {
                    "survived_prefilter": False,
                    "detected_stringent_E001": False,
                    "detected_default_E10": False,
                    "bits": None,
                    "evalue_db11217": None,
                    "decoy_FPs_above_in_11202_scope40": 11202,
                    "hepn_biology": score_hepn_active_site([], ca_q, ca_t, eq["hepn_sites"], et["hepn_sites"]),
                }
            else:
                b = hit["bits"]
                fp_above = int(np.sum(dec_bits[qn] > b))
                _, tm_ind = M.kabsch_rmsd_tm(ca_q, ca_t, hit["path"], norm_L=min(len(ca_q), len(ca_t)))
                row["foldseek"][fs_mode] = {
                    "survived_prefilter": True,
                    "detected_stringent_E001": hit["evalue_db11217"] <= 0.001,
                    "detected_E01": hit["evalue_db11217"] <= 0.1,
                    "detected_default_E10": hit["evalue_db11217"] <= 10.0,
                    "bits": b,
                    "evalue_panel15": hit["evalue_panel15"],
                    "evalue_db11217": round(hit["evalue_db11217"], 4),
                    "qtmscore": hit["qtmscore"],
                    "ttmscore": hit["ttmscore"],
                    "alntmscore": hit["alntmscore"],
                    "TM_induced_minL": round(tm_ind, 4),
                    "alnlen": hit["alnlen"],
                    "n_ali_pairs": len(hit["path"]),
                    "decoy_FPs_above_in_11202_scope40": fp_above,
                    "hepn_biology": score_hepn_active_site(hit["path"], ca_q, ca_t, eq["hepn_sites"], et["hepn_sites"]),
                }

        for arm_name, _var, _aa in sw_arms:
            sc = sw_cas_scores[arm_name][(qn, tn)]
            pt = sw_cas_paths[arm_name][(qn, tn)]
            fp_above = int(np.sum(sw_decoy_sorted[arm_name][qn] > sc))
            rmsd, tm_ind = M.kabsch_rmsd_tm(ca_q, ca_t, pt, norm_L=min(len(ca_q), len(ca_t)))
            lddt_al, _ = E2.lddt_aligned_and_fair(ca_q, ca_t, pt)
            entry = {
                "score": round(sc, 3),
                "decoy_FPs_above_in_11202_scope40": fp_above,
                "in_top1_vs_11202_decoys": (fp_above == 0),
                "in_top5_vs_11202_decoys": (fp_above < 5),
                "in_top10_vs_11202_decoys": (fp_above < 10),
                "n_ali_pairs": len(pt),
                "TM_induced_minL": round(tm_ind, 4),
                "LDDT_aligned": round(lddt_al, 4),
                "RMSD_A": round(rmsd, 2) if np.isfinite(rmsd) else None,
                "hepn_biology": score_hepn_active_site(pt, ca_q, ca_t, eq["hepn_sites"], et["hepn_sites"]),
            }
            if arm_name == "0p_polymer_null_swrev3d_aa14":
                pr_sc = lut_sw14.predict([sc])
                pr_ca = lut_cath_sw14.predict([sc])
                entry["SVA_SCOPe"] = {
                    "P_Fold": round(float(pr_sc["fold_p"][0]), 4),
                    "P_Fold_band": [round(float(pr_sc["fold_p_low"][0]), 4), round(float(pr_sc["fold_p_high"][0]), 4)],
                    "P_SFam": round(float(pr_sc["sfam_p"][0]), 4),
                    "P_SFam_band": [round(float(pr_sc["sfam_p_low"][0]), 4), round(float(pr_sc["sfam_p_high"][0]), 4)],
                }
                entry["SVA_CATH"] = {
                    "P_Fold": round(float(pr_ca["fold_p"][0]), 4),
                    "P_SFam": round(float(pr_ca["sfam_p"][0]), 4),
                }
            elif arm_name == "0p_polymer_null_swrev3d_aa00":
                pr_sc = lut_sw00.predict([sc])
                entry["SVA_SCOPe"] = {
                    "P_Fold": round(float(pr_sc["fold_p"][0]), 4),
                    "P_SFam": round(float(pr_sc["sfam_p"][0]), 4),
                }
            row["0p_and_lol"][arm_name] = entry

        for arm_name, _atype, _md, _aa in lol_arms:
            sc = lol_cas_scores[arm_name][(qn, tn)]
            pt = lol_cas_paths[arm_name][(qn, tn)]
            rmsd, tm_ind = M.kabsch_rmsd_tm(ca_q, ca_t, pt, norm_L=min(len(ca_q), len(ca_t)))
            lddt_al, _ = E2.lddt_aligned_and_fair(ca_q, ca_t, pt)
            entry = {
                "score": round(sc, 4),
                "n_ali_pairs": len(pt),
                "TM_induced_minL": round(tm_ind, 4),
                "LDDT_aligned": round(lddt_al, 4),
                "RMSD_A": round(rmsd, 2) if np.isfinite(rmsd) else None,
                "hepn_biology": score_hepn_active_site(pt, ca_q, ca_t, eq["hepn_sites"], et["hepn_sites"]),
            }
            if arm_name == "0p_polymer_null_lol_md1_aa14":
                pr_sc = lut_lol14.predict([sc])
                pr_ca = lut_cath_lol14.predict([sc])
                entry["SVA_SCOPe"] = {
                    "P_Fold": round(float(pr_sc["fold_p"][0]), 4),
                    "P_Fold_band": [round(float(pr_sc["fold_p_low"][0]), 4), round(float(pr_sc["fold_p_high"][0]), 4)],
                    "P_SFam": round(float(pr_sc["sfam_p"][0]), 4),
                    "P_SFam_band": [round(float(pr_sc["sfam_p_low"][0]), 4), round(float(pr_sc["sfam_p_high"][0]), 4)],
                }
                entry["SVA_CATH"] = {
                    "P_Fold": round(float(pr_ca["fold_p"][0]), 4),
                    "P_SFam": round(float(pr_ca["sfam_p"][0]), 4),
                }
            row["0p_and_lol"][arm_name] = entry

        return row

    evaluated_sets = {}
    set_summaries = {}
    for set_name, plist in focal_sets.items():
        rows_set = [eval_pair_complete(q, t) for q, t in plist]
        evaluated_sets[set_name] = rows_set
        n_p = len(rows_set)

        # Summarize Tier-0, Foldseek, and 0p/LoLAlign across this pair set
        t0_top1000 = sum(1 for r in rows_set if r["tier0_polymer_null"]["in_top1000"])
        t0_crc10_cos = sum(1 for r in rows_set if r["tier0_polymer_null"]["conformal_survives_Fold_alpha010_cos"])
        t0_crc10_z = sum(1 for r in rows_set if r["tier0_polymer_null"]["conformal_survives_Fold_alpha010_z"])
        t0_med_rank = float(np.median([r["tier0_polymer_null"]["rank_vs_decoys"] for r in rows_set]))

        fs_sum = {}
        for fsm in fs_results:
            surv = sum(1 for r in rows_set if r["foldseek"][fsm]["survived_prefilter"])
            det_001 = sum(1 for r in rows_set if r["foldseek"][fsm]["detected_stringent_E001"])
            det_10 = sum(1 for r in rows_set if r["foldseek"][fsm]["detected_default_E10"])
            top5 = sum(1 for r in rows_set if r["foldseek"][fsm]["decoy_FPs_above_in_11202_scope40"] < 5)
            top50 = sum(1 for r in rows_set if r["foldseek"][fsm]["decoy_FPs_above_in_11202_scope40"] < 50)
            med_fp = float(np.median([r["foldseek"][fsm]["decoy_FPs_above_in_11202_scope40"] for r in rows_set]))
            hepn_ex = sum(1 for r in rows_set if r["foldseek"][fsm]["hepn_biology"]["any_HEPN_exact"])
            hepn_w4 = sum(1 for r in rows_set if r["foldseek"][fsm]["hepn_biology"]["any_HEPN_within4"])
            hepn_both = sum(1 for r in rows_set if r["foldseek"][fsm]["hepn_biology"]["both_HEPN1_and_HEPN2_within4"])
            fs_sum[fsm] = {
                "n_pairs": n_p,
                "survived_fspref": f"{surv}/{n_p}",
                "detected_stringent_E_le_0.001": f"{det_001}/{n_p}",
                "detected_default_E_le_10": f"{det_10}/{n_p}",
                "rank_lt_5_FPs_in_11202_scope40": f"{top5}/{n_p}",
                "rank_lt_50_FPs_in_11202_scope40": f"{top50}/{n_p}",
                "median_decoy_FPs_above": med_fp,
                "any_HEPN_exact": f"{hepn_ex}/{n_p}",
                "any_HEPN_within4": f"{hepn_w4}/{n_p}",
                "both_HEPN1_HEPN2_within4": f"{hepn_both}/{n_p}",
            }

        zp_sum = {}
        all_0p_lol_names = [x[0] for x in sw_arms] + [x[0] for x in lol_arms]
        for anm in all_0p_lol_names:
            hepn_ex = sum(1 for r in rows_set if r["0p_and_lol"][anm]["hepn_biology"]["any_HEPN_exact"])
            hepn_w4 = sum(1 for r in rows_set if r["0p_and_lol"][anm]["hepn_biology"]["any_HEPN_within4"])
            hepn_both = sum(1 for r in rows_set if r["0p_and_lol"][anm]["hepn_biology"]["both_HEPN1_and_HEPN2_within4"])
            mean_tm = float(np.mean([r["0p_and_lol"][anm]["TM_induced_minL"] for r in rows_set]))
            cas_dists = [
                r["0p_and_lol"][anm]["hepn_biology"]["best_HEPN_mean_CA_dist_A"]
                for r in rows_set if r["0p_and_lol"][anm]["hepn_biology"]["best_HEPN_mean_CA_dist_A"] is not None
            ]
            d_entry = {
                "n_pairs": n_p,
                "mean_TM_induced": round(mean_tm, 4),
                "any_HEPN_exact": f"{hepn_ex}/{n_p}",
                "any_HEPN_within4": f"{hepn_w4}/{n_p}",
                "both_HEPN1_HEPN2_within4": f"{hepn_both}/{n_p}",
                "median_best_HEPN_CA_dist_A": round(float(np.median(cas_dists)), 2) if cas_dists else None,
            }
            if "decoy_FPs_above_in_11202_scope40" in rows_set[0]["0p_and_lol"][anm]:
                fps = [r["0p_and_lol"][anm]["decoy_FPs_above_in_11202_scope40"] for r in rows_set]
                d_entry["rank_0_FPs_top1_vs_11202_scope40"] = f"{sum(1 for x in fps if x == 0)}/{n_p}"
                d_entry["rank_lt_5_FPs_in_11202_scope40"] = f"{sum(1 for x in fps if x < 5)}/{n_p}"
                d_entry["rank_lt_50_FPs_in_11202_scope40"] = f"{sum(1 for x in fps if x < 50)}/{n_p}"
                d_entry["median_decoy_FPs_above"] = float(np.median(fps))
            if "SVA_SCOPe" in rows_set[0]["0p_and_lol"][anm]:
                pfolds = [r["0p_and_lol"][anm]["SVA_SCOPe"]["P_Fold"] for r in rows_set]
                psfams = [r["0p_and_lol"][anm]["SVA_SCOPe"]["P_SFam"] for r in rows_set]
                d_entry["mean_SVA_SCOPe_P_Fold"] = round(float(np.mean(pfolds)), 4)
                d_entry["median_SVA_SCOPe_P_Fold"] = round(float(np.median(pfolds)), 4)
                d_entry["pairs_P_Fold_ge_050"] = f"{sum(1 for x in pfolds if x >= 0.50)}/{n_p}"
                d_entry["mean_SVA_SCOPe_P_SFam"] = round(float(np.mean(psfams)), 4)
            zp_sum[anm] = d_entry

        set_summaries[set_name] = {
            "n_pairs": n_p,
            "tier0_polymer_null": {
                "in_top1000_of_11202_scope40": f"{t0_top1000}/{n_p}",
                "conformal_Fold_alpha010_cos": f"{t0_crc10_cos}/{n_p}",
                "conformal_Fold_alpha010_z": f"{t0_crc10_z}/{n_p}",
                "median_rank_in_11202_scope40": t0_med_rank,
            },
            "foldseek": fs_sum,
            "0p_and_lol": zp_sum,
        }

        print(f"\n=== [Eval 1 Summary] {set_name} (n={n_p}) ===", flush=True)
        print(f"  Tier-0: top1000={t0_top1000}/{n_p}, CRC(Fold@0.10 cos)={t0_crc10_cos}/{n_p}, CRC(z)={t0_crc10_z}/{n_p}, medRank={t0_med_rank:.1f}", flush=True)
        for fsm, v in fs_sum.items():
            print(f"  {fsm:34s}: fspref={v['survived_fspref']} E<=1e-3={v['detected_stringent_E_le_0.001']} E<=10={v['detected_default_E_le_10']} <5FP={v['rank_lt_5_FPs_in_11202_scope40']} medFP={v['median_decoy_FPs_above']:.1f} HEPN_w4={v['any_HEPN_within4']} both={v['both_HEPN1_HEPN2_within4']}", flush=True)
        for anm, v in zp_sum.items():
            fp_str = f"<5FP={v['rank_lt_5_FPs_in_11202_scope40']} medFP={v['median_decoy_FPs_above']:.1f}" if "median_decoy_FPs_above" in v else "n/a"
            pf_str = f"P(Fold)={v['mean_SVA_SCOPe_P_Fold']:.3f} (>=0.5:{v['pairs_P_Fold_ge_050']})" if "mean_SVA_SCOPe_P_Fold" in v else ""
            print(f"  {anm:34s}: {fp_str:24s} TM={v['mean_TM_induced']:.3f} HEPN_ex={v['any_HEPN_exact']} HEPN_w4={v['any_HEPN_within4']} both={v['both_HEPN1_HEPN2_within4']} medCA={v['median_best_HEPN_CA_dist_A']}A {pf_str}", flush=True)

    # Also highlight the flagship Yoon et al. Fig. 1B pair: Cas13an13 (AF-A0A7C5SD50) <-> LbuCas13a (5XWY & 5XWP), PbuCas13b (6DTD), FndCas13c, EsCas13d (6E9E)
    flagship_rows = [
        r for r in evaluated_sets["Cas13an_to_CanonicalCas13"]
        if r["query"] in ("Cas13an13_A0A7C5SD50", "Cas13an8_A0A951VEH7", "Cas13an2_A0A1L3JC97")
    ]
    print("\n=== Flagship Cas13an13 (AF-A0A7C5SD50, Fig. 1B) -> Canonical Cas13 ===", flush=True)
    for r in flagship_rows:
        if r["query"] != "Cas13an13_A0A7C5SD50":
            continue
        fs_d = r["foldseek"]["Stock_Foldseek_fspref_3Di_AA_einf"]
        fs_e = r["foldseek"]["Exhaustive_Foldseek_3Di_AA"]
        sw14 = r["0p_and_lol"]["0p_polymer_null_swrev3d_aa14"]
        lol14 = r["0p_and_lol"]["0p_polymer_null_lol_md1_aa14"]
        print(
            f"  vs {r['target']:22s} | T0_rank={r['tier0_polymer_null']['rank_vs_decoys']:4d} | "
            f"FS_fspref_einf: surv={fs_d['survived_prefilter']} E={fs_d['evalue_db11217']} FP={fs_d['decoy_FPs_above_in_11202_scope40']} | "
            f"FS_exh: E={fs_e['evalue_db11217']} FP={fs_e['decoy_FPs_above_in_11202_scope40']} HEPN_w4={fs_e['hepn_biology']['any_HEPN_within4']} | "
            f"0p_swrev3d: sc={sw14['score']:6.1f} FP={sw14['decoy_FPs_above_in_11202_scope40']:4d} P(Fold)={sw14['SVA_SCOPe']['P_Fold']:.3f} HEPN_w4={sw14['hepn_biology']['any_HEPN_within4']} ({sw14['hepn_biology']['best_HEPN_mean_CA_dist_A']}A) | "
            f"0p_lol_md1: sc={lol14['score']:.3f} P(Fold)={lol14['SVA_SCOPe']['P_Fold']:.3f} HEPN_w4={lol14['hepn_biology']['any_HEPN_within4']} ({lol14['hepn_biology']['best_HEPN_mean_CA_dist_A']}A)",
            flush=True
        )

    out = {
        "evaluation": "eval1_yoon_science_2024_cas13an_vs_canonical_cas13_and_defense_hepn",
        "paper_citation": {
            "authors": "Peter H. Yoon, Zeyuan Zhang, Kenneth J. Loi, Benjamin A. Adler, Arushi Lahiri, Kamakshi Vohra, Honglue Shi, Daniel Bellieny Rabelo, Marena Trinidad, Ron S. Boger, Muntathar J. Al-Shimary, Jennifer A. Doudna",
            "title": "Structure-guided discovery of ancestral CRISPR-Cas13 ribonucleases",
            "journal": "Science 385, 538-543 (2024)",
            "doi": "10.1126/science.adq0553",
            "pmid": 39024377,
            "pmcid": "PMC12165695",
            "experimental_cas13an_pdb_check": "RCSB sequence search (>=40% id, E<=0.01) across all 13 Cas13an orthologs (Table S3) returned 0 experimental depositions; Yoon et al. discovered and analyzed AlphaFold DB models (flagship AF-A0A7C5SD50 in Fig. 1B/D/S1A & Table S1, AF-A0A5M8P998 in Table S1/S2, AF-A0A951VEH7 Cas13an8 in Fig. 2D-F, AF-A0A1L3JC97 Cas13an2 in Figs. 3-4, AF-A0A2G2MTR3 Cas13an3 in Fig. S8, and AbiD/F AF-A0A3S5XYX8 in Fig. 1D-E).",
        },
        "csls": 0.0,
        "neural_weights": 0,
        "fitted_dataset_scalars": 0,
        "n_scope40_decoys": len(sc_names),
        "n_cas_hepn_structures": len(cas_entities),
        "foldseek_db_max_ca_diff_angstrom": round(max_ca_err, 5),
        "scope40_conformal_lambdas_zeroshot": {
            "Fold_alpha010_cos": round(lam_cos_10, 5),
            "Fold_alpha020_cos": round(lam_cos_20, 5),
            "Fold_alpha010_z": round(lam_z_10, 4),
            "Fold_alpha020_z": round(lam_z_20, 4),
        },
        "structures_provenance": struct_meta,
        "timings_seconds": timings,
        "total_seconds": round(time.monotonic() - t_start, 2),
        "set_summaries": set_summaries,
        "evaluated_sets": evaluated_sets,
    }
    receipt_p = CAS_DIR / "receipt_eval1_yoon2024_cas13an.json"
    receipt_p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"[Eval 1] Saved {receipt_p} in {out['total_seconds']:.2f}s", flush=True)
    return out


if __name__ == "__main__":
    run_eval1(threads=16)
