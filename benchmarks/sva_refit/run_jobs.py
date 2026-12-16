#!/usr/bin/env python3
"""Score generation for the MIT --rescore3d SVA refit (now sw*sqrt(TM_ms*lrLDDT)).

Env: ZEROP_PANEL_ROOT, ZEROP_SVA_REFIT_DIR. Needs bin/ (MIT build) and build_tm/bin/ (TM build);
ZEROP_SVA_BIN_MIT / ZEROP_SVA_BIN_TM override the binaries. ZEROP_SVA_REFIT_ID
(<YYYYMMDD>_<sha8>) names the receipts (default: today + git HEAD).
Inputs in $ZEROP_SVA_REFIT_DIR/cands/: {scope_q1000,cath}_matched_kq_cands.tsv (m20 candidate
lists), scope_heldout10203_queries.txt, cath_unseen6146_queries.txt (see make_query_lists.py).

Calibration runs copy the shipped m20 recipe exactly (fp32 features, matched-k_q candidate
TSVs, --max-out 0, 55*cos-20). Only the binary/3D score changes. Held-out runs use the default
search path (int8, Stage-1 top-1000). Each run writes its JSON receipt immediately.

usage: run_jobs.py <worker_index> <n_workers> <threads>   (workers share an atomic mkdir queue)
       run_jobs.py tag <tag> <threads>                    (one run, e.g. one Slurm job per run)
"""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

S = Path(os.environ["ZEROP_SVA_REFIT_DIR"])        # scratch: cands/ scores/ receipts/ logs/ timing/
W = Path(__file__).resolve().parents[2]
BASE = Path(os.environ["ZEROP_PANEL_ROOT"]) / "v2_ca_reflect"   # ca_reflect mmap DBs + fp32 features
BIN_MIT = Path(os.environ.get("ZEROP_SVA_BIN_MIT", W / "bin" / "sw_fast_0p_mmap"))
BIN_TM = Path(os.environ.get("ZEROP_SVA_BIN_TM", W / "build_tm" / "bin" / "sw_fast_0p_mmap"))
COMMON = ["--cos-scale", "55.0", "--cos-shift", "-20.0", "--gap-open", "21.0", "--gap-extend", "2.1",
          "--csls", "0.0", "--rev", "--comp-bias"]
if os.environ.get("ZEROP_SVA_REFIT_ID"):
    DATE, SHA8 = os.environ["ZEROP_SVA_REFIT_ID"].split("_")
else:
    DATE = time.strftime("%Y%m%d")
    SHA8 = subprocess.run(["git", "-C", str(W), "rev-parse", "HEAD"], capture_output=True, text=True).stdout[:8]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def specs():
    out = []
    # Held-out legacy runs are the slowest; list them first so they start early.
    for split, bench, ql in (("heldout", "scope", "scope_heldout10203_queries.txt"),
                             ("heldout", "cath", "cath_unseen6146_queries.txt")):
        for aa_tag, aa in (("aa14", "1.4"), ("aa00", "0.0")):
            for mode in ("legacy", "mit", "mitvec"):
                out.append(dict(split=split, bench=bench, aa_tag=aa_tag, aa=aa, mode=mode,
                                q_input=str(S / "cands" / ql),
                                args=["--topk", "1000", "--max-out", "1000", "--prec", "int8"]))
    for bench, cands in (("scope_q1000", "scope_q1000_matched_kq_cands.tsv"), ("cath", "cath_matched_kq_cands.tsv")):
        db_b = "scope" if bench.startswith("scope") else "cath"
        for aa_tag, aa in (("aa14", "1.4"), ("aa00", "0.0")):
            for mode in ("mit", "mitvec"):
                out.append(dict(split="cal", bench=bench, aa_tag=aa_tag, aa=aa, mode=mode,
                                q_input="candidate_tsv_mode",
                                args=["--cands-tsv", str(S / "cands" / cands), "--prec", "fp32",
                                      "--feat-f32", str(BASE / f"feat_{db_b}_ca_reflect.bin"), "--max-out", "0"]))
    for sp in out:
        db_b = "scope" if sp["bench"].startswith("scope") else "cath"
        sp["db"] = str(BASE / f"{db_b}_target_ca_reflect")
        sp["tag"] = f"{sp['split']}_{sp['bench']}_{sp['mode']}_{sp['aa_tag']}"
        sp["bin"] = str(BIN_TM if sp["mode"] == "legacy" else BIN_MIT)
        sp["flags3d"] = {"legacy": ["--rescore3d-legacy"], "mit": ["--rescore3d"],
                         "mitvec": ["--rescore3d", "--vec3d"]}[sp["mode"]]
    return out


def run(sp, threads):
    tag = sp["tag"]
    out = S / "scores" / f"{tag}.tsv"
    rec_p = S / "receipts" / f"score_{tag}_{DATE}_{SHA8}.json"
    if rec_p.exists() and json.loads(rec_p.read_text()).get("status") == "ok" and out.exists():
        print(f"[skip] {tag}", flush=True)
        return
    timing = S / "timing" / f"{tag}.json"
    cmd = [sp["bin"], "search", sp["q_input"], sp["db"], str(out), "--threads", str(threads),
           "--timing-json", str(timing), "--aa-weight", sp["aa"]] + sp["args"] + COMMON + sp["flags3d"]
    t0 = time.time()
    with open(S / "logs" / f"{tag}.out", "w") as fo, open(S / "logs" / f"{tag}.err", "w") as fe:
        pr = subprocess.run(cmd, stdout=fo, stderr=fe)
    rec = dict(sp, command=cmd, threads=threads, returncode=pr.returncode, wall_sec=round(time.time() - t0, 2),
               bin_sha256=sha256(sp["bin"]), code_commit=SHA8, host=os.uname().nodename)
    if timing.exists():
        rec["timing"] = json.loads(timing.read_text())
    if out.exists():
        rec["out_sha256"] = sha256(out)
        rec["out_lines"] = sum(1 for _ in open(out))
    rec["status"] = "ok" if pr.returncode == 0 else "failed"
    rec_p.write_text(json.dumps(rec, indent=2) + "\n")
    print(f"[done] {tag} rc={pr.returncode} wall={rec['wall_sec']}s lines={rec.get('out_lines')}", flush=True)


def main():
    threads = int(sys.argv[3])
    for d in ("scores", "receipts", "logs", "timing"):
        (S / d).mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "tag":
        run({sp["tag"]: sp for sp in specs()}[sys.argv[2]], threads)
        return
    (S / "claims").mkdir(exist_ok=True)
    for sp in specs():
        try:
            os.mkdir(S / "claims" / sp["tag"])      # atomic claim; workers share one queue
        except FileExistsError:
            continue
        run(sp, threads)


if __name__ == "__main__":
    main()
