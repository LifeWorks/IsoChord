#!/usr/bin/env python3
"""Score dumps and live C++ checks for the Mondrian CQR refit (--bnb-cqr) on the MIT 3D score.

Env:
  ZEROP_CQR_DIR       work dir: data/ (dumps), live/ (live runs), models/ (from mondrian_cqr.py)
  ZEROP_CQR_BIN       sw_fast_0p_mmap (MIT build)
  ZEROP_CQR_TARGETS   dir with {scope,cath}_target_ca_reflect.* (ca_reflect mmap DBs)
  ZEROP_CQR_PROBES    dir with {scope,cath}_probe250_0p.* (live-check query DBs)
  ZEROP_CQR_ID        <YYYYMMDD>_<sha8> used in receipt names

usage: run_cqr.py dump <scope|cath> <threads>
       Writes data/<db>_probe1000_{pre3d,3d}.tsv: 1,000 queries x 1,000 Stage-1 candidates with
       the m-CQR recipe (int8, top-1000, --max-out 1000, 55*cos-20, --rev --comp-bias,
       --rescore3d, --aa-weight 1.4). Queries: data/scope_probe1000.qlist, data/cath_q1000.txt.
       run_cqr.py live <threads> <rounds>
       2 panels (SCOPe40/CATH S40 probe250) x 2 profiles (scalar, --vec3d) x K in {10, 50, 100}:
       unpruned vs --bnb-exact (byte parity) vs --bnb-cqr with the cross-database model
       (CATH model on SCOPe, SCOPe model on CATH), interleaved timing rounds, median wall.
"""
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

D = Path(os.environ["ZEROP_CQR_DIR"])
EXE = Path(os.environ["ZEROP_CQR_BIN"])
TARGETS = Path(os.environ["ZEROP_CQR_TARGETS"])
PROBES = Path(os.environ.get("ZEROP_CQR_PROBES", TARGETS))
RID = os.environ.get("ZEROP_CQR_ID", time.strftime("%Y%m%d") + "_nogit000")
COMMON = ["--cos-scale", "55.0", "--cos-shift", "-20.0", "--gap-open", "21.0", "--gap-extend", "2.1",
          "--csls", "0.0", "--aa-weight", "1.4", "--topk", "1000", "--rev", "--comp-bias", "--rescore3d"]
QLIST = {"scope": "scope_probe1000.qlist", "cath": "cath_q1000.txt"}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def write_json(path, obj):
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    tmp.replace(path)


def dump(db, threads):
    out3d, pre = D / "data" / f"{db}_probe1000_3d.tsv", D / "data" / f"{db}_probe1000_pre3d.tsv"
    timing = D / "data" / f"{db}_probe1000_timing.json"
    cmd = [str(EXE), "search", str(D / "data" / QLIST[db]), str(TARGETS / f"{db}_target_ca_reflect"), str(out3d),
           *COMMON, "--max-out", "1000", "--threads", str(threads), "--dump-pre3d", str(pre),
           "--timing-json", str(timing)]
    t0 = time.time()
    pr = subprocess.run(cmd, capture_output=True, text=True)
    rec = dict(db=db, command=cmd, returncode=pr.returncode, stderr_tail=pr.stderr[-2000:],
               wall_sec=round(time.time() - t0, 2), bin_sha256=sha256(EXE), host=os.uname().nodename,
               status="ok" if pr.returncode == 0 else "failed")
    if pr.returncode == 0:
        rec.update(timing=json.loads(timing.read_text()),
                   pre3d=dict(path=str(pre), sha256=sha256(pre), lines=sum(1 for _ in open(pre))),
                   out3d=dict(path=str(out3d), sha256=sha256(out3d), lines=sum(1 for _ in open(out3d))))
    write_json(D / "receipts" / f"cqr_dump_{db}_{RID}.json", rec)
    print(json.dumps({k: rec[k] for k in ("db", "returncode", "wall_sec", "status")}), flush=True)
    if pr.returncode:
        sys.exit(1)


def topk_map(p, k):
    res = {}
    with open(p) as f:
        for line in f:
            c = line.split("\t", 2)
            res.setdefault(c[0], []).append(c[1])
    return {q: v[:k] for q, v in res.items()}


def live(threads, rounds):
    out_dir = D / "live"
    out_dir.mkdir(parents=True, exist_ok=True)
    models = D / "models"
    panels = [("scope_probe250", PROBES / "scope_probe250_0p", TARGETS / "scope_target_ca_reflect",
               models / "cqr_mondrian_cath_a005.json"),
              ("cath_probe250", PROBES / "cath_probe250_0p", TARGETS / "cath_target_ca_reflect",
               models / "cqr_mondrian_scope_a005.json")]
    profiles = [("scalar", []), ("vec3d", ["--vec3d"])]
    modes = {"base": [], "exact": ["--bnb-exact"]}

    def run(qdb, tdb, out, tjson, k, extra):
        cmd = [str(EXE), "search", str(qdb), str(tdb), str(out), *COMMON, "--max-out", str(k),
               "--threads", str(threads), "--timing-json", str(tjson), *extra]
        t0 = time.perf_counter()
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        wall = time.perf_counter() - t0
        tj = json.loads(Path(tjson).read_text())
        return cmd, 1000.0 * wall / tj["n_queries"], tj

    for _, qdb, tdb, model in panels:          # warm the page cache once per panel
        run(qdb, tdb, out_dir / "warm.tsv", out_dir / "warm.json", 50, ["--bnb-exact"])
    rows = []
    for pname, qdb, tdb, model in panels:
        for prof, pflags in profiles:
            for k in (10, 50, 100):
                allm = dict(modes, cqr=["--bnb-cqr", str(model)])
                walls = {m: [] for m in allm}
                info = {}
                for r in range(rounds):
                    order = list(allm) if r % 2 == 0 else list(reversed(list(allm)))
                    for m in order:
                        stem = f"{pname}_{prof}_k{k}_{m}"
                        cmd, ms, tj = run(qdb, tdb, out_dir / f"{stem}.tsv", out_dir / f"{stem}.json", k,
                                          pflags + allm[m])
                        walls[m].append(ms)
                        sha = sha256(out_dir / f"{stem}.tsv")
                        if m in info and info[m]["sha256"] != sha:
                            raise RuntimeError(f"{stem}: output changed between rounds")
                        info[m] = dict(command=cmd, sha256=sha, timing=tj)
                base_top = topk_map(out_dir / f"{pname}_{prof}_k{k}_base.tsv", k)
                ex_top = topk_map(out_dir / f"{pname}_{prof}_k{k}_exact.tsv", k)
                cqr_top = topk_map(out_dir / f"{pname}_{prof}_k{k}_cqr.tsv", k)
                miss = [sum(t not in set(cqr_top.get(q, [])) for t in v) / len(v) for q, v in base_top.items() if v]
                med = {m: statistics.median(v) for m, v in walls.items()}
                row = dict(panel=pname, profile=prof, K=k, cross_model=model.name, model_sha256=sha256(model),
                           exact_bit_identical=info["exact"]["sha256"] == info["base"]["sha256"],
                           exact_topk_identical=ex_top == base_top,
                           n_queries=len(base_top),
                           base_ms_q=round(med["base"], 3), exact_ms_q=round(med["exact"], 3),
                           cqr_ms_q=round(med["cqr"], 3),
                           exact_speedup_wall=round(med["base"] / med["exact"], 3),
                           cqr_speedup_wall=round(med["base"] / med["cqr"], 3),
                           wall_ms_q_rounds={m: [round(x, 3) for x in v] for m, v in walls.items()},
                           base_3d_calls_q=round(info["base"]["timing"]["mean_3d_calls_per_query"], 2),
                           exact_3d_calls_q=round(info["exact"]["timing"]["mean_3d_calls_per_query"], 2),
                           cqr_3d_calls_q=round(info["cqr"]["timing"]["mean_3d_calls_per_query"], 2),
                           exact_skips_q=round(info["exact"]["timing"]["mean_bnb_3d_skips_per_query"], 2),
                           cqr_skips_q=round(info["cqr"]["timing"]["mean_bnb_3d_skips_per_query"], 2),
                           cqr_topk_miss_rate=round(sum(miss) / len(miss), 5),
                           cqr_queries_with_miss=int(sum(m > 0 for m in miss)),
                           rescore3d_mode=info["base"]["timing"].get("rescore3d_mode"),
                           sha256={m: info[m]["sha256"] for m in info},
                           commands={m: info[m]["command"] for m in info})
                rows.append(row)
                print(f"{pname} {prof} K={k} exact={row['exact_bit_identical']} "
                      f"ms/q base={row['base_ms_q']} exact={row['exact_ms_q']} cqr={row['cqr_ms_q']} "
                      f"miss={row['cqr_topk_miss_rate']}", flush=True)
                write_json(D / "receipts" / f"cqr_live_{RID}.json",
                           dict(status="running", host=os.uname().nodename, threads=threads, rounds=rounds,
                                bin_sha256=sha256(EXE), rows=rows))
    write_json(D / "receipts" / f"cqr_live_{RID}.json",
               dict(status="complete", host=os.uname().nodename, threads=threads, rounds=rounds,
                    bin_sha256=sha256(EXE), rows=rows))


if __name__ == "__main__":
    (D / "receipts").mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "dump":
        dump(sys.argv[2], int(sys.argv[3]))
    else:
        live(int(sys.argv[2]), int(sys.argv[3]))
