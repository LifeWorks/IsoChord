#!/usr/bin/env python3
"""End-to-end GPU Stage-3 rescoring verification for sw_fast_0p_gpu.

This is intentionally an integration script rather than a pytest unit test: it
compiles the CUDA binary, uses a real idle NVIDIA GPU, compares against the CPU
reference on SCOPe40, exercises synthetic coordinate degeneracies, checks raw
and zstd Mode-B CSR input, and runs the long-length AFDB smoke test.

Environment (no machine-specific defaults; data comes from the Zenodo deposit):
    CUDA_HOME            CUDA toolkit root containing bin/nvcc (default: /usr/local/cuda)
    ZEROP_CPU_REF        CPU reference binary (default: <repo>/bin/sw_fast_0p_mmap); the legacy parity
                         checks need a -DZEROP_WITH_TMALIGN=ON build. The GPU binary this script compiles
                         enables the legacy TM-align search (-DZEROP_WITH_TMALIGN=1); default MIT GPU
                         builds reject --rescore3d-legacy.
    ZEROP_SCOPE_DB       SCOPe40 0p mmap DB prefix (required for the SCOPe parity checks)
    ZEROP_SCOPE_IDS      SCOPe40 domain-id list, one per line (required for the SCOPe checks)
    ZEROP_AFDB_DB        long-length AFDB 0p mmap DB prefix (required unless --skip-afdb)
    ZEROP_MPNN_DATA      data root used by benchmarks/paper_repro/lib/t548_common.py (ROC5 check)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "cpp" / "sw_fast_0p_gpu.cu"
GPU_BIN = ROOT / "sw_fast_0p_gpu"
TC = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
CPU_BIN = Path(os.environ.get("ZEROP_CPU_REF", str(ROOT / "bin" / "sw_fast_0p_mmap")))
PAPER_REPRO_LIB = ROOT / "benchmarks" / "paper_repro" / "lib"


def _env_path(var: str):
    val = os.environ.get(var)
    return Path(val) if val else None


SCOPE_DB = _env_path("ZEROP_SCOPE_DB")
SCOPE_IDS = _env_path("ZEROP_SCOPE_IDS")
AFDB_DB = _env_path("ZEROP_AFDB_DB")


def run(cmd, *, cwd=ROOT, check=True, timeout=None):
    print("+", " ".join(map(str, cmd)), flush=True)
    t0 = time.time()
    p = subprocess.run(list(map(str, cmd)), cwd=cwd, text=True, capture_output=True, timeout=timeout)
    dt = time.time() - t0
    if p.stdout.strip():
        print(p.stdout[-4000:])
    if p.stderr.strip():
        print(p.stderr[-4000:], file=sys.stderr)
    print(f"  rc={p.returncode} time={dt:.2f}s", flush=True)
    if check and p.returncode != 0:
        raise RuntimeError(f"command failed rc={p.returncode}: {cmd}")
    return p


def compile_gpu(work: Path) -> dict:
    if not (TC / "bin" / "nvcc").exists():
        raise SystemExit(f"nvcc not found at {TC / 'bin' / 'nvcc'}; set CUDA_HOME to your CUDA toolkit root")
    log = work / "build_sm75.log"
    cmd = [
        # The paper-v1 legacy score is compiled only with ZEROP_WITH_TMALIGN (TM-align build); this
        # local integration binary enables it to compare against a TM-align CPU build.
        TC / "bin" / "nvcc", "-O3", "-std=c++17", "-arch=sm_75", "-DZEROP_WITH_TMALIGN=1",
        f"-I{TC / 'include'}", f"-L{TC / 'lib64'}", "-Xlinker", f"-rpath,{TC / 'lib64'}",
        "-Xcompiler", "-Wall", SRC, "-lcublas", "-o", GPU_BIN,
    ]
    p = subprocess.run(list(map(str, cmd)), text=True, capture_output=True)
    log.write_text(p.stdout + p.stderr)
    if p.returncode != 0:
        raise RuntimeError(f"sm_75 compile failed; see {log}\n{p.stderr[-4000:]}")
    warnings = [ln for ln in (p.stdout + p.stderr).splitlines() if "warning" in ln.lower()]
    ptxlog = work / "build_sm90_ptx.log"
    ptx = work / "sw_fast_0p_gpu_sm90.ptx"
    cmd90 = [TC / "bin" / "nvcc", "-O3", "-std=c++17", "-arch=sm_90", "-DZEROP_WITH_TMALIGN=1", "-ptx", f"-I{TC / 'include'}", SRC, "-o", ptx]
    p90 = subprocess.run(list(map(str, cmd90)), text=True, capture_output=True)
    ptxlog.write_text(p90.stdout + p90.stderr)
    if p90.returncode != 0:
        raise RuntimeError(f"sm_90 PTX compile failed; see {ptxlog}\n{p90.stderr[-4000:]}")
    warnings90 = [ln for ln in (p90.stdout + p90.stderr).splitlines() if "warning" in ln.lower()]
    return {"sm75_rc": p.returncode, "sm75_warnings": warnings, "sm90_ptx_rc": p90.returncode, "sm90_warnings": warnings90, "ptx_bytes": ptx.stat().st_size}


def idle_gpu() -> int:
    try:
        p = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                           text=True, capture_output=True, check=True)
    except Exception as e:
        raise RuntimeError(f"nvidia-smi is unavailable; cannot run GPU verification: {e}")
    rows = []
    for ln in p.stdout.splitlines():
        parts = [x.strip() for x in ln.split(",")]
        if len(parts) >= 3:
            rows.append((int(parts[0]), int(parts[1]), int(parts[2])))
    cands = [(mem, util, idx) for idx, mem, util in rows if mem < 2048 and util < 25]
    if cands:
        cands.sort()
        return cands[0][2]
    raise RuntimeError(f"no idle GPU (<2048 MiB, <25% util) found in nvidia-smi rows: {rows}")


def read_tsv(path: Path):
    rows = []
    for ln in path.read_text().splitlines():
        if not ln.strip():
            continue
        c = ln.split("\t")
        if len(c) >= 5:
            rows.append((c[0], c[1], float(c[2]), float(c[3]), float(c[4])))
        elif len(c) >= 3:
            rows.append((c[0], c[1], float(c[2]), math.nan, math.nan))
    return rows


def pearson(x, y):
    x = np.asarray(x, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    if len(x) < 2 or np.all(x == x[0]) or np.all(y == y[0]):
        return math.nan
    return float(np.corrcoef(x, y)[0, 1])


def compare_rows(cpu_rows, gpu_rows):
    c = {(q, t): (s, l, m) for q, t, s, l, m in cpu_rows}
    g = {(q, t): (s, l, m) for q, t, s, l, m in gpu_rows}
    keys = sorted(set(c) & set(g))
    dl = np.array([abs(c[k][1] - g[k][1]) for k in keys], dtype=np.float64)
    dm = np.array([abs(c[k][2] - g[k][2]) for k in keys], dtype=np.float64)
    ds = np.array([abs(c[k][0] - g[k][0]) for k in keys], dtype=np.float64)
    sc = [c[k][0] for k in keys]; sg = [g[k][0] for k in keys]
    def top_order(rows):
        out = {}
        for q, t, s, l, m in rows:
            out.setdefault(q, []).append(t)
        return out
    co, go = top_order(cpu_rows), top_order(gpu_rows)
    overlaps = []
    exact10 = 0; nq = 0
    for q in sorted(set(co) & set(go)):
        a = co[q][:10]; b = go[q][:10]
        if a and b:
            nq += 1
            exact10 += int(a == b)
            overlaps.append(len(set(a) & set(b)) / max(1, len(set(a) | set(b))))
    return {
        "shared_pairs": len(keys), "cpu_only": len(set(c) - set(g)), "gpu_only": len(set(g) - set(c)),
        "lddt_mae": float(dl.mean()) if len(dl) else math.nan, "lddt_max": float(dl.max()) if len(dl) else math.nan,
        "tm_mae": float(dm.mean()) if len(dm) else math.nan, "tm_max": float(dm.max()) if len(dm) else math.nan,
        "score_mae": float(ds.mean()) if len(ds) else math.nan, "score_max": float(ds.max()) if len(ds) else math.nan,
        "score_pearson": pearson(sc, sg),
        "top10_jaccard_mean": float(np.mean(overlaps)) if overlaps else math.nan,
        "top10_ordered_exact_frac": exact10 / max(1, nq),
    }


def load_scope_evalset():
    sys.path.insert(0, str(PAPER_REPRO_LIB))
    import t548_common as T548  # noqa: PLC0415
    return T548.EvalSet("scope")


def roc5_from_rows(rows, es):
    byq = {}
    for q, t, s, l, m in rows:
        byq.setdefault(q, []).append(t)
    vals = []
    gal = list(es.gi)
    for q, targets in sorted(byq.items()):
        if q not in es.di:
            continue
        qix = es.di[q]
        seen = set()
        order = []
        for t in targets:
            if t in es.di:
                ix = es.di[t]
                if ix != qix and ix not in seen and es.alignable[ix]:
                    seen.add(ix); order.append(ix)
        for ix in gal:
            if ix != qix and ix not in seen:
                order.append(ix)
        o = np.asarray(order, dtype=np.int64)
        qf, qs, qd = es.fam_arr[qix], es.sfam_arr[qix], es.fold_arr[qix]
        is_f = es.fam_arr[o] == qf
        is_s = (es.sfam_arr[o] == qs) & ~is_f
        is_d = (es.fold_arr[o] == qd) & (es.sfam_arr[o] != qs)
        negs = np.flatnonzero(es.fold_arr[o] != qd)
        row = []
        for mask in (is_f, is_s, is_d):
            n_tot = int(mask.sum())
            if n_tot <= 0:
                row.append(math.nan); continue
            cs = np.cumsum(mask)
            fp = negs[:5]
            s_tp = float(cs[fp].sum()) + (5 - len(fp)) * float(cs[-1])
            row.append(s_tp / (5 * n_tot))
        vals.append(row)
    arr = np.asarray(vals, dtype=np.float64)
    return np.nanmean(arr, axis=0), len(vals)


def cpu_legacy_flag() -> str:
    """CPU flag for the paper-v1 TM-align score: new binaries need --rescore3d-legacy, old ones use --rescore3d."""
    p = subprocess.run([str(CPU_BIN), "--has-rescore3d"], text=True, capture_output=True)
    return "--rescore3d-legacy" if p.returncode == 0 and p.stdout.strip() == "1" else "--rescore3d"


def write_qlist(path: Path, names):
    path.write_text("\n".join(names) + "\n")


def scope_parity(work: Path, gpu: int, nquery: int):
    ids = [x.strip() for x in SCOPE_IDS.read_text().splitlines() if x.strip()]
    q64 = ids[:nquery]
    qlist = work / "scope_q64.txt"; write_qlist(qlist, q64)
    # Legacy (paper-v1 TM-align) score on both sides; MIT TM_ms x lrLDDT parity is in test_stage3_irls2_lrlddt.py.
    common = ["--topk", "1000", "--max-out", "1000", "--cos-scale", "55", "--cos-shift", "-20", "--aa-weight", "1.4", "--rev", "--comp-bias"]
    cpu3d, gpu3d = [*common, cpu_legacy_flag()], [*common, "--rescore3d-legacy"]
    outs = {}
    cmds = {
        "cpu_vec_fast": [CPU_BIN, "search", qlist, SCOPE_DB, work / "cpu_vec_fast.tsv", *cpu3d, "--vec3d", "--tm-fast1"],
        "cpu_stock_fast": [CPU_BIN, "search", qlist, SCOPE_DB, work / "cpu_stock_fast.tsv", *cpu3d, "--tm-fast1"],
        "cpu_vec_full": [CPU_BIN, "search", qlist, SCOPE_DB, work / "cpu_vec_full.tsv", *cpu3d, "--vec3d"],
        "gpu_fast": [GPU_BIN, "search", qlist, SCOPE_DB, work / "gpu_fast.tsv", *gpu3d, "--tm-fast1", "--exact-stage1", "--gpu", str(gpu)],
        "gpu_full": [GPU_BIN, "search", qlist, SCOPE_DB, work / "gpu_full.tsv", *gpu3d, "--exact-stage1", "--gpu", str(gpu)],
    }
    for name, cmd in cmds.items():
        run(cmd, timeout=7200)
        outs[name] = read_tsv(Path(cmd[4]))
    metrics = {
        "gpu_fast_vs_cpu_vec_fast": compare_rows(outs["cpu_vec_fast"], outs["gpu_fast"]),
        "gpu_fast_vs_cpu_stock_fast": compare_rows(outs["cpu_stock_fast"], outs["gpu_fast"]),
        "gpu_full_vs_cpu_vec_full": compare_rows(outs["cpu_vec_full"], outs["gpu_full"]),
    }
    try:
        es = load_scope_evalset()
        cpu_roc, nqc = roc5_from_rows(outs["cpu_vec_fast"], es)
        gpu_roc, nqg = roc5_from_rows(outs["gpu_fast"], es)
        metrics["roc5"] = {
            "queries_cpu": nqc, "queries_gpu": nqg,
            "cpu_vec_fast_family_sfam_fold": [float(x) for x in cpu_roc],
            "gpu_fast_family_sfam_fold": [float(x) for x in gpu_roc],
            "abs_delta_family_sfam_fold": [float(abs(a - b)) for a, b in zip(cpu_roc, gpu_roc)],
            "max_abs_delta": float(np.max(np.abs(cpu_roc - gpu_roc))),
        }
    except Exception as e:
        metrics["roc5_error"] = repr(e)
    return metrics


def write_coords_bin(path: Path, doms):
    with open(path, "wb") as f:
        f.write(struct.pack("<i", len(doms)))
        for d in doms:
            name = d["name"].encode()
            ca = np.asarray(d["ca"], dtype=np.float32)
            L = len(ca)
            f.write(struct.pack("<i", len(name))); f.write(name); f.write(struct.pack("<i", L))
            f.write(np.ascontiguousarray(ca[:, 0]).tobytes())
            f.write(np.ascontiguousarray(ca[:, 1]).tobytes())
            f.write(np.ascontiguousarray(ca[:, 2]).tobytes())
            aa = d["aa"].encode()[:L].ljust(L, b"A")
            f.write(aa)
            f.write(b"A" * L)


def make_synthetic_db(work: Path):
    rng = np.random.default_rng(19)
    def chiral(n):
        t = np.arange(n, dtype=np.float32)
        x = np.cumsum(np.cos(t * 0.71) + 0.31 * np.sin(t * 0.17))
        y = np.cumsum(np.sin(t * 0.53) + 0.27 * np.cos(t * 0.29))
        z = 1.35 * t + 2.0 * np.sin(t * 0.11)
        ca = np.stack([x, y, z], axis=1).astype(np.float32)
        ca -= ca.mean(axis=0, keepdims=True)
        return ca
    def feat_for(L, zero=False):
        if zero:
            return np.zeros((L, 55), dtype=np.float32)
        i = np.arange(L, dtype=np.float32)[:, None]
        k = np.arange(55, dtype=np.float32)[None, :]
        X = np.sin((i + 1.0) * (k + 3.0) * 0.173) + 0.35 * np.cos((i + 2.0) * (k + 5.0) * 0.071)
        X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-6)
        return X.astype(np.float32)
    aas = "ACDEFGHIKLMNPQRSTVWY"
    def aa_for(L):
        return "".join(aas[(i * 7 + 3) % 20] for i in range(L))
    ca_q = chiral(60)
    ca_m = ca_q.copy(); ca_m[:, 2] *= -1.0
    ca_shift = ca_q + np.array([10000.0, -10000.0, 10000.0], dtype=np.float32)
    lin = np.stack([np.arange(40) * 3.8, np.zeros(40), np.zeros(40)], axis=1).astype(np.float32)
    zca = np.zeros((24, 3), dtype=np.float32)
    dup = np.repeat(chiral(15), 2, axis=0).astype(np.float32)
    longca = chiral(2699)
    specs = [
        ("q", ca_q), ("mirror", ca_m), ("shifted10k", ca_shift), ("len1", ca_q[:1]), ("len2", ca_q[:2]), ("len3", ca_q[:3]),
        ("collinear", lin), ("allzero", zca), ("duplicate", dup), ("zerofeat", chiral(24)), ("long2699", longca),
    ]
    doms = []
    feats = []
    tier0 = []
    for name, ca in specs:
        L = len(ca)
        doms.append({"name": name, "ca": ca, "aa": aa_for(L)})
        feats.append(feat_for(L, zero=(name == "zerofeat")))
        v = np.sin(np.arange(512, dtype=np.float32) * (len(name) + 1.0) * 0.01)
        v /= np.linalg.norm(v)
        tier0.append(v.astype(np.float32))
    raw = work / "synth"
    write_coords_bin(raw.with_suffix(".coords.bin"), doms)
    np.concatenate(feats).astype("<f4").tofile(raw.with_suffix(".feat.bin"))
    np.stack(tier0).astype("<f4").tofile(raw.with_suffix(".tier0.bin"))
    out = raw.with_suffix(".db")
    run([CPU_BIN, "createdb", raw.with_suffix(".coords.bin"), raw.with_suffix(".feat.bin"), raw.with_suffix(".tier0.bin"), out], timeout=120)
    return out


def synthetic_tests(work: Path, gpu: int, mode3d=("--rescore3d-legacy", "--tm-fast1")):
    db = make_synthetic_db(work)
    out = work / f"synthetic{mode3d[0]}.tsv"
    run([GPU_BIN, "search", db, db, out, "--dense", "--rev", *mode3d, "--no-exclude-self", "--max-out", "0", "--batch-q", "4", "--gpu", str(gpu)], timeout=3600)
    rows = read_tsv(out)
    finite = all(math.isfinite(s) and math.isfinite(l) and math.isfinite(m) for q, t, s, l, m in rows)
    mp = {(q, t): (s, l, m) for q, t, s, l, m in rows}
    def get(t):
        return mp.get(("q", t), (math.nan, math.nan, math.nan))
    mirror = get("mirror")
    self_q = get("q")
    shifted = get("shifted10k")
    res = {
        "rows": len(rows), "all_finite": finite,
        "self_score_lddt_tm": list(self_q),
        "shifted10k_score_lddt_tm": list(shifted),
        "shifted10k_invariant": (abs(shifted[1] - self_q[1]) < 1e-5 and abs(shifted[2] - self_q[2]) < 1e-4),
        "mirror_score_lddt_tm": list(mirror), "mirror_tm_lt_1": bool(mirror[2] < 0.999),
        "len1_score_lddt_tm": list(get("len1")), "len2_score_lddt_tm": list(get("len2")), "len3_score_lddt_tm": list(get("len3")),
        "zerofeat_score_lddt_tm": list(get("zerofeat")),
        "long2699_rows": sum(1 for q, t, s, l, m in rows if q == "long2699" or t == "long2699"),
    }
    len1 = get("len1"); len2 = get("len2"); len3 = get("len3")
    # Exact reference semantics: K=1 has no LDDT/TM contribution; K=2 has TM=0
    # (although its single residue pair may contribute to LDDT); K=3 is finite.
    res["tiny_exact_zero"] = (tuple(abs(x) < 1e-30 for x in len1) == (True, True, True) and
                              abs(len2[0]) < 1e-30 and abs(len2[2]) < 1e-30 and math.isfinite(len2[1]))
    res["tiny_k3_finite"] = all(math.isfinite(x) for x in len3)
    res["nonpositive_exact_zero"] = tuple(abs(x) < 1e-30 for x in get("zerofeat")) == (True, True, True)
    res["degenerate_finite"] = all(math.isfinite(x) for t in ("collinear", "allzero", "duplicate") for x in get(t))
    res["long_present_finite"] = any((q == "long2699" or t == "long2699") and math.isfinite(s) and math.isfinite(l) and math.isfinite(m) for q, t, s, l, m in rows)
    return res


def read_csr(prefix: Path, modeb=False):
    q = np.fromfile(str(prefix) + ".qids.u32", dtype="<u4")
    o = np.fromfile(str(prefix) + ".offsets.u64", dtype="<u8")
    t = np.fromfile(str(prefix) + ".tids.u32", dtype="<u4")
    sf = ".scores3d.f32" if modeb else ".scores.f32"
    s = np.fromfile(str(prefix) + sf, dtype="<f4")
    l = np.fromfile(str(prefix) + ".lddt.f32", dtype="<f4")
    m = np.fromfile(str(prefix) + ".tm.f32", dtype="<f4")
    return q, o, t, s, l, m


def modeb_tests(work: Path, gpu: int):
    ids = [x.strip() for x in SCOPE_IDS.read_text().splitlines() if x.strip()]
    qlist = work / "modeb_q4.txt"; write_qlist(qlist, ids[:4])
    inp = work / "modeb_input"
    run([GPU_BIN, "search", qlist, SCOPE_DB, "none", "--out-bin", inp, "--topk", "500", "--max-out", "0", "--rev", "--cos-scale", "55", "--cos-shift", "-20", "--aa-weight", "1.4", "--gpu", str(gpu)], timeout=3600)
    ma = work / "modea.tsv"
    run([GPU_BIN, "search", qlist, SCOPE_DB, ma, "--topk", "500", "--max-out", "0", "--rev", "--rescore3d-legacy", "--tm-fast1", "--cos-scale", "55", "--cos-shift", "-20", "--aa-weight", "1.4", "--gpu", str(gpu)], timeout=3600)
    out_raw = work / "modeb_raw"
    mbtsv = work / "modeb_raw.tsv"
    common = [GPU_BIN, "rescore3d", SCOPE_DB, SCOPE_DB, inp, out_raw, "--top-k", "500", "--max-out", "0", "--legacy", "--tm-fast1", "--cos-scale", "55", "--cos-shift", "-20", "--aa-weight", "1.4", "--gpu", str(gpu), "--out-tsv", mbtsv]
    run(common, timeout=3600)
    # Zstd input: keep compressed siblings and move the raw edge arrays away so the reader must use .zst.
    zin = work / "modeb_zinput"
    for ext in (".csr.json", ".qids.u32", ".offsets.u64"):
        shutil.copyfile(str(inp) + ext, str(zin) + ext)
    for ext in (".tids.u32", ".scores.f32"):
        raw = str(inp) + ext
        run(["zstd", "-q", "-f", "-o", str(zin) + ext + ".zst", raw], timeout=120)
    out_z = work / "modeb_z"
    run([GPU_BIN, "rescore3d", SCOPE_DB, SCOPE_DB, zin, out_z, "--top-k", "500", "--max-out", "0", "--legacy", "--tm-fast1", "--cos-scale", "55", "--cos-shift", "-20", "--aa-weight", "1.4", "--gpu", str(gpu)], timeout=3600)
    a_rows = read_tsv(ma); b_rows = read_tsv(mbtsv)
    row_exact = a_rows == b_rows
    ar = read_csr(out_raw, True); az = read_csr(out_z, True)
    arrays_equal = all(np.array_equal(x, y) for x, y in zip(ar, az))
    manifest = json.loads(Path(str(out_raw) + ".csr3d.json").read_text())
    mz = json.loads(Path(str(out_z) + ".csr3d.json").read_text())
    ok_manifest = (manifest.get("format") == "0p_csr3d_f32_v1" and manifest.get("complete") is True and manifest.get("endian") == "little" and
                   mz.get("format") == "0p_csr3d_f32_v1" and mz.get("complete") is True)
    return {"modea_modeb_tsv_exact": row_exact, "modeb_raw_arrays": [int(x.size) for x in ar], "raw_zstd_arrays_exact": arrays_equal, "manifest_ok": ok_manifest, "modea_rows": len(a_rows), "modeb_rows": len(b_rows)}


def afdb_long_test(work: Path, gpu: int):
    meta = Path(str(AFDB_DB) + ".meta")
    if not meta.exists():
        return {"skipped": "AFDB meta missing"}
    header = struct.Struct("<8sIIIIQIIQQQ")
    rec = struct.Struct("<QIHHIIII")
    data = meta.read_bytes()
    magic, n_doms, _, dim, _, total_res, _, hash_cap, _, _, _ = header.unpack_from(data)
    best_i = -1; best_l = -1
    names_start = header.size + n_doms * rec.size + hash_cap * 8
    best_name = None
    for i in range(n_doms):
        row, name_off, name_len, L, *_ = rec.unpack_from(data, header.size + i * rec.size)
        if L > best_l:
            best_l = L; best_i = i
            st = names_start + name_off
            best_name = data[st:st + name_len].decode()
    qlist = work / "afdb_long_q.txt"; write_qlist(qlist, [best_name])
    out = work / "afdb_long.tsv"
    run([GPU_BIN, "search", qlist, AFDB_DB, out, "--topk", "1", "--max-out", "1", "--rev", "--rescore3d-legacy", "--tm-fast1", "--no-exclude-self", "--gpu", str(gpu)], timeout=7200)
    rows = read_tsv(out)
    finite = bool(rows) and all(math.isfinite(x) for r in rows for x in r[2:5])
    return {"longest_name": best_name, "longest_len": best_l, "rows": len(rows), "finite": finite, "first_row": rows[0] if rows else None}


def regression_tests(work: Path):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src") + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.setdefault("ZEROP_BIN", str(ROOT / "bin"))
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_cli_flags.py", "tests/test_cli_search_opts.py"], cwd=ROOT, text=True, capture_output=True, env=env, timeout=600)
    return {"rc": p.returncode, "tail": (p.stdout + p.stderr)[-2000:]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", type=Path, default=None)
    ap.add_argument("--compile-only", action="store_true")
    ap.add_argument("--skip-afdb", action="store_true")
    ap.add_argument("--skip-regression", action="store_true")
    ap.add_argument("--queries", type=int, default=64)
    ap.add_argument("--gpu", type=int, default=None)
    args = ap.parse_args()
    if args.workdir:
        work = args.workdir; work.mkdir(parents=True, exist_ok=True)
    else:
        work = Path(tempfile.mkdtemp(prefix="rescore3d_verify_"))
    print(f"workdir={work}")
    result = {"workdir": str(work)}
    result["compile"] = compile_gpu(work)
    print(json.dumps({"compile": result["compile"]}, indent=2))
    if args.compile_only:
        print(json.dumps(result, indent=2, default=str)); return 0
    missing = [v for v, x in (("ZEROP_SCOPE_DB", SCOPE_DB), ("ZEROP_SCOPE_IDS", SCOPE_IDS)) if x is None]
    if not args.skip_afdb and AFDB_DB is None:
        missing.append("ZEROP_AFDB_DB")
    if missing:
        raise SystemExit(f"set {', '.join(missing)} (see the module docstring); there is no default data location")
    gpu = args.gpu if args.gpu is not None else idle_gpu()
    result["gpu"] = gpu
    result["scope_parity"] = scope_parity(work, gpu, args.queries)
    print(json.dumps({"scope_parity": result["scope_parity"]}, indent=2))
    result["synthetic"] = synthetic_tests(work, gpu)
    print(json.dumps({"synthetic": result["synthetic"]}, indent=2))
    result["synthetic_mit"] = synthetic_tests(work, gpu, ("--rescore3d",))
    print(json.dumps({"synthetic_mit": result["synthetic_mit"]}, indent=2))
    result["modeb"] = modeb_tests(work, gpu)
    print(json.dumps({"modeb": result["modeb"]}, indent=2))
    if not args.skip_afdb:
        result["afdb_long"] = afdb_long_test(work, gpu)
        print(json.dumps({"afdb_long": result["afdb_long"]}, indent=2))
    if not args.skip_regression:
        result["regression"] = regression_tests(work)
        print(json.dumps({"regression": result["regression"]}, indent=2))
    outjson = work / "rescore3d_verification.json"
    outjson.write_text(json.dumps(result, indent=2, default=str))
    print(f"wrote {outjson}")

    failures = []
    c = result["compile"]
    if c["sm75_warnings"] or c["sm90_warnings"]: failures.append("compile warnings")
    sp = result["scope_parity"]
    m_stock = sp["gpu_fast_vs_cpu_stock_fast"]
    m_vec = sp["gpu_fast_vs_cpu_vec_fast"]
    if not (m_stock["lddt_mae"] <= 1e-6 and m_stock["lddt_max"] <= 1e-5): failures.append("LDDT stock parity")
    if not (m_vec["lddt_mae"] <= 1e-6 and m_vec["lddt_max"] <= 5e-4): failures.append("LDDT vec parity")
    if not (m_vec["tm_mae"] <= 5e-4): failures.append("TM MAE parity")
    if "roc5" in sp and not (sp["roc5"]["max_abs_delta"] <= 0.001): failures.append("ROC5 delta")
    for sk in ("synthetic", "synthetic_mit"):
        sy = result[sk]
        for key in ("all_finite", "shifted10k_invariant", "mirror_tm_lt_1", "tiny_exact_zero", "tiny_k3_finite", "nonpositive_exact_zero", "degenerate_finite", "long_present_finite"):
            if not sy.get(key): failures.append(f"{sk} {key}")
    mb = result["modeb"]
    for key in ("modea_modeb_tsv_exact", "raw_zstd_arrays_exact", "manifest_ok"):
        if not mb.get(key): failures.append(f"modeb {key}")
    if "afdb_long" in result and not result["afdb_long"].get("finite"): failures.append("AFDB long")
    if "regression" in result and result["regression"]["rc"] != 0: failures.append("1D regression pytest")
    if failures:
        print("FAILURES: " + ", ".join(failures))
        return 1
    print("ALL RESCORE3D VERIFICATION CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
