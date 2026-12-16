"""Mandatory verification gates for the fused GPU --stage1-mode diag path.

The runtime gates use a native build for the visible CUDA device and skip
with the driver or device error when CUDA is unavailable.
"""
from __future__ import annotations

import ctypes
import json
import os
import re
import shutil
import socket
import struct
import subprocess
import sys
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

def _cuda_toolchain() -> Path:
    """CUDA toolkit root: $ZEROP_CUDA_TOOLCHAIN, $CUDA_HOME, $CUDA_PATH, nvcc on PATH, /usr/local/cuda."""
    for var in ("ZEROP_CUDA_TOOLCHAIN", "CUDA_HOME", "CUDA_PATH"):
        if os.environ.get(var):
            return Path(os.environ[var])
    nvcc = shutil.which("nvcc")
    return Path(nvcc).resolve().parents[1] if nvcc else Path("/usr/local/cuda")


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "cpp" / "sw_fast_0p_gpu.cu"
BUILD = Path(os.environ.get("ZEROP_DIAG_BUILD", ROOT / "build_diag")).resolve()
GPU_BIN = BUILD / "sw_fast_0p_gpu"
MMAP_BIN = BUILD / "sw_fast_0p_mmap"
TC = _cuda_toolchain()
CUDA_LIB = TC / "targets" / "x86_64-linux" / "lib"
DIAG_CONFIGS = [(128, 8), (256, 8), (128, 4), (256, 4), (128, 1), (256, 1), (512, 1)]
DIAG_BANDS = ((0, 0), (0, 32), (16, 0), (16, 32))
sys.path.insert(0, str(ROOT / "src"))

from zerop.calibrate import per_query_znorm  # noqa: E402
from zerop.io import Entry, write_coords_bin, write_feat_bin, write_tier0_bin  # noqa: E402


def run(cmd, **kw):
    r = subprocess.run([str(x) for x in cmd], text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **kw)
    return r


def env_path(name: str) -> Path:
    """Path from an environment variable; skip the test when it is unset."""
    value = os.environ.get(name, "").strip()
    if not value:
        pytest.skip(f"set {name} to run this benchmark-panel test")
    return Path(value)


def require_file(path):
    if not Path(path).exists():
        pytest.skip(f"required benchmark input is absent: {path}")


@lru_cache(maxsize=1)
def require_gpu():
    try:
        driver = ctypes.CDLL("libcuda.so.1")
    except OSError as exc:
        pytest.skip(f"CUDA driver is unavailable: {exc}")
    device = ctypes.c_int()
    if driver.cuInit(0) or driver.cuDeviceGet(ctypes.byref(device), 0):
        pytest.skip("CUDA device 0 is unavailable")
    major, minor = ctypes.c_int(), ctypes.c_int()
    assert driver.cuDeviceGetAttribute(ctypes.byref(major), 75, device) == 0
    assert driver.cuDeviceGetAttribute(ctypes.byref(minor), 76, device) == 0
    if (major.value, minor.value) < (7, 5):
        pytest.skip("diag requires CUDA compute capability 7.5 or newer")
    return major.value


@lru_cache(maxsize=None)
def compile_gpu(out: Path, arch: str, ptx: bool = False):
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [TC / "bin" / "nvcc", "-O3", "-std=c++17", f"-arch={arch}", "-Xcompiler", "-Wall",
           "-I", TC / "include"]
    if ptx:
        cmd += ["-ptx", SRC, "-o", out]
    else:
        cmd += ["-L", CUDA_LIB, "-Xlinker", "-rpath", "-Xlinker", CUDA_LIB, SRC, "-lcublas", "-o", out]
    r = run(cmd)
    (BUILD / f"nvcc-{arch}-{'ptx' if ptx else 'bin'}.log").write_text(r.stdout + r.stderr)
    assert r.returncode == 0, r.stderr[-8000:]
    assert not r.stderr.strip(), f"nvcc diagnostics for {arch}:\n{r.stderr}"


@lru_cache(maxsize=1)
def runtime_gpu_bin():
    major = require_gpu()
    arch = "sm_90" if major >= 9 else ("sm_80" if major == 8 else "sm_75")
    exe = GPU_BIN if arch == "sm_75" else GPU_BIN.with_name(f"{GPU_BIN.name}_{arch}")
    compile_gpu(exe, arch)
    return exe


def compile_mmap():
    if MMAP_BIN.exists():
        return MMAP_BIN
    cmd = ["g++", "-O3", "-std=c++17", "-march=broadwell", "-fopenmp", "-I", ROOT / "cpp",
           ROOT / "cpp" / "sw_fast_0p_mmap.cpp", "-o", MMAP_BIN, "-lpthread"]
    r = run(cmd)
    assert r.returncode == 0, r.stderr[-4000:]
    return MMAP_BIN


@pytest.mark.parametrize("arch", ["sm_75", "sm_90"])
def test_zero_warning_binary(arch):
    exe = GPU_BIN if arch == "sm_75" else GPU_BIN.with_name(f"{GPU_BIN.name}_{arch}")
    compile_gpu(exe, arch)


@pytest.mark.parametrize("arch", ["sm_75", "sm_90"])
def test_diag_kernel_ptx_and_registers(arch):
    stem = BUILD / f"diag_{arch.replace('_', '')}"
    ptx = stem.with_suffix(".ptx")
    compile_gpu(ptx, arch, True)
    result = run([TC / "bin" / "ptxas", f"-arch={arch}", "-v", ptx, "-o", stem.with_suffix(".cubin")])
    (BUILD / f"ptxas-{arch}.log").write_text(result.stdout + result.stderr)
    assert result.returncode == 0, result.stderr
    assert "warning" not in result.stderr.lower()
    entries = re.findall(r"^\.visible \.entry (\w*diag_stage1_\w*)\b(.*?)^}", ptx.read_text(), re.M | re.S)
    expected = {(kind, str(d), str(bits), flag) for d, bits in DIAG_CONFIGS
                for kind in ("kernel", "grouped_kernel") for flag in ("0", "1")}
    logs = {log.split("'")[1]: log for log in
            re.split(r"ptxas info\s*: Compiling entry function", result.stderr)[1:]}
    assert len(entries) == len(expected)
    variants = []
    for name, ptx_body in entries:
        variant = re.search(r"diag_stage1_(kernel|grouped_kernel)ILi(\d+)ELi(\d+)ELb([01])E", name)
        assert variant, name
        expected.remove(variant.groups())
        assert not re.search(r"\b(?:div|rcp)[.\s]", ptx_body), name
        bits = int(variant[3])
        shape = ({8: "m8n8k16", 4: "m8n8k32", 1: "m8n8k128"} if arch == "sm_75" else
                 {8: "m16n8k32", 4: "m16n8k64", 1: "m16n8k256"})[bits]
        operands = {8: "s8.s8.s32", 4: "s4.s4.s32", 1: "b1.b1.s32.xor.popc"}[bits]
        assert f"{shape}.row.col.s32.{operands}" in ptx_body, name
        log = logs[name]
        assert "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads" in log, log
        registers = int(re.search(r"Used (\d+) registers", log)[1])
        assert registers <= 128, log
        variants.append(dict(name=name, registers=registers, stack_bytes=0, spill_stores=0, spill_loads=0,
                             div_rcp_instructions=0))
    revision = run(["git", "rev-parse", "HEAD"], cwd=ROOT).stdout.strip()
    (BUILD / f"diag-resources-{arch}.json").write_text(json.dumps(dict(
        revision=revision, source_sha256=sha256(SRC.read_bytes()).hexdigest(), host=socket.gethostname(),
        architecture=arch, status="passed",
        variants=variants), indent=2) + "\n")


# ---------------------------------------------------------------------------
# Synthetic mmap DB generation and exact NumPy oracle

HDR = struct.Struct("<8s4IQ2IQ2Q")
DOM = struct.Struct("<QIHHI3I")


def make_entries(n=64, seed=12345, lengths=()):
    rng = np.random.default_rng(seed)
    special = [3, 5, 8, 8, 9, 17, 31, 64, 127, 139, 12, 20, 41, 88, 150, 7, 8, 22, 55, 101]
    entries = []
    letters = "ARNDCQEGHILKMFPSTWYV"
    for i in range(n):
        if i < len(lengths):
            L = lengths[i]
        else:
            L = special[i] if i < len(special) else int(rng.integers(9, 180))
        ca = np.cumsum(rng.normal(size=(L, 3)).astype(np.float32), axis=0).astype(np.float32)
        seq = "".join(letters[x] for x in rng.integers(0, 20, size=L))
        feat = rng.normal(size=(L, 55)).astype(np.float32)
        feat /= np.maximum(np.linalg.norm(feat, axis=1, keepdims=True), 1e-6)
        vec = rng.normal(size=512).astype(np.float32)
        vec /= np.linalg.norm(vec)
        seg = np.ones(L, dtype=np.int32)
        entries.append(Entry(f"q{i:04d}", ca, seq, feat, seg, vec))
    return entries


def create_db(prefix, entries):
    compile_mmap()
    coords, feat, tier0 = (Path(f"{prefix}.{s}.bin") for s in ("coords", "feat", "tier0"))
    write_coords_bin(coords, entries)
    write_feat_bin(feat, entries)
    write_tier0_bin(tier0, entries)
    r = run([MMAP_BIN, "createdb", coords, feat, tier0, prefix, "--dim", 55, "--tier0-dim", 512])
    assert r.returncode == 0, r.stderr[-4000:]
    return prefix


@pytest.fixture(scope="session")
def synthetic_db(tmp_path_factory):
    td = tmp_path_factory.mktemp("diagdb")
    entries = make_entries()
    return create_db(td / "query", entries[:20]), create_db(td / "target", entries), entries


class DB:
    def __init__(self, prefix):
        prefix = Path(prefix)
        raw = (Path(f"{prefix}.meta")).read_bytes()
        magic, n, na, dim, t0dim, total, maxl, hcap, names_bytes, r0, r1 = HDR.unpack_from(raw)
        assert magic[:6] == b"0PDBv4"
        self.n, self.dim, self.total = n, dim, total
        self.doms = []
        pos = HDR.size
        for _ in range(n):
            res_off, name_off, nl, L, flags, p0, p1, p2 = DOM.unpack_from(raw, pos)
            pos += DOM.size
            self.doms.append(dict(res_off=res_off, name_off=name_off, name_len=nl, L=L, flags=flags))
        names0 = HDR.size + n * DOM.size + hcap * 8
        names = raw[names0:names0 + names_bytes]
        self.names = [names[d["name_off"]:d["name_off"] + d["name_len"]].decode() for d in self.doms]
        self.feat = np.fromfile(Path(f"{prefix}.feat_u8"), dtype=np.uint8).reshape(total, dim)
        self.rscale = np.fromfile(Path(f"{prefix}.rscale_f32"), dtype=np.float32)


def splitmix64(x):
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return x ^ (x >> 31)


@lru_cache(maxsize=None)
def sign_matrix(seed, d):
    cols = max(d, 256)
    bits = np.zeros((1100, cols), dtype=np.int8)
    for k in range(1100):
        for c in range(cols):
            counter = k * 256 + (c if c < 256 else 0x51200000 + c - 256)
            bits[k, c] = -1 if splitmix64(seed ^ counter) >> 63 else 1
    return bits


def nwin(L, w, stride):
    if L == 0:
        return 0
    return 1 if L < w else (L - w) // stride + 1


def windows_for(db, di, w, d, bits, stride, signs, reverse=False):
    dom = db.doms[di]
    L = dom["L"]
    if L == 0 or not (dom["flags"] & 1):
        return np.empty((0, d), np.float32), np.empty(0, np.float32), np.empty(0, np.int64)
    sl = slice(dom["res_off"], dom["res_off"] + L)
    res = db.feat[sl].astype(np.int16) - 90
    # PackedResidue stores signed bytes. Keep the GPU's projection addition
    # order so the score oracle sees the same input quantization.
    x = res.astype(np.int8).astype(np.float32) * db.rscale[sl, None]
    if reverse:
        x = x[::-1]
    starts = np.arange(nwin(L, w, stride)) * stride
    x = np.pad(x, ((0, max(0, w - L)), (0, 0)))
    windows = x[starts[:, None] + np.arange(w)].reshape(len(starts), -1)
    windows *= np.float32(1) / np.sqrt(np.float32(w * d))
    proj = np.zeros((len(starts), d), np.float32)
    for k in range(55 * w):
        proj += windows[:, k, None] * signs[k, :d]
    if bits == 1:
        return np.where(proj >= 0, np.float32(1), np.float32(-1)), np.ones(len(starts), np.float32), starts
    qmax = 127 if bits == 8 else 7
    scales = np.abs(proj).max(axis=1) / np.float32(qmax)
    np.divide(proj, scales[:, None], out=proj, where=scales[:, None] != 0)
    return np.clip(np.rint(proj), -qmax, qmax), scales, starts


def diagonal_score(slab, band, top2_band, anchor=None):
    if band == 0:
        d1 = slab.argmax() if anchor is None else anchor
        best1 = slab[d1]
        if not top2_band:
            return best1
        lo, hi = max(0, d1 - top2_band), min(len(slab), d1 + top2_band + 1)
        return best1 + max(slab[lo:d1].max(initial=0), slab[d1 + 1:hi].max(initial=0))
    coords = np.arange(len(slab))
    pref = np.concatenate(([0], slab.cumsum()))
    return (pref[np.minimum(coords + band + 1, len(slab))] -
            pref[np.maximum(coords - band, 0)]).max(initial=0)


def oracle_scores(db, q_indices, w, d, bits, qs, ts, tau, bands, seed, null_n, *, qdb=None):
    qdb = db if qdb is None else qdb
    signs = sign_matrix(seed, d)
    targets = [windows_for(db, ti, w, d, bits, ts, signs) for ti in range(db.n)]
    alignable = [i for i, (codes, _, _) in enumerate(targets) if len(codes)]
    N = min(null_n, len(alignable))
    sample = [alignable[((2 * k + 1) * len(alignable)) // (2 * N)] for k in range(N)]
    null = np.concatenate([targets[i][0].astype(np.float64) * targets[i][1][:, None] for i in sample])
    mean = null.mean(axis=0)
    centered = null - mean
    cov = (centered.T @ centered) / len(null)

    shape = (2, len(q_indices), db.n)
    fixed = {band: np.zeros(shape) for band in bands}
    reference = {band: np.zeros(shape) for band in bands}
    n_surv = np.zeros(shape, dtype=np.int64)
    for rev in (0, 1):
        for qq, qi in enumerate(q_indices):
            qc, qsc, qstarts = windows_for(qdb, qi, w, d, bits, qs, signs, bool(rev))
            if not len(qc):
                continue
            q64 = qc.astype(np.float64) * qsc[:, None]
            mu = q64 @ mean
            sigma = np.sqrt(np.maximum(((q64 @ cov) * q64).sum(axis=1), 1e-12))
            alpha64 = qsc / sigma
            beta64 = mu / sigma + tau
            alpha, beta = alpha64.astype(np.float32), beta64.astype(np.float32)
            ill = (sigma < 1e-4) | (np.abs(mu) > 1e4 * sigma)
            bq = np.full(len(qc), -1.0, np.float32)
            np.divide(beta64, alpha64, out=bq, where=(beta64 > 0) & (alpha64 > 0))
            if bits == 1:
                h_thresh = np.where(beta <= 0, d + 1, np.where(bq >= d, -1, np.ceil(0.5 * (d - bq)) + 1))
            for ti, (tc, tsc, tstarts) in enumerate(targets):
                if not len(tc):
                    continue
                # Every intermediate dot sum fits in the float32 integer range.
                # NumPy can therefore use BLAS and still get exact integer dots.
                dots = qc @ tc.T
                if bits != 1:
                    qmax = 127 if bits == 8 else 7
                    rcps = np.maximum.reduceat(tsc, np.arange(0, len(tsc), 16))
                    np.divide(1.0, rcps, out=rcps, where=rcps > 0)
                    rcp = np.repeat(rcps, 16)[:len(tsc)]
                    quotient = bq[:, None] * rcp
                    limit = d * qmax * qmax + 1
                    threshold = np.where((bq[:, None] > 0) & (rcp > 0),
                                         np.where(quotient > limit + 2, limit, np.floor(quotient) - 2),
                                         np.iinfo(np.int32).min)
                e = ((alpha[:, None] * tsc).astype(np.float64) * dots - beta[:, None]).astype(np.float32)
                # Independent FP64 z reference from dequantized vectors, with
                # neither the rearranged coefficients nor the integer prefilter.
                t64 = tc.astype(np.float64) * tsc[:, None]
                e64 = ((q64 @ t64.T) - mu[:, None]) / sigma[:, None] - tau
                e[ill] = e64[ill].astype(np.float32)
                a, b = np.where(e > 0)
                if bits == 1:
                    assert np.all((d - dots[a, b]) // 2 < h_thresh[a]), "Hamming pre-test drops positive excess"
                else:
                    assert np.all(dots[a, b] > threshold[a, b]), "integer pre-test drops positive excess"
                qfix = np.rint(np.minimum(e[a, b], 1024) * 256).astype(np.int64)
                n_surv[rev, qq, ti] = max(len(a), np.count_nonzero(e64 > 0))
                off = max(qdb.doms[qi]["L"], w) - w
                span = off + max(db.doms[ti]["L"], w) - w + 1
                slab = np.zeros(span, np.int64)
                np.add.at(slab, tstarts[b] - qstarts[a] + off, qfix)
                a64, b64 = np.where(e64 > 0)
                slab64 = np.zeros(span)
                np.add.at(slab64, tstarts[b64] - qstarts[a64] + off, np.minimum(e64[a64, b64], 1024))
                for band, top2_band in bands:
                    fixed[band, top2_band][rev, qq, ti] = diagonal_score(slab, band, top2_band) / 256
                    # Check the unrounded excess around the same winning bin.
                    # Rounding can change the anchor of a tied bin.
                    anchor = slab.argmax() if band == 0 and top2_band else None
                    reference[band, top2_band][rev, qq, ti] = diagonal_score(slab64, band, top2_band, anchor)
    return fixed, reference, n_surv


@pytest.fixture(scope="session")
def oracle_results(synthetic_db):
    qdb, tdb = map(DB, synthetic_db[:2])

    @lru_cache(maxsize=None)
    def scores(d, bits):
        return oracle_scores(tdb, range(qdb.n), 8, d, bits, 2, 3, 2.5, DIAG_BANDS, 20261204, 10000, qdb=qdb)

    return scores


def read_score_dump(path):
    raw = Path(path).read_bytes()
    assert raw[:8] == b"DIAGSC1\0"
    nq, nt = struct.unpack_from("<QQ", raw, 8)
    return np.frombuffer(raw, dtype=np.float32, offset=24).reshape(nq, nt)


def gpu_diag(qdb, tdb, outdir, tag, *, d=128, bits=8, band=0, top2_band=None, rev=0, streaming=False, extra=()):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    dump = outdir / f"{tag}.scores.bin"
    tsv = outdir / f"{tag}.tsv"
    js = outdir / f"{tag}.json"
    cmd = [runtime_gpu_bin(), "search", qdb, tdb, tsv, "--gpu", 0, "--max-out", 5,
           "--no-exclude-self", "--stage1-mode", "diag", "--diag-band", band,
           "--diag-rev", rev, "--diag-dump-scores", dump, "--timing-json", js]
    if d is not None:
        cmd += ["--diag-d", d]
    if bits is not None:
        cmd += ["--diag-bits", bits]
    if top2_band is not None:
        cmd += ["--diag-top2-band", top2_band]
    if "--stage1-thresh" not in extra:
        cmd += ["--topk", 5]
    if streaming:
        cmd += ["--max-block-bytes", 32 << 20]
    cmd += list(extra)
    r = run(cmd)
    assert r.returncode == 0, f"cmd failed: {' '.join(map(str, cmd))}\nstdout={r.stdout[-2000:]}\nstderr={r.stderr[-5000:]}"
    timing = json.loads(js.read_text())
    assert timing["stage1_mode"] == "diag"
    expected_bits = 1 if bits is None else bits
    assert timing["diag_bits"] == expected_bits
    assert timing["diag_d"] == (d if d is not None else (512 if expected_bits == 1 else 128))
    assert timing["diag_top2_band"] == (32 if top2_band is None else top2_band)
    return read_score_dump(dump), js


def assert_oracle_match(scores, oracle, band, top2_band, rev):
    fixed, reference, survivors = oracle
    expected = fixed[band, top2_band][0] - rev * fixed[band, top2_band][1]
    expected64 = reference[band, top2_band][0] - rev * reference[band, top2_band][1]
    counts = survivors[0] + rev * survivors[1]
    assert np.any(expected != 0)
    assert np.isfinite(scores).all()
    assert np.all(scores[counts == 0] == 0.0)
    np.testing.assert_array_equal(scores, expected.astype(np.float32))
    tolerance = np.maximum(1 / 256, counts / 256 + 1e-4)
    assert np.all(np.abs(scores - expected64) <= tolerance)


@pytest.mark.parametrize("d,bits,band,top2_band,rev", [
    (d, bits, band, top2_band, rev)
    for d, bits in DIAG_CONFIGS
    for band, top2_band in DIAG_BANDS
    for rev in (0, 1)
])
def test_exact_numpy_oracle_parity_and_determinism(synthetic_db, oracle_results, tmp_path, d, bits, band, top2_band, rev):
    qdb, tdb, _ = synthetic_db
    opts = dict(d=d, bits=bits, band=band, top2_band=top2_band, rev=rev)
    scores, resident = gpu_diag(qdb, tdb, tmp_path, "resident", **opts)
    repeat, _ = gpu_diag(qdb, tdb, tmp_path, "repeat", **opts)
    streamed, streaming = gpu_diag(qdb, tdb, tmp_path, "streaming", streaming=True, **opts)
    assert json.loads(resident.read_text())["residency_mode"] == "resident"
    assert json.loads(streaming.read_text())["residency_mode"] == "streaming"
    assert scores.tobytes() == repeat.tobytes() == streamed.tobytes()
    assert_oracle_match(scores, oracle_results(d, bits), band, top2_band, rev)


@pytest.mark.parametrize("d_arg,bits,expected_d,expected_bits", [
    (None, None, 512, 1),
    (256, None, 256, 1),
    (None, 8, 128, 8),
    (None, 4, 128, 4),
])
def test_diag_cli_defaults(synthetic_db, tmp_path, d_arg, bits, expected_d, expected_bits):
    qdb, tdb, _ = synthetic_db
    implicit, _ = gpu_diag(qdb, tdb, tmp_path, "implicit", d=d_arg, bits=bits)
    explicit, _ = gpu_diag(qdb, tdb, tmp_path, "explicit", d=expected_d, bits=expected_bits)
    assert implicit.tobytes() == explicit.tobytes()


@pytest.mark.parametrize("d,bits", [(128, 8), (256, 4), (512, 1)])
def test_long_query_grouped_and_fallback_parity(tmp_path, d, bits):
    require_gpu()
    long_query = make_entries(1, seed=111, lengths=[1500])
    targets = make_entries(9, seed=222, lengths=[118, 1025, 152, 126, 132, 138, 162, 112, 120])
    qdb = create_db(tmp_path / "query", long_query)
    tdb = create_db(tmp_path / "target", targets)
    resident, timing = gpu_diag(qdb, tdb, tmp_path, "resident", d=d, bits=bits, rev=1)
    streamed, streamed_timing = gpu_diag(qdb, tdb, tmp_path, "streamed", d=d, bits=bits, rev=1, streaming=True)
    assert resident.tobytes() == streamed.tobytes()
    for path in (timing, streamed_timing):
        assert json.loads(path.read_text())["diag_longq_grouped_pairs"] == len(targets) - 1
    oracle = oracle_scores(DB(tdb), [0], 8, d, bits, 2, 3, 2.5, ((0, 32),), 20261204, 10000, qdb=DB(qdb))
    assert_oracle_match(resident, oracle, 0, 32, 1)


@pytest.mark.parametrize("d,bits", [(128, 8), (256, 8), (512, 1)])
def test_sign_dump_legacy_and_extended_columns(synthetic_db, tmp_path, d, bits):
    qdb, tdb, _ = synthetic_db
    signs = tmp_path / "signs.bin"
    gpu_diag(qdb, tdb, tmp_path, "signs", d=d, bits=bits, extra=("--diag-dump-signs", signs))
    expected = np.packbits(sign_matrix(20261204, d) < 0, axis=1, bitorder="little")
    assert signs.read_bytes() == expected.tobytes()


def one_hot_entry(name, length, sign=1):
    feat = np.zeros((length, 55), dtype=np.float32)
    feat[:, 0] = sign
    ca = np.zeros((length, 3), dtype=np.float32)
    ca[:, 0] = np.arange(length)
    tier0 = np.zeros(512, dtype=np.float32)
    tier0[0] = 1
    return Entry(name, ca, "A" * length, feat, np.ones(length, np.int32), tier0)


def test_empty_first_record_and_multitile_streaming(synthetic_db, tmp_path):
    qdb, _, entries = synthetic_db
    tdb = create_db(tmp_path / "target", [one_hot_entry("empty", 1), *entries[:20]])
    meta = Path(f"{tdb}.meta")
    raw = bytearray(meta.read_bytes())
    fields = list(DOM.unpack_from(raw, HDR.size))
    fields[0], fields[3], fields[4] = (1 << 64) - 1, 0, 0
    DOM.pack_into(raw, HDR.size, *fields)
    struct.pack_into("<I", raw, 12, len(entries[:20]))
    meta.write_bytes(raw)
    resident, rjson = gpu_diag(qdb, tdb, tmp_path, "resident", band=16, rev=1, extra=("--batch-q", 3))
    # Just over the longest chain's packed size. The empty record belongs at
    # the start of the first tile, regardless of its bogus offset.
    cap = 150 * 64
    streamed, sjson = gpu_diag(qdb, tdb, tmp_path, "streamed", band=16, rev=1,
                               extra=("--max-block-bytes", cap, "--batch-q", 3, "--low-host-ram"))
    timing = json.loads(sjson.read_text())
    assert json.loads(rjson.read_text())["residency_mode"] == "resident"
    assert timing["residency_mode"] == "streaming"
    assert timing["nstage1_tiles"] == timing["target_blocks"] >= 3
    assert streamed.tobytes() == resident.tobytes()
    assert np.all(streamed[:, 0] == 0.0)
    assert (tmp_path / "streamed.tsv").read_bytes() == (tmp_path / "resident.tsv").read_bytes()


def test_degenerate_null_and_numeric_domain_name(tmp_path):
    require_gpu()
    qdb = create_db(tmp_path / "query", [one_hot_entry("q", 1)])
    tdb = create_db(tmp_path / "target", [one_hot_entry("negative", 1, -1), one_hot_entry("0", 1)])
    null = tmp_path / "null.txt"
    null.write_text("0\n")
    scores, timing = gpu_diag(qdb, tdb, tmp_path, "degenerate", extra=(
        "--diag-w", 1, "--diag-qstride", 1, "--diag-tstride", 1, "--diag-tau", 0,
        "--diag-null-list", null, "--low-host-ram"))
    assert json.loads(timing.read_text())["diag_null_n_windows"] == 1
    np.testing.assert_array_equal(scores, [[0.0, 0.0]])


@pytest.mark.parametrize("d,bits", [(128, 8), (256, 4), (512, 1)])
def test_top2_tie_chooses_smallest_index_on_grouped_and_fallback(tmp_path, d, bits):
    require_gpu()
    qdb = create_db(tmp_path / "query", [one_hot_entry("q", 1)])
    targets = [one_hot_entry("null", 1, -1), one_hot_entry("short", 121, -1), one_hot_entry("long", 1025, -1)]
    for entry in targets[1:]:
        entry.feat[[0, 60, 63], 0] = 1
    tdb = create_db(tmp_path / "target", targets)
    null = tmp_path / "null.txt"
    null.write_text("null\n")
    opts = ("--diag-w", 1, "--diag-qstride", 1, "--diag-tstride", 1, "--diag-tau", 0, "--diag-null-list", null)
    scores, _ = gpu_diag(qdb, tdb, tmp_path, "ties", d=d, bits=bits, extra=opts)
    np.testing.assert_array_equal(scores, [[0, 1024, 1024]])


def test_long_query_with_global_grouped_slab(tmp_path):
    require_gpu()
    qdb = create_db(tmp_path / "query", [one_hot_entry("q", 4096)])
    # Two full target groups need separate CTAs and global slabs for this query.
    targets = [one_hot_entry("null", 1, -1)] + [one_hot_entry(f"t{i}", 64) for i in range(15)]
    tdb = create_db(tmp_path / "target", targets)
    null = tmp_path / "null.txt"
    null.write_text("null\n")
    scores, timing = gpu_diag(qdb, tdb, tmp_path, "global", d=256, bits=4, extra=(
        "--diag-w", 1, "--diag-qstride", 1, "--diag-tstride", 1, "--diag-tau", 0, "--diag-null-list", null,
        "--stage1-thresh", "1e20", "--stage1-max-k", 1))
    assert json.loads(timing.read_text())["diag_longq_grouped_pairs"] == len(targets)
    np.testing.assert_array_equal(scores, [[0] + [2 * 64 * 1024] * 15])


@pytest.mark.parametrize("w,qs,ts", [(1, 1, 1), (8, 5, 2)])
def test_long_diagonal(w, qs, ts, tmp_path):
    require_gpu()
    length = 8192
    qdb = create_db(tmp_path / "query", [one_hot_entry("q", length)])
    tdb = create_db(tmp_path / "target", [one_hot_entry("null", 1, -1), one_hot_entry("long", length)])
    null = tmp_path / "null.txt"
    null.write_text("0\n")  # No domain named "0": this selects DB index 0.
    scores, _ = gpu_diag(qdb, tdb, tmp_path, "long", top2_band=0, extra=(
        "--diag-w", w, "--diag-qstride", qs, "--diag-tstride", ts, "--diag-tau", 0,
        "--diag-null-list", null, "--stage1-thresh", "1e20", "--stage1-max-k", 1))
    # Every long-pair hit saturates. A diagonal can receive another
    # contribution every lcm(qs, ts) residues.
    expected = (1 + (length - w) // (qs * ts)) * 1024
    np.testing.assert_array_equal(scores, [[0.0, expected]])


# ---------------------------------------------------------------------------
# Benchmark gates

def read_hits(path):
    rows = {}
    for line in Path(path).read_text().splitlines():
        p = line.split("\t")
        if len(p) >= 3:
            rows.setdefault(p[0], []).append((p[1], float(p[2])))
    return rows


def run_search(q, db, out, *extra):
    cmd = [runtime_gpu_bin(), "search", q, db, out, "--gpu", 0, "--no-exclude-self"] + [str(x) for x in extra]
    r = run(cmd)
    assert r.returncode == 0, r.stderr[-5000:]
    return out


@pytest.mark.parametrize("d,bits,band,top2_band,tau,rev", [
    (128, 8, 0, 0, 2.5, 0), (256, 8, 0, 0, 2.5, 0),
    (128, 8, 16, 0, 3.0, 1), (256, 8, 16, 0, 3.0, 1),
    (128, 8, 0, 32, 2.5, 0), (256, 4, 0, 32, 2.5, 0), (512, 1, 0, 32, 2.5, 0),
])
def test_afdb10k_pure_0p_3d_sw_self_recall(tmp_path, d, bits, band, top2_band, tau, rev):
    require_gpu()
    audit = env_path("ZEROP_SW_AUDIT_DIR")
    require_file(audit / "runs" / "manifest.json")
    db = audit / "slice_db" / "afdb"
    require_file(Path(f"{db}.meta"))
    man = json.loads((audit / "runs" / "manifest.json").read_text())
    queries = man["queries"]
    qfile = tmp_path / "queries.txt"
    qfile.write_text("\n".join(queries) + "\n")
    positive = {}
    for p in man["pairs"]:
        positive.setdefault(p["query"], set()).add(p["target"])
    afdb_n = int(man["afdb_size"])
    recalls = {}
    for label, topfull in (("top100k", 100000), ("top20k", 20000), ("top10k", 10000)):
        k = max(1, topfull * 10000 // afdb_n)
        out = tmp_path / f"afdb_d{d}_g{band}_{label}.tsv"
        run_search(qfile, db, out, "--stage1-mode", "diag", "--diag-d", d, "--diag-band", band,
                   "--diag-bits", bits, "--diag-top2-band", top2_band, "--diag-tau", tau,
                   "--diag-rev", rev, "--stage1-thresh", "-inf",
                   "--stage1-min-k", k, "--stage1-max-k", k, "--max-out", k,
                   "--rev", "--rescore3d", "--tm-fast1")
        hits = read_hits(out)
        got = total = 0
        for qname in queries:
            have = {t for t, _ in hits.get(qname, [])}
            got += len(positive.get(qname, set()) & have)
            total += len(positive.get(qname, set()))
        recalls[label] = got / max(total, 1)
    assert all(0.0 <= x <= 1.0 for x in recalls.values())
    # Regression floor: substantially better than the historical tier0 48.6%
    # top-100k reference on this panel.  The exact target is reported in the summary.
    assert recalls["top100k"] > 0.486


def scope_entities():
    cache = env_path("ZEROP_SCOPE_DIAG_CACHE")
    require_file(cache / "spec.json")
    spec = json.loads((cache / "spec.json").read_text())
    z = np.load(cache / "labels.npz")
    return spec, z["labels"], z["alignable"].astype(bool)


def test_scope40_q250_recall_and_timing(tmp_path):
    require_gpu()
    db = env_path("ZEROP_SCOPE_TARGET_DB")
    require_file(Path(f"{db}.meta"))
    spec, labels, align = scope_entities()
    qfile = tmp_path / "q250.txt"
    qnames = [q["name"] for q in spec["queries"]]
    qfile.write_text("\n".join(qnames) + "\n")
    qent = np.array([q["ent"] for q in spec["queries"]], dtype=np.int64)
    result = {}
    for label, mode, diag_args in (
        ("tier0", "tier0", ()),
        ("diag_boxcar", "diag", ("--diag-d", 256, "--diag-bits", 8, "--diag-band", 16, "--diag-tau", 3.0, "--diag-rev", 1)),
        ("diag", "diag", ("--diag-d", 256, "--diag-bits", 8, "--diag-top2-band", 32)),
    ):
        out = tmp_path / f"scope_{label}.tsv"
        js = tmp_path / f"scope_{label}.json"
        args = ["--stage1-mode", mode, "--topk", 1000, "--max-out", 1000, "--timing-json", js, *diag_args]
        run_search(qfile, db, out, *args)
        hits = read_hits(out)
        # entities.tsv rows are DB ordinal order in the benchmark cache.
        ent_rows = (env_path("ZEROP_SCOPE_DIAG_CACHE") / "entities.tsv").read_text().splitlines()[1:]
        name_to_ent = {}
        for ln in ent_rows:
            p = ln.split("\t")
            if len(p) >= 3:
                name_to_ent[p[2]] = int(p[0])
        metrics = {}
        for k in (1000, 500):
            lev = {}
            for li, lname in enumerate(("family", "superfamily", "fold")):
                macro = []
                for qi, qname in enumerate(qnames):
                    qe = int(qent[qi])
                    cand = [name_to_ent.get(t, -1) for t, _ in hits.get(qname, [])[:k]]
                    got = {x for x in cand if x >= 0 and x != qe}
                    lab = labels[:, li]
                    positives = {int(x) for x in np.nonzero((lab == lab[qe]) & align)[0] if int(x) != qe}
                    macro.append(len(positives & got) / max(len(positives), 1))
                lev[lname] = float(np.mean(macro))
            metrics[f"k{k}"] = lev
        timing = json.loads(js.read_text())
        result[label] = dict(metrics=metrics, ms_per_query=timing["ms_per_query"])
    (tmp_path / "scope_recall.json").write_text(json.dumps(result, indent=2))
    for label in ("diag_boxcar", "diag"):
        metrics = result[label]["metrics"]
        for lev in ("family", "superfamily", "fold"):
            assert 0.0 <= metrics["k500"][lev] <= 1.0
            assert result["tier0"]["metrics"]["k1000"][lev] - 0.005 <= metrics["k1000"][lev] + 1e-9 <= 1.0 + 1e-9


def test_afdb2m_long_protein_streaming_smoke(tmp_path):
    require_gpu()
    db = env_path("ZEROP_AFDB_PREFIX")
    require_file(Path(f"{db}.meta"))
    qfile = tmp_path / "q.txt"
    qfile.write_text("Q6LA55\n")
    out = tmp_path / "q6la55.tsv"
    js = tmp_path / "q6la55.json"
    run_search(qfile, db, out, "--stage1-mode", "diag", "--max-block-bytes", 2 << 30,
               "--rev", "--rescore3d", "--tm-fast1", "--topk", 20, "--max-out", 20, "--timing-json", js)
    rows = read_hits(out).get("Q6LA55", [])
    assert rows
    assert all(np.isfinite(s) for _, s in rows)
    timing = json.loads(js.read_text())
    assert timing["residency_mode"] == "streaming"
    assert timing["stage1_mode"] == "diag"


@pytest.mark.parametrize("args,error", [
    (("--stage1-mode", "diag", "--diag-bits", "3"), "--diag-bits must be 8, 4, or 1"),
    (("--stage1-mode", "diag", "--diag-bits", "8", "--diag-d", "512"), "--diag-d 512 requires --diag-bits 1"),
    (("--stage1-mode", "diag", "--diag-d", "512", "--diag-bits", "4"), "--diag-d 512 requires --diag-bits 1"),
    (("--stage1-mode", "diag", "--diag-top2-band", "-1"), "--diag-top2-band must be in [0, 256]"),
    (("--stage1-mode", "diag", "--diag-top2-band", "257"), "--diag-top2-band must be in [0, 256]"),
    (("--stage1-mode", "tier0", "--diag-bits", "4"), "explicit --diag-* flags require --stage1-mode diag"),
    (("--stage1-mode", "tier0", "--diag-top2-band", "0"), "explicit --diag-* flags require --stage1-mode diag"),
    (("--diag-znorm",), "explicit --diag-* flags require --stage1-mode diag"),
    (("--stage1-only",), "--stage1-only requires --out-bin"),
    (("--stage1-only", "--out-bin", "x", "--rev", "--rescore3d"), "--stage1-only requires --out-bin"),
    (("--stage1-mode", "diag", "--diag-save-index", "x", "--diag-load-index", "y"), "mutually exclusive"),
])
def test_diag_cli_rejects_invalid_flags(args, error):
    compile_gpu(GPU_BIN, "sm_75")
    result = run([GPU_BIN, "search", "query", "target", "out.tsv", *args])
    assert result.returncode == 1
    assert error in result.stderr


@pytest.mark.parametrize("bits", [8, 4])
def test_diag_cli_parses_bits_without_dimension(tmp_path, bits):
    compile_gpu(GPU_BIN, "sm_75")
    target = tmp_path / "missing_target"
    result = run([GPU_BIN, "search", "query", target, tmp_path / "out.tsv", "--stage1-mode", "diag", "--diag-bits", bits])
    assert result.returncode == 1
    assert result.stderr == f"ERROR: cannot open {target}.meta\n"


def test_cli_regressions(tmp_path):
    compile_mmap()
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["ZEROP_BIN"] = str(BUILD)
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "--basetemp", str(tmp_path / "cli"),
                        str(ROOT / "tests" / "test_cli_flags.py"), str(ROOT / "tests" / "test_cli_search_opts.py")],
                       cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
    assert r.returncode == 0, r.stdout[-6000:]


def test_tier0_byte_identity(synthetic_db, tmp_path):
    require_gpu()
    qdb, tdb, _ = synthetic_db
    oldsrc = tmp_path / "old_gpu.cu"
    gr = subprocess.run(["git", "show", "9f7e2f6:cpp/sw_fast_0p_gpu.cu"], cwd=ROOT, text=True,
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert gr.returncode == 0
    oldsrc.write_text(gr.stdout)
    oldbin = tmp_path / "sw_gpu_old"
    arch = {7: "sm_75", 8: "sm_80"}.get(require_gpu(), "sm_90")
    cmd = [TC / "bin" / "nvcc", "-O3", "-std=c++17", f"-arch={arch}", "-I", TC / "include",
           "-L", CUDA_LIB, "-Xlinker", "-rpath", "-Xlinker", CUDA_LIB, oldsrc, "-lcublas", "-o", oldbin]
    rr = run(cmd)
    assert rr.returncode == 0, rr.stderr[-3000:]
    outs = []
    for tag, exe in (("old", oldbin), ("new", runtime_gpu_bin())):
        out = tmp_path / f"tier0_{tag}.tsv"
        run_search_with_exe(exe, qdb, tdb, out, "--topk", 10, "--max-out", 10)
        outs.append(out.read_bytes())
    assert outs[0] == outs[1], "default tier0 output differs from 9f7e2f6"


def run_search_with_exe(exe, q, db, out, *extra):
    cmd = [exe, "search", q, db, out, "--gpu", 0, "--no-exclude-self"] + [str(x) for x in extra]
    r = run(cmd)
    assert r.returncode == 0, r.stderr[-5000:]


CSR_FILES = {"qids.u32": "<u4", "offsets.u64": "<u8", "tids.u32": "<u4", "scores.f32": "<f4"}


def read_stage1_csr(prefix):
    manifest = json.loads(Path(f"{prefix}.csr.json").read_text())
    assert manifest["format"] == "0p_csr_f32_v1"
    assert manifest["endian"] == "little"
    assert manifest["dtypes"] == {
        "qids": "uint32", "offsets": "uint64", "tids": "uint32", "scores": "float32",
    }
    assert manifest["complete"] and manifest["csls"] == 0.0
    arrays = []
    for suffix, dtype in CSR_FILES.items():
        path = Path(f"{prefix}.{suffix}")
        assert path.stat().st_size == manifest["files"][suffix]
        arrays.append(np.fromfile(path, dtype))
    qids, offsets, tids, scores = arrays
    assert manifest["n_queries"] == len(qids) == len(offsets) - 1
    assert offsets[0] == 0 and offsets[-1] == len(tids) == len(scores) == manifest["total_edges"]
    assert np.all(offsets[1:] >= offsets[:-1])
    return (*arrays, manifest)


def export_stage1(qdb, tdb, prefix, *extra, mode="diag"):
    options = [runtime_gpu_bin(), "search", qdb, tdb, "none", "--stage1-only", "--out-bin", prefix,
               "--stage1-mode", mode, "--timing-json", str(prefix) + ".timing.json",
               "--batch-q", 3, *extra]
    if mode == "diag":
        options += ["--diag-dump-scores", str(prefix) + ".dump"]
    result = run(options)
    assert result.returncode == 0, result.stderr
    timing = json.loads(Path(f"{prefix}.timing.json").read_text())
    assert timing["stage1_only"]
    assert timing["total_cells"] == timing["pairs3d"] == timing["stage2_kernel_s"] == timing["stage2_s"] == 0
    return read_stage1_csr(prefix), timing


def assert_csr_scores(csr, matrix, *, self_excluded=True, alignable=None, topk=None,
                      threshold=None, min_k=0, max_k=0):
    qids, offsets, tids, scores, _ = csr
    if alignable is None:
        alignable = np.ones(matrix.shape[1], dtype=bool)
    for i, (qid, row) in enumerate(zip(qids, matrix)):
        eligible = alignable & np.isfinite(row)
        if self_excluded:
            eligible[qid] = False
        ids = np.flatnonzero(eligible)
        ids = ids[np.lexsort((ids, -row[ids]))]
        if threshold is not None:
            n = max(min_k, np.count_nonzero(row[ids] >= threshold))
            ids = ids[:min(n, max_k) if max_k else n]
        elif topk is not None:
            ids = ids[:topk]
        lo, hi = map(int, offsets[i:i+2])
        np.testing.assert_array_equal(tids[lo:hi], ids)
        np.testing.assert_array_equal(scores[lo:hi], row[ids])


@pytest.mark.parametrize("d,bits", [(256, 1), (512, 1), (128, 8)])
def test_diag_index_bit_identity(synthetic_db, tmp_path, d, bits):
    qdb, tdb, _ = synthetic_db
    exe = runtime_gpu_bin()
    idx = tmp_path / "target.diagidx"
    flags = ["--diag-d", d, "--diag-bits", bits]
    build = run([exe, "build-diag-index", tdb, idx, *flags])
    assert build.returncode == 0, build.stderr
    with idx.open("rb") as fh:
        assert fh.read(8) == b"DIAGIDX1"
    raw, _ = export_stage1(qdb, tdb, tmp_path / "raw", *flags, "--topk", 7)
    for tag, tile_options in [
        ("resident", []), ("tiled", ["--max-block-bytes", 180 * 64, "--low-host-ram"]),
    ]:
        out = tmp_path / tag
        loaded, timing = export_stage1(qdb, tdb, out, *flags, "--topk", 7,
                                       "--diag-load-index", idx, *tile_options)
        assert timing["diag_index_file_bytes"] == idx.stat().st_size
        assert timing["diag_index_resident"] == (tag == "resident")
        if tag == "tiled":
            assert timing["nstage1_tiles"] >= 3
        for a, b in zip(raw[:4], loaded[:4]):
            assert a.tobytes() == b.tobytes()
        assert (tmp_path / "raw.dump").read_bytes() == Path(f"{out}.dump").read_bytes()


def test_search_save_index_parity_smoke(synthetic_db, tmp_path):
    _, tdb, _ = synthetic_db
    idx = tmp_path / "search-saved.diagidx"
    flags = ["--diag-d", 256, "--topk", 3, "--shard-id", 1, "--num-shards", 32]
    saved, _ = export_stage1(tdb, tdb, tmp_path / "saved", *flags, "--diag-save-index", idx)
    load_prefix = tmp_path / "loaded"
    loaded, _ = export_stage1(tdb, tdb, load_prefix, *flags, "--diag-load-index", idx)
    for a, b in zip(saved[:4], loaded[:4]):
        assert a.tobytes() == b.tobytes()


def test_index_rejects_wrong_db_flags_and_corruption(synthetic_db, tmp_path):
    qdb, tdb, entries = synthetic_db
    exe = runtime_gpu_bin()
    idx = tmp_path / "target.diagidx"
    selected = tmp_path / "selected"
    selected.write_text("q0000\nq0002\n")
    build = run([exe, "build-diag-index", tdb, idx, "--diag-d", 256, "--diag-null-list", selected])
    assert build.returncode == 0, build.stderr

    def expect(db, index, error, *more):
        cmd = [exe, "search", qdb, db, tmp_path / "out.tsv", "--stage1-mode", "diag",
               "--diag-d", 256, "--diag-load-index", index, "--diag-null-list", selected, *more]
        result = run(cmd)
        assert result.returncode == 1 and error in result.stderr, result.stderr

    expect(tdb, idx, "build flags mismatch", "--diag-d", 512)
    expect(tdb, idx, "build flags mismatch", "--diag-bits", 8)
    expect(tdb, idx, "build flags mismatch", "--diag-seed", 44)
    expect(tdb, idx, "build flags mismatch", "--diag-w", 7)
    expect(tdb, idx, "build flags mismatch", "--diag-tstride", 5)
    other = tmp_path / "other"
    other.write_text("q0001\nq0002\n")
    expect(tdb, idx, "null selection mismatch", "--diag-null-list", other)
    wrong = create_db(tmp_path / "wrong-order", entries[::-1])
    expect(wrong, idx, "target DB fingerprint mismatch")
    # First prove that an exact relocated copy is accepted. Then change one
    # byte in its feature sidecar while leaving the metadata and IDs intact.
    copy = tmp_path / "copy"
    for suffix in ("meta", "feat_u8", "rscale_f32", "aa"):
        shutil.copyfile(f"{tdb}.{suffix}", f"{copy}.{suffix}")
    result = run([exe, "search", qdb, copy, tmp_path / "copy.tsv", "--stage1-mode", "diag",
                  "--diag-d", 256, "--diag-load-index", idx, "--diag-null-list", selected, "--topk", 1])
    assert result.returncode == 0, result.stderr
    with Path(f"{copy}.feat_u8").open("r+b") as fh:
        byte = fh.read(1)
        fh.seek(0)
        fh.write(bytes([byte[0] ^ 1]))
    expect(copy, idx, "target DB fingerprint mismatch")
    raw = idx.read_bytes()
    broken = tmp_path / "broken"
    for data, error in [
        (raw[:8], "truncated header"),
        (raw[:-1], "truncated index"),
        (raw[:8] + struct.pack("<I", 99) + raw[12:], "unsupported DIAGIDX1 version"),
        (raw[:28] + bytes([raw[28] ^ 1]) + raw[29:], "header checksum"),
        (raw[:550] + bytes([raw[550] ^ 1]) + raw[551:], "payload checksum mismatch"),
    ]:
        broken.write_bytes(data)
        expect(tdb, broken, error)


def test_index_header_failures_precede_cuda(synthetic_db, tmp_path):
    qdb, tdb, _ = synthetic_db
    compile_gpu(GPU_BIN, "sm_75")
    idx = tmp_path / "input.diagidx"
    cmd = [GPU_BIN, "search", qdb, tdb, tmp_path / "unused.tsv", "--stage1-mode", "diag",
           "--diag-load-index", idx]
    for data, error in [(b"DIAGIDX1", "truncated header"),
                        (b"DIAGIDX1" + struct.pack("<I", 99) + bytes(500), "unsupported DIAGIDX1 version"),
                        (b"DIAGIDX1" + struct.pack("<II", 1, 440) + bytes(500), "header checksum"),
                        (bytes(512), "invalid diag index magic")]:
        idx.write_bytes(data)
        result = run(cmd)
        assert result.returncode == 1 and error in result.stderr, result.stderr
    assert not (tmp_path / "unused.tsv").exists()


def test_stage1_tier0_csr_ties_and_self_exclusion(tmp_path):
    require_gpu()
    db = create_db(tmp_path / "db", [one_hot_entry(f"target{i}", 12) for i in range(5)])
    for suffix in ("feat_u8", "rscale_f32", "aa", "ca"):
        Path(f"{db}.{suffix}").unlink()
    for override in ([], ["--no-exclude-self"]):
        prefix = tmp_path / ("all" if override else "exclude")
        csr, _ = export_stage1(db, db, prefix, "--exact-stage1", "--topk", 3, *override, mode="tier0")
        assert_csr_scores(csr, np.ones((5, 5), dtype=np.float32), self_excluded=not override, topk=3)
    empty, _ = export_stage1(db, db, tmp_path / "empty", "--stage1-thresh", 2, mode="tier0")
    np.testing.assert_array_equal(empty[1], np.zeros(6, dtype="<u8"))
    assert empty[2].size == 0


def test_stage1_diag_csr_shard_coverage_and_normalized_threshold(synthetic_db, tmp_path):
    qdb, tdb, _ = synthetic_db
    whole = tmp_path / "unsharded"
    baseline, _ = export_stage1(qdb, tdb, whole, "--diag-d", 256, "--topk", 7)
    raw = read_score_dump(Path(f"{whole}.dump"))
    assert_csr_scores(baseline, raw, topk=7)

    qids = []
    for shard in range(3):
        out = tmp_path / f"shard-{shard}"
        csr, _ = export_stage1(qdb, tdb, out, "--diag-d", 256, "--topk", 7,
                               "--shard-id", shard, "--num-shards", 3)
        assert csr[4]["shard_id"] == shard and csr[4]["num_shards"] == 3
        np.testing.assert_array_equal(csr[0], baseline[0][shard::3])
        assert_csr_scores(csr, raw[csr[0]], topk=7)
        qids.extend(csr[0].tolist())
    assert sorted(qids) == baseline[0].tolist()
    zero, _ = export_stage1(qdb, tdb, tmp_path / "no-queries", "--diag-d", 256, "--topk", 7,
                            "--shard-id", 20, "--num-shards", 21)
    np.testing.assert_array_equal(zero[1], [0])
    assert read_score_dump(tmp_path / "no-queries.dump").shape == (0, raw.shape[1])

    expected = per_query_znorm(raw, self_tids=baseline[0]).astype(np.float32)
    for tag, tiles, override, admission, oracle_admission in (
        ("topk", [], [], ["--topk", 7], dict(topk=7)),
        ("threshold", ["--max-block-bytes", 180 * 64], ["--no-exclude-self"],
         ["--stage1-thresh", 0.75, "--stage1-min-k", 2, "--stage1-max-k", 8],
         dict(threshold=0.75, min_k=2, max_k=8)),
    ):
        out = tmp_path / tag
        csr, timing = export_stage1(qdb, tdb, out, "--diag-d", 256, "--diag-znorm",
                                    *tiles, *override, *admission)
        got = read_score_dump(Path(f"{out}.dump"))
        assert np.max(np.abs(got.astype(np.float64) - expected)) <= 1e-5
        assert timing["diag_znorm"]
        assert_csr_scores(csr, got, self_excluded=not override, **oracle_admission)
        for i, qid in enumerate(csr[0]):
            row = expected[i:i+1]
            lo, hi = map(int, csr[1][i:i+2])
            row_csr = (np.array([qid]), np.array([0, hi - lo]), csr[2][lo:hi], row[0, csr[2][lo:hi]], None)
            assert_csr_scores(row_csr, row, self_excluded=not override, **oracle_admission)


def test_diag_znorm_constant_and_empty_eligible_rows(tmp_path):
    require_gpu()
    for n in (1, 4):
        db = create_db(tmp_path / f"db{n}", [one_hot_entry(f"q{i}", 8) for i in range(n)])
        for override in ([], ["--no-exclude-self"]):
            out = tmp_path / f"result-{n}-{bool(override)}"
            csr, _ = export_stage1(db, db, out, "--diag-znorm", "--stage1-thresh", 0, *override)
            matrix = read_score_dump(Path(f"{out}.dump"))
            np.testing.assert_array_equal(matrix, np.zeros((n, n), dtype=np.float32))
            assert_csr_scores(csr, matrix, self_excluded=not override, threshold=0)


def test_tier0_and_v5_diag_match_milestone_base(synthetic_db, tmp_path):
    qdb, tdb, _ = synthetic_db
    exe = runtime_gpu_bin()
    arch = {7: "sm_75", 8: "sm_80"}.get(require_gpu(), "sm_90")
    source, old = tmp_path / "base.cu", tmp_path / "base"
    revision = run(["git", "show", "4690633:cpp/sw_fast_0p_gpu.cu"], cwd=ROOT)
    if revision.returncode != 0:
        pytest.skip("milestone base commit 4690633 is not in this repository's history")
    source.write_text(revision.stdout)
    result = run([TC / "bin" / "nvcc", "-O3", "-std=c++17", f"-arch={arch}", "-I", TC / "include",
                  "-L", CUDA_LIB, "-Xlinker", "-rpath", "-Xlinker", CUDA_LIB, source, "-lcublas", "-o", old])
    assert result.returncode == 0, result.stderr
    for mode in ("tier0", "diag"):
        for engine, label in ((old, "base"), (exe, "current")):
            prefix = tmp_path / f"{mode}-{label}"
            flags = ["--stage1-mode", mode, "--topk", 9, "--out-bin", prefix]
            if mode == "diag":
                flags += ["--diag-dump-scores", Path(f"{prefix}.dump")]
            run_search_with_exe(engine, qdb, tdb, Path(f"{prefix}.tsv"), *flags)
        for suffix in ["tsv", "csr.json", *CSR_FILES, *(["dump"] if mode == "diag" else [])]:
            base_bytes = (tmp_path / f"{mode}-base.{suffix}").read_bytes()
            current_bytes = (tmp_path / f"{mode}-current.{suffix}").read_bytes()
            if suffix == "csr.json":
                # Later engines append manifest keys (e.g. conf_weight); every base key must match.
                base_manifest, current_manifest = json.loads(base_bytes), json.loads(current_bytes)
                assert {k: current_manifest.get(k) for k in base_manifest} == base_manifest
            else:
                assert base_bytes == current_bytes


def test_diag_znorm_skips_nonalignable_targets(tmp_path):
    require_gpu()
    entries = make_entries(6, seed=7)
    qdb = create_db(tmp_path / "query", entries[:4])
    db = create_db(tmp_path / "target", entries)
    meta = Path(f"{db}.meta")
    raw_meta = bytearray(meta.read_bytes())
    # Keep target 2's length and ID but mark it nonalignable.
    struct.pack_into("<I", raw_meta, HDR.size + 2*DOM.size + 16, 0)
    struct.pack_into("<I", raw_meta, 12, len(entries) - 1)
    meta.write_bytes(raw_meta)
    export_stage1(qdb, db, tmp_path / "raw", "--topk", 6)
    csr, _ = export_stage1(qdb, db, tmp_path / "normalized", "--topk", 6, "--diag-znorm", "--no-exclude-self")
    raw = read_score_dump(tmp_path / "raw.dump")
    normalized = read_score_dump(tmp_path / "normalized.dump")
    alignable = np.arange(6) != 2
    expected = per_query_znorm(raw, self_tids=csr[0], alignable=alignable).astype(np.float32)
    np.testing.assert_allclose(normalized, expected, atol=1e-5, rtol=0)
    assert_csr_scores(csr, normalized, alignable=alignable, self_excluded=False, topk=6)
