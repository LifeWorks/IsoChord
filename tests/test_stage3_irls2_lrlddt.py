"""Stage-3 default score sw * sqrt(TM_ms * lrLDDT) (pure MIT, cpp/zerop_tm.h).

Three tiers:

* Always run (needs only the built CPU kernels and tests/data): capability probes, MIT
  end-to-end --rescore3d with no TM-align, an independent NumPy reference for TM_ms and
  lrLDDT on dumped alignments, the Python/CLI plumbing, and branch-and-bound exactness.
* Reference data on this host (skipped if absent): matching SCOPe probe64 candidates and
  lrLDDT against the saved exp_v2_bench reference, plus CPU-vs-GPU parity with an idle GPU.
* ZEROP_STAGE3_FULL=1: SCOPe q250 and Holm-100 retrieval on GPU,
  CPU-vs-GPU parity on SCOPe q250 top-1000. ZEROP_STAGE3_TIMING=1 adds the warm 16-thread
  CPU timing on SCOPe q250 top-1000.

The data tiers need ZEROP_STUDY_ROOT and ZEROP_SPEED_DBS (see below).
Set ZEROP_STAGE3_RECEIPTS=<dir> to write one JSON receipt per data/GPU check.
"""
from __future__ import annotations

import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from zerop import cli, kernels
from zerop import search as search_mod
from zerop.search import createdb, featurize_files

DATA = Path(__file__).resolve().parent / "data"
PDBS = sorted(DATA.glob("*.ent"))
SW_KERNELS = ("sw_fast_0p_mmap", "sw_fast_0p", "sw_gotoh_t548_aln", "sw_gotoh_mm_aln", "sw_gotoh_iter2")

# Reference data locations (no defaults; the data/GPU tiers skip when unset):
#   ZEROP_STUDY_ROOT  study root holding exp_v2_bench/, exp_fp_stage3/, exp_qcontact/, v2_clean/, pdb_db/, results/
#   ZEROP_SPEED_DBS   directory with scope_probe64_0p / scope_probe250_0p / scope_target_0p mmap DBs
_UNSET = "/nonexistent/zerop_stage3_unset"
STUDY = Path(os.environ.get("ZEROP_STUDY_ROOT", _UNSET))
V2 = Path(os.environ.get("ZEROP_V2_BENCH", str(STUDY / "exp_v2_bench")))
FP = Path(os.environ.get("ZEROP_FP_STAGE3", str(STUDY / "exp_fp_stage3")))
DBS = Path(os.environ.get("ZEROP_SPEED_DBS", _UNSET))
FULL = os.environ.get("ZEROP_STAGE3_FULL") == "1"
TIMING = os.environ.get("ZEROP_STAGE3_TIMING") == "1"
RECEIPTS = os.environ.get("ZEROP_STAGE3_RECEIPTS")

# exp_v2_bench probe64 command (cpu/parity/*.t.json): same flags on CPU and GPU.
PROBE_FLAGS = ["--topk", "1000", "--max-out", "1000", "--csls", "0.0", "--aa-weight", "1.4", "--rev", "--comp-bias"]


def _have(name):
    try:
        kernels.find_kernel(name)
        return True
    except kernels.KernelNotFound:
        return False


needs_mmap = pytest.mark.skipif(not _have("sw_fast_0p_mmap"), reason="sw_fast_0p_mmap not built")
needs_all = pytest.mark.skipif(not all(_have(k) for k in SW_KERNELS), reason="SW kernels not built")


def _receipt(name, payload):
    if not RECEIPTS:
        return
    d = Path(RECEIPTS)
    d.mkdir(parents=True, exist_ok=True)
    payload = dict(payload, check=name, finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    (d / f"{name}.json").write_text(json.dumps(payload, indent=1, default=str))


def _mmap(*args, check=True, env=None):
    exe = kernels.find_kernel("sw_fast_0p_mmap")
    return subprocess.run([str(exe), *map(str, args)], capture_output=True, text=True, check=check, env=env)


@pytest.fixture(scope="module")
def mini():
    import tempfile
    td = Path(tempfile.mkdtemp(prefix="zerop_stage3_"))
    ents = featurize_files(PDBS, workers=1)
    db = createdb(ents, td / "db")
    yield {"dir": td, "ents": {e.name: e for e in ents}, "db": db}
    shutil.rmtree(td, ignore_errors=True)


def _read_hits(path):
    rows = {}
    for line in Path(path).read_text().splitlines():
        p = line.split("\t")
        rows[(p[0], p[1])] = tuple(float(x) for x in p[2:])
    return rows


def _read_aln(path):
    """sw_fast_0p_mmap --dump-aln (query, target, score, pairs) or the sw_gotoh_* table (pairs last, header)."""
    out = {}
    for line in Path(path).read_text().splitlines():
        p = line.split("\t")
        if p[0] == "query":
            continue
        out[(p[0], p[1])] = [tuple(int(v) for v in x.split(":")) for x in p[-1].split(",") if x]
    return out


# ---------------------------------------------------------------------------------------------
# Independent NumPy reference (float64) of the definitions in cpp/zerop_tm.h
# ---------------------------------------------------------------------------------------------
def _horn_fit(t, q, w):
    w = w / w.sum()
    ct, cq = (w[:, None] * t).sum(0), (w[:, None] * q).sum(0)
    b = ((q - cq) * w[:, None]).T @ (t - ct)          # b[i, j] = sum w u_i x_j
    n = np.array([
        [b[0, 0] + b[1, 1] + b[2, 2], b[2, 1] - b[1, 2], b[0, 2] - b[2, 0], b[1, 0] - b[0, 1]],
        [b[2, 1] - b[1, 2], b[0, 0] - b[1, 1] - b[2, 2], b[0, 1] + b[1, 0], b[0, 2] + b[2, 0]],
        [b[0, 2] - b[2, 0], b[0, 1] + b[1, 0], -b[0, 0] + b[1, 1] - b[2, 2], b[1, 2] + b[2, 1]],
        [b[1, 0] - b[0, 1], b[0, 2] + b[2, 0], b[1, 2] + b[2, 1], -b[0, 0] - b[1, 1] + b[2, 2]],
    ])
    ev, evec = np.linalg.eigh(n)
    qw, qx, qy, qz = evec[:, np.argmax(ev)]
    R = np.array([
        [qw * qw + qx * qx - qy * qy - qz * qz, 2 * (qx * qy - qw * qz), 2 * (qx * qz + qw * qy)],
        [2 * (qx * qy + qw * qz), qw * qw - qx * qx + qy * qy - qz * qz, 2 * (qy * qz - qw * qx)],
        [2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), qw * qw - qx * qx - qy * qy + qz * qz],
    ])
    return R, cq - R @ ct


def ref_tm_ms(path, qca, tca):
    if len(path) < 3:
        return 0.0
    qi = np.array([p[0] for p in path]); ti = np.array([p[1] for p in path])
    q, t = qca[qi].astype(np.float64), tca[ti].astype(np.float64)
    span = max(1, min(qi[-1] - qi[0], ti[-1] - ti[0]))
    d0 = max(0.5, 1.24 * np.cbrt(max(span - 15, 1)) - 1.8)
    d0 = float(np.float32(d0))
    seeds = {(0, len(path)): None}
    for width in (max(8, len(path) // 2), max(8, len(path) // 4)):
        for start in range(0, len(path) - width + 1, width // 2):
            seeds[start, start + width] = None
    best = 0.0
    for begin, end in list(seeds)[:11]:
        R, tr = _horn_fit(t[begin:end], q[begin:end], np.ones(end - begin))
        for fit in range(3):
            r2 = (((t @ R.T) + tr - q) ** 2).sum(1)
            g = 1.0 / (1.0 + r2 / (d0 * d0))
            best = max(best, g.sum())
            if fit < 2:
                R, tr = _horn_fit(t, q, g * g)
    return min(1.0, best / span)


@pytest.fixture(scope="module")
def tm_ms_fixed_path(tmp_path_factory):
    cxx = shutil.which("c++")
    if cxx is None:
        pytest.skip("C++ compiler required for fixed-path TM_ms tests")
    work = tmp_path_factory.mktemp("tm_ms_fixed_path")
    exe = work / "score"
    source = """
#include "zerop_tm.h"
#include <array>
#include <iomanip>
#include <iostream>

int main() {
    int nq, nt, k;
    if (!(std::cin >> nq >> nt >> k)) return 1;
    std::array<std::vector<float>, 3> q, t;
    for (auto& axis : q) axis.resize(nq);
    for (auto& axis : t) axis.resize(nt);
    for (int i = 0; i < nq; ++i) std::cin >> q[0][i] >> q[1][i] >> q[2][i];
    for (int i = 0; i < nt; ++i) std::cin >> t[0][i] >> t[1][i] >> t[2][i];
    std::vector<std::pair<int, int>> path(k);
    for (auto& pair : path) std::cin >> pair.first >> pair.second;
    std::cout << std::setprecision(17)
              << zerop::tm_ms(path, q[0].data(), q[1].data(), q[2].data(),
                             t[0].data(), t[1].data(), t[2].data()) << '\\n';
}
"""
    subprocess.run([cxx, "-std=c++17", "-O2", "-I", str(DATA.parent.parent / "cpp"),
                    "-x", "c++", "-", "-o", str(exe)],
                   input=source, text=True, capture_output=True, check=True)

    def score(path, q, t):
        parts = [f"{len(q)} {len(t)} {len(path)}"]
        parts.extend(" ".join(map(str, row)) for rows in (q, t, path) for row in rows)
        result = subprocess.run([exe], input="\n".join(parts), text=True,
                                capture_output=True, check=True)
        return float(result.stdout)

    return score


def test_tm_ms_hinged_dominant_domain(tm_ms_fixed_path):
    rng = np.random.default_rng(422)
    hinge = np.array([25, 0, 0])
    q = np.vstack((rng.normal(0, 5, (40, 3)), rng.normal((48, 0, 0), 5, (20, 3))))
    t = q.copy()
    t[40:] = (t[40:] - hinge) @ np.diag([-1, -1, 1]) + hinge
    path = [(i, i) for i in range(len(q))]
    result = tm_ms_fixed_path(path, q, t)
    assert result >= 0.95 * 40 / 59
    assert result == pytest.approx(ref_tm_ms(path, q, t), abs=2e-6)


def test_tm_ms_swapped_chimera_beats_partial_decoy(tm_ms_fixed_path):
    rng = np.random.default_rng(423)
    q = rng.normal(0, 6, (48, 3))
    swapped = np.vstack((q[24:], q[:24]))
    partial = q.copy()
    partial[24:] = rng.normal(25, 6, (24, 3))
    clean_path = [(i, i + 24) for i in range(24)]
    bleed_path = [(i, i) for i in range(36)]
    clean = tm_ms_fixed_path(clean_path, q, swapped)
    bleed = tm_ms_fixed_path(bleed_path, q, partial)
    assert clean == 1.0
    assert clean > bleed + 0.1
    assert bleed == pytest.approx(ref_tm_ms(bleed_path, q, partial), abs=2e-6)


def test_tm_ms_short_domain_inside_fourfold_longer_target(tm_ms_fixed_path):
    rng = np.random.default_rng(424)
    q = rng.normal(0, 6, (20, 3))
    t = rng.normal(0, 20, (80, 3))
    t[30:50] = q @ np.diag([-1, -1, 1]) + np.array([30, -8, 12])
    path = [(i, i + 30) for i in range(20)]
    assert tm_ms_fixed_path(path, q, t) == 1.0
    assert tm_ms_fixed_path([(ti, qi) for qi, ti in path], t, q) == 1.0


def ref_lddt(path, qca, tca, long_range):
    qd = np.sqrt(((qca[:, None, :] - qca[None, :, :]) ** 2).sum(-1))
    sep = np.abs(np.arange(len(qca))[:, None] - np.arange(len(qca))[None, :])
    contact = (qd < 15.0) & (sep > 0)
    if long_range:
        contact &= sep >= 12
        if not contact.any():
            return ref_lddt(path, qca, tca, False)
    n_contact = contact.sum(1)
    qi = np.array([p[0] for p in path]); ti = np.array([p[1] for p in path])
    dq = qd[np.ix_(qi, qi)]
    dt = np.sqrt(((tca[ti][:, None, :] - tca[ti][None, :, :]) ** 2).sum(-1))
    dl = np.abs(dq - dt)
    sc = 0.25 * ((dl < 0.5).astype(float) + (dl < 1) + (dl < 2) + (dl < 4))
    sc *= contact[np.ix_(qi, qi)]
    per = sc.sum(1)
    keep = n_contact[qi] > 0
    return float((per[keep] / n_contact[qi][keep]).mean()) if keep.any() else 0.0


# ---------------------------------------------------------------------------------------------
# Always-run tests
# ---------------------------------------------------------------------------------------------
@needs_all
def test_every_sw_kernel_reports_rescore3d():
    tm = {k: kernels.has_tmalign(k) for k in SW_KERNELS}
    assert len(set(tm.values())) == 1, tm
    assert all(kernels.has_rescore3d(k) for k in SW_KERNELS)
    assert kernels.has_rescore3d("cplx_lddt_rescore") is False
    for k in SW_KERNELS:
        r = kernels.run(k, ["--has-rescore3d"])
        assert r.stdout.strip() == "1"


@needs_mmap
def test_mit_rescore3d_end_to_end(mini, tmp_path):
    out, tj = tmp_path / "hits.tsv", tmp_path / "t.json"
    _mmap("search", mini["db"], mini["db"], out, "--threads", "2", "--topk", "8", "--max-out", "8",
          "--rev", "--comp-bias", "--rescore3d", "--timing-json", tj)
    rows = _read_hits(out)
    assert rows and all(len(v) == 3 for v in rows.values())
    for s, lr, tm in rows.values():
        assert np.isfinite([s, lr, tm]).all()
        assert 0.0 <= lr <= 1.0 and 0.0 <= tm <= 1.0
    timing = json.loads(tj.read_text())
    assert timing["rescore3d_mode"] == "mit_tm_ms_lrlddt"
    assert timing["total_3d_calls"] > 0

    if not kernels.has_tmalign("sw_fast_0p_mmap"):
        # Pure-MIT build: no TM-align symbols, legacy mode refuses cleanly.
        exe = kernels.find_kernel("sw_fast_0p_mmap")
        if shutil.which("nm"):
            syms = subprocess.run(["nm", "-C", str(exe)], capture_output=True, text=True).stdout
            for bad in ("detailed_search_standard", "standard_TMscore", "TMalign", "Kabsch("):
                assert not any(bad in ln and " T " in ln for ln in syms.splitlines()), bad
        r = _mmap("search", mini["db"], mini["db"], tmp_path / "x.tsv", "--rev", "--rescore3d-legacy", check=False)
        assert r.returncode == 2
        assert "--rescore3d-legacy needs Foldseek TM-align" in r.stderr
    else:
        legacy = tmp_path / "legacy.tsv"
        _mmap("search", mini["db"], mini["db"], legacy, "--threads", "2", "--topk", "8", "--max-out", "8",
              "--rev", "--comp-bias", "--rescore3d-legacy")
        assert legacy.read_bytes() != out.read_bytes()


@needs_mmap
@pytest.mark.parametrize("vec3d", [False, True])
def test_mmap_matches_numpy_reference(mini, tmp_path, vec3d):
    """Kernel lrLDDT / TM_ms columns match the reference on the same paths."""
    out, aln = tmp_path / "hits.tsv", tmp_path / "aln.tsv"
    # fp32 Stage 2 so the dumped traceback is the one used for 3D scoring.
    _mmap("search", mini["db"], mini["db"], out, "--threads", "2", "--topk", "8", "--max-out", "8", "--prec", "fp32",
          "--rev", "--comp-bias", "--rescore3d", *(["--vec3d"] if vec3d else []),
          "--dump-aln", aln, "--dump-top", "8", "--no-exclude-self")
    rows, paths = _read_hits(out), _read_aln(aln)
    ents = mini["ents"]
    n = 0
    for key, path in paths.items():
        s, lr, tm = rows[key]
        if s <= 0.0 or len(path) < 3:
            continue
        qca, tca = ents[key[0]].ca, ents[key[1]].ca
        assert tm == pytest.approx(ref_tm_ms(path, qca, tca), abs=2e-5), key
        assert lr == pytest.approx(ref_lddt(path, qca, tca, True), abs=2e-5), key
        n += 1
    assert n >= 4


@needs_all
def test_gotoh_kernel_matches_numpy_reference(mini, tmp_path):
    """sw_gotoh_t548_aln (align_pairs / multimer path) runs MIT --rescore3d with the same definitions."""
    ents = list(mini["ents"].values())
    pairs = [(a.name, b.name) for a in ents for b in ents if a.name != b.name]
    cb = mini["dir"] / "pairs.coords.bin"
    fb = mini["dir"] / "pairs.feat.bin"
    if not cb.exists():
        from zerop.io import write_coords_bin, write_feat_bin
        write_coords_bin(cb, ents)
        write_feat_bin(fb, ents)
    aln = tmp_path / "aln.tsv"
    hits = search_mod.align_pairs(cb, fb, pairs, rescore3d=True, dump_aln=aln)
    paths = _read_aln(aln)
    n = 0
    for h in hits:
        path = paths.get((h.query, h.target))
        if path is None or h.score <= 0.0 or len(path) < 3:
            continue
        qca, tca = mini["ents"][h.query].ca, mini["ents"][h.target].ca
        assert h.tm == pytest.approx(ref_tm_ms(path, qca, tca), abs=2e-5)
        assert h.lddt == pytest.approx(ref_lddt(path, qca, tca, True), abs=2e-5)
        n += 1
    assert n >= 2
    seq_only = search_mod.align_pairs(cb, fb, pairs[:2], rescore3d=False)
    assert all(h.lddt is None for h in seq_only)


def test_python_and_cli_forward_mit_and_legacy_flags(monkeypatch, tmp_path):
    calls = []

    def fake_run(name, args, **kw):
        calls.append([str(a) for a in args])
        Path(args[3]).write_text("")
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(kernels, "run", fake_run)
    monkeypatch.setattr(kernels, "has_tmalign", lambda name: False)
    monkeypatch.setattr(kernels, "has_rescore3d", lambda name: True)
    search_mod.search_to_file("q", "t", "o.tsv")
    assert "--rescore3d" in calls[-1] and "--rescore3d-legacy" not in calls[-1]
    search_mod.search_to_file("q", "t", "o.tsv", rescore3d="legacy", tm_fast1=True)
    assert "--rescore3d-legacy" in calls[-1] and "--tm-fast1" in calls[-1]
    cli.main(["search", "q", "t", "-o", "o.tsv", "--rescore3d", "legacy"])
    assert "--rescore3d-legacy" in calls[-1]
    cli.main(["search", "q", "t", "-o", "o.tsv"])
    assert "--rescore3d" in calls[-1]
    with pytest.raises(ValueError):
        search_mod.search_to_file("q", "t", "o.tsv", rescore3d="mit")


@needs_mmap
def test_bnb_exact_is_exact_for_mit_score(mini, tmp_path):
    base, bnb = tmp_path / "base.tsv", tmp_path / "bnb.tsv"
    common = ["--threads", "2", "--topk", "8", "--max-out", "2", "--rev", "--comp-bias", "--rescore3d", "--no-exclude-self"]
    _mmap("search", mini["db"], mini["db"], base, *common)
    _mmap("search", mini["db"], mini["db"], bnb, *common, "--bnb-exact")
    assert bnb.read_bytes() == base.read_bytes()


# ---------------------------------------------------------------------------------------------
# Reference-data tests (exp_v2_bench / exp_fp_stage3 on this host)
# ---------------------------------------------------------------------------------------------
PARITY = V2 / "cpu" / "parity"
needs_probe64 = pytest.mark.skipif(not (PARITY / "v2m1.tsv").exists() or not (DBS / "scope_probe64_0p.meta").exists(),
                                   reason="exp_v2_bench probe64 references not on this host")


def _gpu_bin():
    try:
        return kernels.find_kernel("sw_fast_0p_gpu")
    except kernels.KernelNotFound:
        return None


def _idle_gpu():
    if _gpu_bin() is None or shutil.which("nvidia-smi") is None:
        return None
    want = os.environ.get("ZEROP_TEST_GPU")
    if want is not None:
        return int(want)
    r = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True)
    if r.returncode:
        return None
    for line in r.stdout.splitlines():
        i, mem, util = (int(x) for x in line.split(","))
        if mem < 500 and util < 10:
            return i
    return None


needs_gpu = pytest.mark.skipif(_idle_gpu() is None, reason="no sw_fast_0p_gpu binary or idle GPU")


def _tsv_cols(path):
    d = {}
    for line in Path(path).read_text().splitlines():
        p = line.split("\t")
        d[(p[0], p[1])] = (float(p[2]), float(p[3]), float(p[4]))
    return d


def _parity(cpu_path, gpu_path):
    a, b = _tsv_cols(cpu_path), _tsv_cols(gpu_path)
    common = sorted(set(a) & set(b))
    A = np.array([a[k] for k in common]); B = np.array([b[k] for k in common])

    def ranks(d):
        by = {}
        for (q, t), v in d.items():
            by.setdefault(q, []).append((-v[0], t))
        return {q: [t for _, t in sorted(v)] for q, v in by.items()}

    ra, rb = ranks(a), ranks(b)
    return dict(
        n_cpu=len(a), n_gpu=len(b), n_common=len(common),
        max_abs_score=float(np.abs(A[:, 0] - B[:, 0]).max()),
        max_rel_score=float((np.abs(A[:, 0] - B[:, 0]) / np.maximum(np.abs(B[:, 0]), 1e-6)).max()),
        max_abs_lrlddt=float(np.abs(A[:, 1] - B[:, 1]).max()),
        max_abs_tm=float(np.abs(A[:, 2] - B[:, 2]).max()),
        top1_agree=float(np.mean([ra[q][0] == rb[q][0] for q in ra])),
        top10_agree=float(np.mean([ra[q][:10] == rb[q][:10] for q in ra])),
        top10_set_agree=float(np.mean([set(ra[q][:10]) == set(rb[q][:10]) for q in ra])),
    )


@needs_mmap
@needs_probe64
@pytest.mark.parametrize("vec3d", [False, True])
def test_cpu_probe64_preserves_candidates_and_lrlddt(tmp_path, vec3d):
    out = tmp_path / "cpu.tsv"
    _mmap("search", DBS / "scope_probe64_0p", DBS / "scope_target_0p", out, "--threads", "8", *PROBE_FLAGS,
          "--rescore3d", *(["--vec3d"] if vec3d else []))
    ref = PARITY / ("v2m1_vec.tsv" if vec3d else "v2m1.tsv")
    p = _parity(out, ref)
    _receipt(f"cpu_probe64_vs_v2_{'vec3d' if vec3d else 'scalar'}", dict(reference=str(ref), **p))
    assert p["n_common"] == p["n_cpu"] == p["n_gpu"] == 64000
    assert p["max_abs_lrlddt"] == 0.0


@needs_mmap
@needs_probe64
@needs_gpu
def test_gpu_probe64_legacy_byte_identical_and_cpu_gpu_parity(tmp_path):
    gpu, gbin = _idle_gpu(), _gpu_bin()
    has_tm = subprocess.run([str(gbin), "--has-tmalign"], capture_output=True, text=True)
    if has_tm.stdout.strip() != "1":
        pytest.skip("GPU --rescore3d-legacy needs a -DZEROP_WITH_TMALIGN=ON build")
    g_mit, g_leg, c_mit = tmp_path / "gpu_mit.tsv", tmp_path / "gpu_legacy.tsv", tmp_path / "cpu_mit.tsv"
    q, t = DBS / "scope_probe64_0p", DBS / "scope_target_0p"
    subprocess.run([str(gbin), "search", str(q), str(t), str(g_mit), *PROBE_FLAGS, "--rescore3d", "--gpu", str(gpu)],
                   check=True, capture_output=True)
    subprocess.run([str(gbin), "search", str(q), str(t), str(g_leg), *PROBE_FLAGS, "--rescore3d-legacy", "--gpu", str(gpu)],
                   check=True, capture_output=True)
    _mmap("search", q, t, c_mit, "--threads", "8", *PROBE_FLAGS, "--rescore3d")
    res = dict(gpu_legacy_vs_v2_mode0=g_leg.read_bytes() == (PARITY / "gpu_m0.tsv").read_bytes(),
               cpu_vs_gpu=_parity(c_mit, g_mit))
    _receipt("gpu_probe64", res)
    assert res["gpu_legacy_vs_v2_mode0"]
    p = res["cpu_vs_gpu"]
    assert p["n_common"] == p["n_cpu"] == p["n_gpu"] == 64000
    assert p["max_abs_tm"] < 1e-5 and p["max_abs_lrlddt"] < 1e-5
    assert p["top1_agree"] == 1.0 and p["top10_set_agree"] == 1.0


# ---------------------------------------------------------------------------------------------
# Full reproduction (ZEROP_STAGE3_FULL=1)
# ---------------------------------------------------------------------------------------------
needs_full = pytest.mark.skipif(not FULL, reason="set ZEROP_STAGE3_FULL=1")


def _gpu_rescore3d(task, out_tsv, tmp_path):
    gbin, gpu = _gpu_bin(), _idle_gpu()
    prefix = tmp_path / f"{task['name']}_csr3d"
    cmd = [str(gbin), "rescore3d", str(task["qdb"]), str(task["tdb"]), str(task["csr"]), str(prefix),
           "--out-tsv", str(out_tsv), "--top-k", str(task["top_k"]), "--max-out", str(task["max_out"]),
           "--aa-weight", "1.4", "--cos-scale", "55", "--cos-shift", str(task["cos_shift"]),
           "--gap-open", "21.0", "--gap-extend", "2.1", "--csls", "0.0", "--comp-bias", "--gpu", str(gpu)]
    t0 = time.time()
    subprocess.run(cmd, check=True, capture_output=True)
    return time.time() - t0


@needs_full
@needs_gpu
def test_gpu_holm100_retrieval(tmp_path):
    ref = FP / "runs" / "holm100" / "m5_sw_x_sqrt_tmirls2_lrlddt.tsv"
    if not ref.exists():
        pytest.skip("exp_fp_stage3 Holm-100 reference not on this host")
    task = dict(name="holm100", qdb=STUDY / "v2_clean/q115_termtrim_0p", tdb=STUDY / "pdb_db/pdb_0p_pdb100",
                csr=STUDY / "results/pdb100_diag/q115_termtrim_tau152_csr", top_k=500, max_out=500, cos_shift=-20.0)
    out = tmp_path / "holm.tsv"
    wall = _gpu_rescore3d(task, out, tmp_path)
    sys.path.insert(0, str(FP))
    sys.path.insert(0, str(STUDY / "exp_qcontact"))
    import eval_fp  # read-only reuse of the study's Holm-100 evaluator
    ev = eval_fp.eval_holm100(out)
    res = dict(wall_s=round(wall, 2), same=ev["same_R1_5_10_50_any"], exact=ev["exact_R1_5_10_50_any"])
    _receipt("gpu_holm100", res)
    assert np.all(np.array(res["same"]) >= [71, 82, 85, 90, 93])
    assert np.all(np.array(res["exact"]) >= [29, 50, 55, 67, 68])


@needs_full
@needs_gpu
def test_gpu_scope_q250_k200_retrieval(tmp_path):
    csr = STUDY / "exp_qcontact/csr/scope_s2"
    if not Path(str(csr) + ".offsets.u64").exists() and not any(csr.parent.glob("scope_s2*")):
        pytest.skip("SCOPe Stage-2 CSR not on this host")
    task = dict(name="scope_k200", qdb=DBS / "scope_target_0p", tdb=DBS / "scope_target_0p", csr=csr,
                top_k=200, max_out=200, cos_shift=-22.0)
    out = tmp_path / "scope.tsv"
    wall = _gpu_rescore3d(task, out, tmp_path)
    sys.path.insert(0, str(STUDY / "exp_qcontact"))
    import eval_all
    ev = eval_all.eval_panel("scope", out)
    res = dict(wall_s=round(wall, 2), roc1=ev["roc1"], roc5=ev["roc5"], n_queries=ev["n_queries"])
    _receipt("gpu_scope_q250_k200", res)
    assert ev["n_queries"] == 250
    assert np.all((0 <= np.array(ev["roc1"])) & (np.array(ev["roc1"]) <= 1))
    assert np.all((0 <= np.array(ev["roc5"])) & (np.array(ev["roc5"]) <= 1))


@needs_full
@needs_mmap
@needs_gpu
def test_cpu_gpu_parity_scope_q250_k1000(tmp_path):
    q, t = DBS / "scope_probe250_0p", DBS / "scope_target_0p"
    if not (Path(str(q) + ".meta")).exists():
        pytest.skip("scope_probe250_0p not on this host")
    gpu, gbin = _idle_gpu(), _gpu_bin()
    g, c, cv = tmp_path / "gpu.tsv", tmp_path / "cpu.tsv", tmp_path / "cpu_vec3d.tsv"
    subprocess.run([str(gbin), "search", str(q), str(t), str(g), *PROBE_FLAGS, "--rescore3d", "--gpu", str(gpu)],
                   check=True, capture_output=True)
    _mmap("search", q, t, c, "--threads", "8", *PROBE_FLAGS, "--rescore3d")
    _mmap("search", q, t, cv, "--threads", "8", *PROBE_FLAGS, "--rescore3d", "--vec3d")
    p, pv = _parity(c, g), _parity(cv, g)
    _receipt("cpu_gpu_parity_scope_q250_k1000", dict(cpu_scalar_vs_gpu=p, cpu_vec3d_vs_gpu=pv))
    for x in (p, pv):
        assert x["n_common"] == x["n_cpu"] == x["n_gpu"]
        assert x["max_abs_tm"] < 1e-5
        assert x["top1_agree"] == 1.0 and x["top10_set_agree"] == 1.0
    # Scalar CPU lDDT uses the GPU's summation order; the AVX2 CSR lDDT (--vec3d) sums in a different
    # order (exp_v2_bench probe64 receipt: 1.55e-4), so it gets a looser bound.
    assert p["max_abs_lrlddt"] < 1e-5
    assert pv["max_abs_lrlddt"] < 1e-3


@pytest.mark.skipif(not TIMING, reason="set ZEROP_STAGE3_TIMING=1")
@needs_mmap
def test_cpu_warm_16thread_timing_scope_q250_k1000(tmp_path):
    q, t = DBS / "scope_probe250_0p", DBS / "scope_target_0p"
    if not (Path(str(q) + ".meta")).exists():
        pytest.skip("scope_probe250_0p not on this host")
    env = dict(os.environ, OMP_NUM_THREADS="16")
    args = ["search", q, t, tmp_path / "o.tsv", "--threads", "16", "--topk", "1000", "--max-out", "1000",
            "--csls", "0.0", "--aa-weight", "1.4", "--rev", "--comp-bias", "--rescore3d", "--vec3d"]
    _mmap(*args, env=env)  # warm-up (page cache)
    ms, load = [], []
    for _ in range(3):
        load.append(os.getloadavg()[0])
        t0 = time.perf_counter()
        _mmap(*args, env=env)
        ms.append(1000.0 * (time.perf_counter() - t0) / 250.0)
    res = dict(ms_per_query_runs=[round(x, 3) for x in ms], ms_per_query_median=round(statistics.median(ms), 3),
               load1_before_runs=[round(x, 2) for x in load], ncpu=os.cpu_count(),
               reference_ms_per_query=11.47)
    _receipt("cpu_timing_scope_q250_k1000_16t", res)
    # Generous bound: the reference is 11.47 ms/q on an idle host; shared hosts run slower.
    assert res["ms_per_query_median"] < 25.0
