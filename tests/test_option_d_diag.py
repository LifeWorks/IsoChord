"""CPU diag, compact reconstruction and DIAGIDX1 compatibility."""
from pathlib import Path
import shutil
import struct
import subprocess

import numpy as np
import pytest

from zerop.features import featurize
from zerop.io import Entry, write_coords_bin, write_feat_bin
from zerop.kernels import KernelNotFound, find_kernel, has_tmalign
from test_stage1_diag_gpu import DB, oracle_scores


@pytest.fixture(scope="module")
def mmap_bin():
    try:
        return find_kernel("sw_fast_0p_mmap")
    except KernelNotFound as exc:
        pytest.skip(str(exc))


def run(exe, *args, check=True):
    result = subprocess.run([exe, *map(str, args)], capture_output=True, text=True)
    if check:
        assert result.returncode == 0, result.stderr
    return result


@pytest.fixture(scope="module")
def dbs(mmap_bin, tmp_path_factory):
    root = tmp_path_factory.mktemp("option_d")
    full, compact, raw = (root / p for p in ("full", "compact", "raw"))
    entries = []
    rng = np.random.default_rng(4)
    for k, length in enumerate((2, 3, 4, 8, 12, 22, 38, 44, 76, 28, 35, 61)):
        ca = rng.uniform(-0.8, 0.8, (length, 3))
        ca[:, 0] += 3.7 * np.arange(length)
        ca *= 0.99
        ca = ca.round(3).astype(np.float32)
        if k == 8:
            # A distance tie at the K cutoff with more than 16 candidate columns.
            ca = (np.resize(np.array([0.0, 3.8], dtype=np.float32), (length, 1)) *
                  np.array([1, 0, 0], dtype=np.float32))
        if k == 2:
            ca[0, 2] = np.nan
        if k == 10:
            ca[12:] += 50
        distance = np.linalg.norm(np.diff(ca.astype(np.float64), axis=0), axis=1)
        seg = (1 + np.cumsum(np.r_[False, ~((distance > 2.5) & (distance < 4.5))])).astype(np.int32)
        if k == 7:
            # Source chain boundary at a peptide-like CA distance.
            seg[15:] += 1
        bb = np.zeros((length, 3, 3), dtype=np.float32)
        bb[:, 1] = ca
        seq = "".join(rng.choice(list("ARND"), length))
        entries.append(Entry(f"d{k:02}", ca, seq, featurize(bb, seg), seg))
    coords, features = root / "coords", root / "features"
    write_coords_bin(coords, entries)
    write_feat_bin(features, entries)
    run(mmap_bin, "createdb", coords, features, "none", full)
    np.concatenate([e.seg for e in entries]).astype("<i4").tofile(f"{full}.seg_i32")
    run(mmap_bin, "compressca", full, f"{compact}.ca_d16", "--verify")
    for ext in ("meta", "aa"):
        for prefix in (compact, raw):
            shutil.copyfile(f"{full}.{ext}", f"{prefix}.{ext}")
    for ext in ("ca", "seg_i32"):
        shutil.copyfile(f"{full}.{ext}", f"{raw}.{ext}")
    names = root / "queries"
    names.write_text("d05\nd07\nd10\n")
    return full, compact, raw, names


def build(exe, prefix, width=256):
    path = Path(f"{prefix}.{width}.diagidx")
    run(exe, "builddiag", prefix, path, "--diag-d", width, "--threads", 2)
    return path


def search(exe, queries, prefix, index, out, *flags, width=256, check=True):
    return run(exe, "search", queries, prefix, out, "--threads", 2, "--stage1-mode", "diag",
               "--diag-index", index, "--diag-d", width, *flags, check=check)


@pytest.mark.parametrize("width", [256, 512])
def test_cpu_diag_numpy_and_index_roundtrip(mmap_bin, dbs, tmp_path, width):
    full, compact, raw, queries = dbs
    paths = [build(mmap_bin, p, width) for p in (full, compact, raw)]
    headers = [path.read_bytes() for path in paths]
    assert [struct.unpack_from("<I", h, 8)[0] for h in headers] == [1, 2, 2]
    assert headers[0][440:] == headers[1][440:] == headers[2][440:]
    db = DB(full)
    qids = [db.names.index(name) for name in queries.read_text().splitlines()]
    bands = ((0, 0), (0, 32))
    oracle, _, _ = oracle_scores(db, qids, 8, width, 1, 2, 3, 2.5, bands, 20261204, 10000)
    for reducer, band in (("top1", bands[0]), ("top2_b32", bands[1])):
        out = tmp_path / f"{reducer}.tsv"
        search(mmap_bin, queries, compact, paths[1], out, "--topk", db.n, "--stage1-only",
               "--no-exclude-self", "--diag-reducer", reducer, width=width)
        rows = {(q, t): float(score) for q, t, score in (row.split() for row in out.read_text().splitlines())}
        scores = np.array([[rows[db.names[q], t] for t in db.names] for q in qids], dtype=np.float32)
        np.testing.assert_array_equal(scores, oracle[band][0])


@pytest.mark.parametrize("query_mode,null", [("1bit", "gaussian"), ("ternary", "empirical")])
def test_compact_stage2_stage3(mmap_bin, dbs, tmp_path, query_mode, null):
    full, compact, _, queries = dbs
    full_index, compact_index = build(mmap_bin, full), build(mmap_bin, compact)
    a, b = tmp_path / "full.tsv", tmp_path / "compact.tsv"
    flags = ["--topk", 8, "--aa-weight", 1.4, "--rev", "--diag-query-mode", query_mode, "--diag-null", null]
    if has_tmalign():
        flags.append("--rescore3d")
    search(mmap_bin, queries, full, full_index, a, *flags)
    search(mmap_bin, queries, compact, compact_index, b, *flags)
    assert a.read_bytes() == b.read_bytes()
    rows = a.read_text().splitlines()
    assert len(rows) == 24
    assert len(rows[0].split("\t")) == (5 if has_tmalign() else 3)


def test_compact_bindings_and_alias(mmap_bin, dbs, tmp_path):
    full, compact, _, queries = dbs
    idx = build(mmap_bin, compact)
    out = tmp_path / "out.tsv"
    mismatch = search(mmap_bin, queries, compact, build(mmap_bin, full), out, check=False)
    assert mismatch.returncode and "feature-bound diag index requires" in mismatch.stderr

    copied = tmp_path / "copied"
    for ext in ("meta", "aa"):
        shutil.copyfile(f"{compact}.{ext}", f"{copied}.{ext}")
    coords = Path(f"{copied}.ca")
    shutil.copyfile(f"{compact}.ca_d16", coords)
    search(mmap_bin, queries, copied, idx, out, "--stage1-only")
    for corrupt in (coords, Path(f"{copied}.aa")):
        data = corrupt.read_bytes()
        corrupt.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
        mismatch = search(mmap_bin, queries, copied, idx, out, check=False)
        assert mismatch.returncode and "fingerprint mismatch" in mismatch.stderr
        corrupt.write_bytes(data)
    corrupt_index = tmp_path / "corrupt.diagidx"
    data = bytearray(idx.read_bytes())
    codes_offset, = struct.unpack_from("<Q", data, 136)
    data[codes_offset] ^= 1
    corrupt_index.write_bytes(data)
    mismatch = search(mmap_bin, queries, copied, corrupt_index, out, check=False)
    assert mismatch.returncode and "payload checksum mismatch" in mismatch.stderr
    Path(f"{copied}.feat_u8").touch()
    mismatch = search(mmap_bin, queries, copied, idx, out, check=False)
    assert mismatch.returncode and "both be present" in mismatch.stderr


def test_cpu_empirical_ternary_numpy(mmap_bin, dbs, tmp_path):
    from statistics import NormalDist
    from test_stage1_diag_gpu import diagonal_score, nwin, sign_matrix, windows_for

    full, compact, _, queries = dbs
    out = tmp_path / "empirical.tsv"
    search(mmap_bin, queries, compact, build(mmap_bin, compact), out,
           "--topk", 12, "--stage1-only", "--no-exclude-self",
           "--diag-query-mode", "ternary", "--diag-null", "empirical")
    db = DB(full)
    signs = sign_matrix(20261204, 256)[:440, :256]
    targets = [windows_for(db, i, 8, 256, 1, 3, signs)[0] for i in range(db.n)]
    sample = np.concatenate(targets, axis=0).T
    normal = NormalDist()
    tail = normal.cdf(-2.5)
    expected = {}
    for name in queries.read_text().splitlines():
        dom = db.doms[db.names.index(name)]
        offset, length = dom["res_off"], dom["L"]
        x = (db.feat[offset:offset + length].astype(np.float32) - 90) * db.rscale[offset:offset + length, None]
        starts = np.arange(nwin(length, 8, 2)) * 2
        windows = x[starts[:, None] + np.arange(8)].reshape(len(starts), 440)
        windows *= np.float32(1) / np.sqrt(np.float32(8 * 256))
        projected = np.zeros((len(windows), 256), dtype=np.float32)
        for k, column in enumerate(signs):
            projected += windows[:, k, None] * column
        threshold = 0.6120 * np.sqrt((projected.astype(np.float64) ** 2).mean(axis=1, keepdims=True))
        code = (projected > threshold).astype(np.float32) - (projected < -threshold)
        dims = (code != 0).sum(1)
        null_h = (dims[:, None] - code @ sample).astype(np.int32) // 2
        lut = np.zeros((len(code), 257), dtype=np.int32)
        for i, hist_input in enumerate(null_h):
            hist = np.bincount(hist_input, minlength=257)
            greater = 0
            for h, equal in enumerate(hist):
                p = (greater + 0.5 * equal + 0.5) / (len(hist_input) + 1)
                if p >= tail:
                    break
                lut[i, h] = round((-normal.inv_cdf(p) - 2.5) * 256)
                greater += equal
        for tid, target in enumerate(targets):
            h = (dims[:, None] - code @ target.T).astype(np.int32) // 2
            weights = lut[np.arange(len(code))[:, None], h]
            offset_q = max(length - 8, 0)
            bins = np.zeros(offset_q + max(db.doms[tid]["L"] - 8, 0) + 1, dtype=np.int64)
            idx = 3 * np.arange(len(target))[None, :] - starts[:, None] + offset_q
            np.add.at(bins, idx, weights)
            expected[name, db.names[tid]] = diagonal_score(bins, 0, 32) / 256
    rows = {(q, t): np.float32(score) for q, t, score in (line.split() for line in out.read_text().splitlines())}
    assert rows == expected


def test_gpu_and_cpu_read_each_others_compact_index(mmap_bin, dbs, tmp_path):
    from test_stage1_diag_gpu import read_stage1_csr, runtime_gpu_bin

    gpu = runtime_gpu_bin()
    full, compact, _, queries = dbs
    gallery = DB(full)
    gpu_index = tmp_path / "cuda.diagidx"
    run(gpu, "build-diag-index", compact, gpu_index, "--diag-d", 256)
    cpu_index = build(mmap_bin, compact)
    cpu_codes = cpu_index.read_bytes()
    gpu_codes = gpu_index.read_bytes()
    begin, = struct.unpack_from("<Q", cpu_codes, 136)
    end, = struct.unpack_from("<Q", cpu_codes, 160)
    assert cpu_codes[begin:end] == gpu_codes[begin:end]
    cpu = tmp_path / "cpu.tsv"
    search(mmap_bin, queries, compact, gpu_index, cpu, "--topk", 12, "--stage1-only",
           "--diag-query-mode", "ternary", "--diag-null", "empirical")
    csr = tmp_path / "gpu"
    run(gpu, "search", queries, compact, "none", "--stage1-mode", "diag", "--diag-index", cpu_index,
        "--diag-d", 256, "--topk", 12, "--stage1-only", "--out-bin", csr,
        "--diag-query-mode", "ternary", "--diag-null", "empirical")
    qids, offsets, tids, scores, _ = read_stage1_csr(csr)
    cuda_rows = {}
    for q, start, end in zip(qids, offsets[:-1], offsets[1:]):
        for i in range(start, end):
            cuda_rows[gallery.names[q], gallery.names[tids[i]]] = scores[i]
    cpu_rows = {(q, t): np.float32(s) for q, t, s in (line.split() for line in cpu.read_text().splitlines())}
    assert cpu_rows == cuda_rows
