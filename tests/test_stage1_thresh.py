"""Tests for uncapped nested-threshold Stage-1 candidate admission."""
from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import numpy as np
import pytest

from zerop import kernels
from zerop.io import Entry
from zerop.search import createdb, featurize_files, search_to_file

DATA = Path(__file__).resolve().parent / "data"
PDBS = sorted(DATA.glob("*.ent"))
TARGET_INDEX = {p.stem: i for i, p in enumerate(PDBS)}


def _have_mmap():
    try:
        kernels.find_kernel("sw_fast_0p_mmap")
        return True
    except kernels.KernelNotFound:
        return False


needs_mmap = pytest.mark.skipif(not _have_mmap(), reason="sw_fast_0p_mmap not built")


@pytest.fixture(scope="module")
def mini_db(tmp_path_factory):
    td = tmp_path_factory.mktemp("stage1_thresh_db")
    ents = featurize_files(PDBS, workers=1)
    return createdb(ents, td / "db")


def _run_search(q, t, out, *args, check=True):
    exe = kernels.find_kernel("sw_fast_0p_mmap")
    return subprocess.run([str(exe), "search", str(q), str(t), str(out), "--threads", "2",
                           *map(str, args)], capture_output=True, text=True, check=check)


def _query_input(tmp_path, single_query):
    if not single_query:
        return None, [p.stem for p in PDBS]
    qlist = tmp_path / "one_query.txt"
    qlist.write_text(PDBS[0].stem + "\n")
    return qlist, [PDBS[0].stem]


def _read_pre3d_s1(path):
    rows = []
    for ln in path.read_text().splitlines():
        c = ln.split("\t")
        assert len(c) == 8
        rows.append((c[0], c[1], float(c[7])))
    return rows


def _expected_nested(rows, thresh, min_k, max_k):
    by_q = {}
    for q, t, s in rows:
        by_q.setdefault(q, []).append((t, s))
    expected = {}
    for q, vals in by_q.items():
        ranked = sorted(vals, key=lambda x: (-x[1], TARGET_INDEX[x[0]]))
        limit = len(ranked) if max_k == 0 else min(max_k, len(ranked))
        got = []
        for rank, (t, s) in enumerate(ranked[:limit], start=1):
            if not (rank <= min_k or s >= thresh):
                break
            got.append(t)
        expected[q] = got
    return expected


def _hits_by_query(path, qnames):
    got = {q: [] for q in qnames}
    for ln in path.read_text().splitlines():
        if not ln.strip():
            continue
        q, t = ln.split("\t")[:2]
        got[q].append(t)
    return got


@needs_mmap
@pytest.mark.parametrize("args", [
    ["--stage1-min-k", "1"],
    ["--stage1-max-k", "1"],
    ["--stage1-thresh", "0", "--stage1-min-k", "-1"],
    ["--stage1-thresh", "0", "--stage1-max-k", "-1"],
    ["--stage1-thresh", "0", "--stage1-min-k", "3", "--stage1-max-k", "2"],
    ["--stage1-thresh", "0", "--topk", "5"],
    ["--stage1-thresh", "0", "--cands-tsv", "cands.tsv"],
    ["--stage1-thresh", "nan"],
    ["--stage1-thresh", "inf"],
    ["--stage1-thresh", "abc"],
])
def test_invalid_stage1_cli_combinations_exit_nonzero(tmp_path, mini_db, args):
    r = _run_search(mini_db, mini_db, tmp_path / "o.tsv", *args, check=False)
    assert r.returncode != 0
    assert "ERROR:" in r.stderr


@needs_mmap
@pytest.mark.parametrize("single_query", [False, True])
def test_nested_stage1_threshold_matches_pre3d_reference(tmp_path, mini_db, single_query):
    q_arg, qnames = _query_input(tmp_path, single_query)
    if q_arg is None:
        q_arg = mini_db
    n = len(PDBS)
    base_pre = tmp_path / "base_pre3d.tsv"
    _run_search(q_arg, mini_db, tmp_path / "base_hits.tsv",
                "--topk", n, "--max-out", n, "--rev", "--no-exclude-self",
                "--sort-hits", "0", "--dump-pre3d", base_pre)
    rows = _read_pre3d_s1(base_pre)
    assert rows
    scores = sorted({s for _, _, s in rows})
    low = scores[0] - 0.01
    high = scores[-1] + 0.01
    mid = (scores[0] + scores[-1]) / 2.0
    cases = [
        (low, 0, 0),
        (mid, 0, 0),
        (high, 2, 0),
        (low, 0, 3),
        (mid, 1, 2),
    ]

    for case_i, (thresh, min_k, max_k) in enumerate(cases):
        expected = _expected_nested(rows, thresh, min_k, max_k)
        out = tmp_path / f"hits_{case_i}.tsv"
        timing = tmp_path / f"timing_{case_i}.json"
        _run_search(q_arg, mini_db, out,
                    "--stage1-thresh", repr(thresh),
                    "--stage1-min-k", min_k, "--stage1-max-k", max_k,
                    "--rev", "--no-exclude-self", "--sort-hits", "0",
                    "--timing-json", timing)
        assert _hits_by_query(out, qnames) == {q: expected.get(q, []) for q in qnames}
        tjson = json.loads(timing.read_text())
        mean_expected = sum(len(expected.get(q, [])) for q in qnames) / len(qnames)
        assert tjson["stage1_thresh_enabled"] is True
        assert tjson["stage1_thresh"] == pytest.approx(float(np.float32(thresh)))
        assert tjson["stage1_min_k"] == min_k
        assert tjson["stage1_max_k"] == max_k
        assert tjson["topk"] == 0
        assert tjson["max_out"] == 0
        assert tjson["mean_stage1_cands_per_query"] == pytest.approx(mean_expected)
        assert tjson["mean_emitted_per_query"] == pytest.approx(mean_expected)


@needs_mmap
@pytest.mark.parametrize("single_query", [False, True])
def test_empty_stage1_candidate_set_is_clean(tmp_path, mini_db, single_query):
    q_arg, qnames = _query_input(tmp_path, single_query)
    if q_arg is None:
        q_arg = mini_db
    out = tmp_path / "empty.tsv"
    timing = tmp_path / "empty.json"
    _run_search(q_arg, mini_db, out,
                "--stage1-thresh", "2.0", "--stage1-min-k", "0", "--stage1-max-k", "0",
                "--rev", "--no-exclude-self", "--timing-json", timing)
    assert out.read_text() == ""
    tjson = json.loads(timing.read_text())
    assert tjson["n_queries"] == len(qnames)
    assert tjson["mean_stage1_cands_per_query"] == 0
    assert tjson["mean_emitted_per_query"] == 0
    assert tjson["total_pairs"] == 0


@needs_mmap
def test_uncapped_stage1_admits_more_than_4096_in_multiquery_path(tmp_path):
    n_entries = 4500
    length = 5
    ca = np.column_stack([np.arange(length, dtype=np.float32) * 3.8,
                          np.zeros(length, np.float32), np.zeros(length, np.float32)])
    feat = np.zeros((length, 55), dtype=np.float32)
    feat[:, 0] = 1.0
    vec = np.zeros(512, dtype=np.float32)
    vec[0] = 1.0
    seg = np.zeros(length, dtype=np.int32)
    entries = [Entry(f"t{i:04d}", ca.copy(), "A" * length, feat.copy(), seg.copy(), vec.copy())
               for i in range(n_entries)]
    db = createdb(entries, tmp_path / "large_db")
    qlist = tmp_path / "two_queries.txt"
    qlist.write_text("t0000\nt0001\n")
    out = tmp_path / "large_hits.tsv"
    timing = tmp_path / "large_timing.json"
    _run_search(qlist, db, out,
                "--stage1-thresh", "-1.0", "--stage1-min-k", "0", "--stage1-max-k", "0",
                "--rev", "--no-exclude-self", "--sort-hits", "0", "--timing-json", timing)
    tjson = json.loads(timing.read_text())
    assert tjson["mean_stage1_cands_per_query"] == n_entries
    assert tjson["mean_emitted_per_query"] > 4100
    assert tjson["max_out"] == 0
    assert len(out.read_text().splitlines()) == 2 * n_entries


@needs_mmap
def test_stage1_threshold_gate_skip_parity_and_pre3d_s1(tmp_path, mini_db):
    pre = tmp_path / "pre3d.tsv"
    _run_search(mini_db, mini_db, tmp_path / "pre_hits.tsv",
                "--stage1-thresh", "-2.0", "--rev", "--no-exclude-self",
                "--dump-pre3d", pre)
    lines = pre.read_text().splitlines()
    assert lines
    for ln in lines:
        c = ln.split("\t")
        assert len(c) == 8
        assert math.isfinite(float(c[7]))

    if not kernels.has_rescore3d():
        pytest.skip("kernel without --rescore3d")
    outs = []
    for skip in (False, True):
        out = tmp_path / f"gate_{skip}.tsv"
        args = ["--stage1-thresh", "-2.0", "--rev", "--rescore3d", "--no-exclude-self",
                "--gate-enable", "--gate-mode", "sqrt_minl", "--gate-thresh", "2.0"]
        if skip:
            args.append("--skip-rev-early")
        _run_search(mini_db, mini_db, out, *args)
        outs.append(out.read_bytes())
    assert outs[0] == outs[1]


@needs_mmap
def test_cands_tsv_pre3d_stage1_score_is_zero(tmp_path, mini_db):
    q = PDBS[0].stem
    cands = tmp_path / "cands.tsv"
    cands.write_text("".join(f"{q}\t{p.stem}\n" for p in PDBS[:3]))
    pre = tmp_path / "cands_pre3d.tsv"
    _run_search(mini_db, mini_db, tmp_path / "cands_hits.tsv",
                "--cands-tsv", cands, "--topk", 3, "--max-out", 3,
                "--rev", "--dump-pre3d", pre)
    rows = _read_pre3d_s1(pre)
    assert len(rows) == 3
    assert all(s == 0.0 for _, _, s in rows)


@needs_mmap
def test_search_to_file_stage1_thresh_defaults_to_uncapped_output(tmp_path, mini_db):
    out = tmp_path / "python_thresh.tsv"
    search_to_file(mini_db, mini_db, out, threads=2, rescore3d=False,
                   stage1_thresh=-2.0, extra=("--no-exclude-self",))
    lines = out.read_text().splitlines()
    assert len(lines) == len(PDBS) * len(PDBS)

    capped = tmp_path / "python_thresh_capped.tsv"
    search_to_file(mini_db, mini_db, capped, threads=2, rescore3d=False,
                   stage1_thresh=-2.0, max_out=2, extra=("--no-exclude-self",))
    assert len(capped.read_text().splitlines()) == 2 * len(PDBS)


@needs_mmap
def test_stage1_thresh_neg_inf_fallback_and_timing_precision(tmp_path, mini_db):
    from zerop.calibrate import calibrate_joint_cascade

    # Infeasible CRC fallback sets lambda1=-inf; search_to_file must execute cleanly.
    s = np.ones((1, 1), dtype=np.float32)
    cal = calibrate_joint_cascade(s, s, np.zeros((1, 1), dtype=np.int32), [[0]], [(-math.inf, -math.inf)], alpha=0.0)
    assert cal["full_set_fallback"] and cal["lambda1"] == -math.inf

    out_fb = tmp_path / "fallback.tsv"
    timing_fb = tmp_path / "fallback.json"
    search_to_file(mini_db, mini_db, out_fb, threads=2, rescore3d=False,
                   stage1_thresh=cal["lambda1"], extra=("--no-exclude-self", "--timing-json", str(timing_fb)))
    assert len(out_fb.read_text().splitlines()) == len(PDBS) * len(PDBS)
    tfb = json.loads(timing_fb.read_text())
    assert tfb["stage1_thresh"] == "-inf"

    # Finite stage1_thresh in timing JSON keeps 9-sig-fig float precision.
    exact_t = np.float32(0.123456791)
    timing_prec = tmp_path / "prec.json"
    _run_search(mini_db, mini_db, tmp_path / "prec.tsv",
                "--stage1-thresh", repr(float(exact_t)), "--rev", "--timing-json", timing_prec)
    assert json.loads(timing_prec.read_text())["stage1_thresh"] == pytest.approx(float(exact_t), rel=1e-9, abs=0.0)

    # Edge topk=0 and max-out=-1 remain accepted when not in --stage1-thresh mode.
    r_k0 = _run_search(mini_db, mini_db, tmp_path / "k0.tsv", "--topk", "0", "--max-out", "0", "--rev")
    assert r_k0.returncode == 0
    assert (tmp_path / "k0.tsv").read_text() == ""
    r_m1 = _run_search(mini_db, mini_db, tmp_path / "m1.tsv", "--topk", "2", "--max-out", "-1", "--rev")
    assert r_m1.returncode == 0 and len((tmp_path / "m1.tsv").read_text().splitlines()) > 0


@needs_mmap
def test_search_to_file_default_topk_mode_still_uses_topk_max_out(tmp_path, mini_db):
    out = tmp_path / "python_topk.tsv"
    search_to_file(mini_db, mini_db, out, topk=2, threads=2, rescore3d=False)
    lines = out.read_text().splitlines()
    assert 0 < len(lines) <= 2 * len(PDBS)
