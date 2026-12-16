"""Tests for runtime VNNI-256 dispatch and the conformal 1D->3D gate."""
from __future__ import annotations

import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

from zerop import kernels
from zerop.calibrate import calibrate_1d_gate
from zerop.search import Hit, createdb, featurize_files

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).resolve().parent / "data"
PDBS = sorted(DATA.glob("*.ent"))


def _have_mmap():
    try:
        kernels.find_kernel("sw_fast_0p_mmap")
        return True
    except kernels.KernelNotFound:
        return False


needs_mmap = pytest.mark.skipif(not _have_mmap(), reason="sw_fast_0p_mmap not built")


@pytest.fixture(scope="module")
def mini_db(tmp_path_factory):
    td = tmp_path_factory.mktemp("gate_vnni_db")
    ents = featurize_files(PDBS, workers=1)
    return createdb(ents, td / "db")


def _run_search(q, t, out, *args, check=True):
    exe = kernels.find_kernel("sw_fast_0p_mmap")
    return subprocess.run([str(exe), "search", str(q), str(t), str(out), "--threads", "2", "--topk", "8",
                           "--max-out", "8", *map(str, args)],
                          capture_output=True, text=True, check=check)


@needs_mmap
def test_self_test_and_vnni_probe():
    r = kernels.run("sw_fast_0p_mmap", ["--self-test"])
    assert "SELF_TEST_OK" in r.stdout
    probe = kernels.run("sw_fast_0p_mmap", ["--has-vnni256"]).stdout.strip()
    assert probe in ("0", "1")
    assert kernels.has_vnni256() is (probe == "1")
    assert kernels.has_vnni256("sw_fast_0p") is False


@needs_mmap
@pytest.mark.parametrize("rescore", [False, True])
def test_isa_avx2_vnni256_bit_parity(tmp_path, mini_db, rescore):
    if not kernels.has_vnni256():
        pytest.skip("host/build without VNNI-256")
    if rescore and not kernels.has_rescore3d():
        pytest.skip("kernel without --rescore3d")
    outs = []
    for isa in ("avx2", "vnni256"):
        out = tmp_path / f"{isa}_{rescore}.tsv"
        args = ["--rev", "--isa", isa, "--no-exclude-self"] + (["--rescore3d"] if rescore else [])
        _run_search(mini_db, mini_db, out, *args)
        outs.append(out.read_bytes())
    assert outs[0] == outs[1]


@needs_mmap
def test_isa_auto_resolves_concrete_isa_in_timing_json(tmp_path, mini_db):
    import json
    timing = tmp_path / "timing_auto.json"
    _run_search(mini_db, mini_db, tmp_path / "o.tsv", "--rev", "--isa", "auto", "--timing-json", timing)
    data = json.loads(timing.read_text())
    assert data["isa"] in ("avx2", "vnni256")
    expected = "vnni256" if kernels.has_vnni256() else "avx2"
    assert data["isa"] == expected


@needs_mmap
@pytest.mark.parametrize("rescore", [False, True])
def test_dump_pre3d_format_and_order(tmp_path, mini_db, rescore):
    if rescore and not kernels.has_rescore3d():
        pytest.skip("kernel without --rescore3d")
    out = tmp_path / "hits.tsv"
    pre = tmp_path / "pre.tsv"
    args = ["--rev", "--no-exclude-self", "--dump-pre3d", pre] + (["--rescore3d"] if rescore else [])
    _run_search(mini_db, mini_db, out, *args)
    lines = pre.read_text().splitlines()
    assert lines
    num = re.compile(r"^-?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$")
    order = [p.stem for p in PDBS]
    qindex = []
    for ln in lines:
        c = ln.split("\t")
        assert len(c) == 8
        assert num.match(c[4]) and num.match(c[5]), ln
        assert c[6] in ("0", "1")
        assert num.match(c[7])
        qindex.append(order.index(c[0]))
    assert qindex == sorted(qindex)


@needs_mmap
@pytest.mark.parametrize("args", [
    ["--rev", "--isa", "bad"],
    ["--rev", "--gate-enable"],
    ["--rev", "--gate-thresh", "1"],
    ["--rev", "--gate-mode", "raw"],
    ["--rev", "--gate-enable", "--gate-thresh", "nan"],
    ["--rev", "--gate-enable", "--gate-thresh", "1abc"],
    ["--rev", "--gate-enable", "--gate-thresh", "notanumber"],
    ["--rev", "--gate-enable", "--gate-thresh", "1", "--gate-mode", "bad"],
    ["--rev", "--gate-enable", "--gate-thresh", "1"],
    ["--rev", "--skip-rev-early"],
    ["--rev", "--rescore3d", "--gate-enable", "--gate-thresh", "1", "--t548-neg-3d"],
    ["--dump-pre3d", "x"],
    ["--rev", "--dump-pre3d", "x", "--gate-enable", "--gate-thresh", "1"],
])
def test_invalid_gate_isa_combinations_exit_nonzero(tmp_path, mini_db, args):
    if "--rescore3d" in args and not kernels.has_rescore3d():
        pytest.skip("kernel without --rescore3d")
    # Replace the relative pre3d path with a writable absolute one.
    args = [str(tmp_path / "pre.tsv") if x == "x" else x for x in args]
    r = _run_search(mini_db, mini_db, tmp_path / "o.tsv", *args, check=False)
    assert r.returncode != 0


@needs_mmap
@pytest.mark.parametrize("mode", ["raw", "sqrt_lq", "sqrt_minl", "ka_log"])
@pytest.mark.parametrize("comp_bias", [False, True])
@pytest.mark.parametrize("prec", ["int8", "fp32"])
def test_gate_skip_rev_early_bit_parity(tmp_path, mini_db, mode, comp_bias, prec):
    if not kernels.has_rescore3d():
        pytest.skip("kernel without --rescore3d")
    isas = ["avx2"] + (["vnni256"] if kernels.has_vnni256() else [])
    for isa in isas:
        # Choose a threshold that produces both accepted (self-hits) and rejected (non-self) hits.
        pre = tmp_path / f"pre_{mode}_{comp_bias}_{prec}_{isa}.tsv"
        base_args = ["--rev", "--no-exclude-self", "--prec", prec, "--isa", isa, "--dump-pre3d", pre]
        if comp_bias:
            base_args.append("--comp-bias")
        _run_search(mini_db, mini_db, tmp_path / f"b_{isa}.tsv", *base_args)
        stats = []
        for ln in pre.read_text().splitlines():
            c = ln.split("\t")
            if c[6] == "1":
                lq, lt, s1d = int(c[2]), int(c[3]), float(c[5])
                if mode == "raw":
                    stats.append(s1d)
                elif mode == "sqrt_lq":
                    stats.append(s1d / math.sqrt(lq))
                elif mode == "sqrt_minl":
                    stats.append(s1d / math.sqrt(min(lq, lt)))
                else:
                    stats.append(s1d - 3.0296597 * math.log(lq * lt))
        s_sorted = sorted(set(stats))
        assert len(s_sorted) >= 2
        threshold = repr(s_sorted[len(s_sorted) // 2])
        outs = []
        for skip in (False, True):
            out = tmp_path / f"g_{mode}_{comp_bias}_{prec}_{isa}_{skip}.tsv"
            timing = tmp_path / f"t_{mode}_{comp_bias}_{prec}_{isa}_{skip}.json"
            args = ["--rev", "--rescore3d", "--no-exclude-self", "--prec", prec, "--isa", isa,
                    "--gate-enable", "--gate-mode", mode, "--gate-thresh", threshold,
                    "--timing-json", timing]
            if skip:
                args.append("--skip-rev-early")
            if comp_bias:
                args.append("--comp-bias")
            if skip:
                args += ["--dump-aln", tmp_path / f"a_{mode}_{comp_bias}_{prec}_{isa}.tsv"]
            _run_search(mini_db, mini_db, out, *args)
            outs.append(out.read_bytes())
        assert outs[0] == outs[1]
        rows = [ln.split("\t") for ln in outs[0].decode().splitlines() if ln.strip()]
        assert any(float(r[2]) >= 0.0 for r in rows) and any(float(r[2]) < 0.0 for r in rows)


@needs_mmap
@pytest.mark.parametrize("mode", ["raw", "sqrt_lq", "sqrt_minl", "ka_log"])
def test_gate_negative_threshold_all_modes(tmp_path, mini_db, mode):
    if not kernels.has_rescore3d():
        pytest.skip("kernel without --rescore3d")
    outs = []
    for skip in (False, True):
        out = tmp_path / f"neg_{mode}_{skip}.tsv"
        args = ["--rev", "--rescore3d", "--no-exclude-self", "--gate-enable",
                "--gate-mode", mode, "--gate-thresh", "-5.5"] + (["--skip-rev-early"] if skip else [])
        _run_search(mini_db, mini_db, out, *args)
        outs.append(out.read_bytes())
    assert outs[0] == outs[1]


@needs_mmap
def test_gate_high_threshold_rejected_exact_tail_and_dump_aln(tmp_path, mini_db):
    import json
    if not kernels.has_rescore3d():
        pytest.skip("kernel without --rescore3d")
    pre = tmp_path / "pre_tail.tsv"
    _run_search(mini_db, mini_db, tmp_path / "b_tail.tsv", "--rev", "--no-exclude-self", "--dump-pre3d", pre)
    fwd_map = {(c[0], c[1]): float(c[4]) for c in (ln.split("\t") for ln in pre.read_text().splitlines())}

    out = tmp_path / "gated.tsv"
    aln = tmp_path / "aln.tsv"
    timing = tmp_path / "t.json"
    _run_search(mini_db, mini_db, out, "--rev", "--rescore3d", "--no-exclude-self",
                "--gate-enable", "--gate-thresh", "100000", "--skip-rev-early",
                "--dump-aln", aln, "--timing-json", timing)
    rows = [ln.split("\t") for ln in out.read_text().splitlines() if ln.strip()]
    assert rows and all(float(r[2]) < 0.0 for r in rows)
    for r in rows:
        F = max(0.0, fwd_map[(r[0], r[1])])
        expected_reject = min(-1e-7, -1.0 / (1.0 + 0.01 * F))
        assert float(r[2]) == pytest.approx(expected_reject, rel=1e-5, abs=1e-7)
    tjson = json.loads(timing.read_text())
    assert tjson["rev_skips"] > 0
    # Rejected hits are emitted with empty paths rather than traced garbage.
    for ln in aln.read_text().splitlines():
        if ln.strip():
            assert ln.rsplit("\t", 1)[-1] == ""


@needs_mmap
@pytest.mark.parametrize("comp_bias", [False, True])
def test_gate_skip_parity_single_query_path(tmp_path, mini_db, comp_bias):
    if not kernels.has_rescore3d():
        pytest.skip("kernel without --rescore3d")
    qlist = tmp_path / "one.txt"
    qlist.write_text(PDBS[0].stem + "\n")
    outs = []
    for skip in (False, True):
        out = tmp_path / f"q1_{comp_bias}_{skip}.tsv"
        args = ["--rev", "--rescore3d", "--no-exclude-self", "--gate-enable",
                "--gate-thresh", "2.0"]
        if skip:
            args.append("--skip-rev-early")
        if comp_bias:
            args.append("--comp-bias")
        _run_search(qlist, mini_db, out, *args)
        outs.append(out.read_bytes())
    assert outs[0] == outs[1]


@needs_mmap
@pytest.mark.parametrize("mode", ["raw", "sqrt_lq", "sqrt_minl", "ka_log"])
def test_calibrate_roundtrip_pre3d_all_eligible_rows(tmp_path, mini_db, mode):
    if not kernels.has_rescore3d():
        pytest.skip("kernel without --rescore3d")
    pre = tmp_path / "pre_rt.tsv"
    _run_search(mini_db, mini_db, tmp_path / "base_rt.tsv", "--rev", "--no-exclude-self", "--dump-pre3d", pre)
    rows = [ln.split("\t") for ln in pre.read_text().splitlines() if ln.strip()]
    elig = [r for r in rows if r[6] == "1"]
    assert elig and any(r[2] != r[3] for r in elig)
    for idx, chosen in enumerate(elig):
        cal = calibrate_1d_gate(pre, {chosen[0]: {chosen[1]}}, alpha_add=0.5, mode=mode)
        assert cal["certified"] and cal["n_units"] == 1 and cal["n_eligible_queries"] == 1
        out = tmp_path / f"gated_rt_{idx}.tsv"
        _run_search(mini_db, mini_db, out, "--rev", "--rescore3d", "--no-exclude-self",
                    "--gate-enable", "--gate-mode", mode, "--gate-thresh", repr(cal["lambda_"]),
                    "--skip-rev-early")
        admitted = {(ln.split("\t")[0], ln.split("\t")[1]): float(ln.split("\t")[2])
                    for ln in out.read_text().splitlines() if ln.strip()}
        assert admitted[(chosen[0], chosen[1])] >= 0.0


@needs_mmap
@pytest.mark.parametrize("single_query", [False, True])
def test_gate_fp32_fallback_on_rev_saturation_skip_parity(tmp_path, single_query):
    """Exercise rev_i16 >= SW_SAT_LIM with fwd_i16 < SW_SAT_LIM (run_fp32_pair reject override)."""
    import json
    import numpy as np
    from zerop.io import Entry

    if not kernels.has_rescore3d():
        pytest.skip("kernel without --rescore3d")
    rng = np.random.default_rng(20261202)
    # Construct a pair where int16 forward scores just below SW_SAT_LIM (32750) while reverse
    # jumps from < fwd_i16 past SW_SAT_LIM in one step with the default shift of -20.
    k_fwd, gap_n, k_rev = 158, 10, 166
    L = k_fwd + gap_n + k_rev
    feats = rng.normal(size=(L, 55)).astype(np.float32)
    feats /= np.linalg.norm(feats, axis=1, keepdims=True)
    q_feat = feats.copy()
    t_feat = np.empty_like(q_feat)
    t_feat[:k_fwd] = q_feat[:k_fwd]
    g_extra = rng.normal(size=(gap_n, 55)).astype(np.float32)
    g_extra /= np.linalg.norm(g_extra, axis=1, keepdims=True)
    t_feat[k_fwd:k_fwd + gap_n] = g_extra
    t_feat[k_fwd + gap_n:] = q_feat[k_fwd + gap_n:][::-1]

    vec = np.ones(512, dtype=np.float32) / math.sqrt(512.0)
    ca = np.column_stack([np.arange(L, dtype=np.float32) * 3.8, np.zeros(L, np.float32), np.zeros(L, np.float32)])
    entries = [
        Entry("q_main", ca, "W" * L, q_feat, np.zeros(L, np.int32), vec.copy()),
        Entry("t_rev_sat", ca.copy(), "W" * L, t_feat, np.zeros(L, np.int32), vec.copy()),
    ]
    db = createdb(entries, tmp_path / "sat_db")
    q_arg = db
    if single_query:
        qlist = tmp_path / "q1.txt"
        qlist.write_text("q_main\n")
        q_arg = qlist

    outs, timings = [], []
    for skip in (False, True):
        out = tmp_path / f"sat_{skip}.tsv"
        timing = tmp_path / f"sat_{skip}.json"
        args = ["--rev", "--rescore3d", "--gate-enable", "--gate-mode", "raw",
                "--gate-thresh", "9000.0", "--timing-json", timing]
        if skip:
            args.append("--skip-rev-early")
        _run_search(q_arg, db, out, *args)
        outs.append(out.read_bytes())
        timings.append(json.loads(timing.read_text()))

    assert outs[0] == outs[1]
    assert timings[1]["fp32_fallbacks"] == 0
    assert timings[0]["fp32_fallbacks"] >= 1
    assert timings[1]["rev_skips"] >= 1
    # Verify q_main -> t_rev_sat is rejected with negative tail score in both runs.
    rows = [ln.split("\t") for ln in outs[0].decode().splitlines() if ln.strip()]
    pair_rows = [r for r in rows if r[0] == "q_main" and r[1] == "t_rev_sat"]
    assert pair_rows and float(pair_rows[0][2]) < 0.0


def test_hit_is_gated_out():
    assert Hit("q", "t", -1e-7).is_gated_out
    assert not Hit("q", "t", 0.0).is_gated_out


def test_cli_calibrate_rejects_negative_unless_force(tmp_path):
    hits = tmp_path / "h.tsv"
    hits.write_text("q\tt\t-0.001\t0.5\t0.5\n")
    cmd = [sys.executable, "-m", "zerop.cli", "calibrate", str(hits), "-o", str(tmp_path / "c.tsv")]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode != 0 and "gated-out/rejected hit" in (r.stderr + r.stdout)
    r2 = subprocess.run(cmd + ["--force"], capture_output=True, text=True)
    assert r2.returncode == 0


def test_calibrate_1d_gate_ties_clusters_and_infeasible(tmp_path):
    pre = tmp_path / "pre.tsv"
    # q1 has two positive rows tied at sqrt_minl statistic 10; q2 has one weaker positive (stat 100/sqrt(50) > 10),
    # and q_unsearched is absent from pre.tsv so it must not inflate n_units.
    pre.write_text(
        "q1\ta\t100\t100\t100\t100\t1\n"
        "q1\tb\t100\t100\t100\t100\t1\n"
        "q2\tc\t100\t100\t50\t500\t1\n"
        "q1\tx\t100\t100\t1\t1\t0\n")
    pos = {"q1": {"a", "b"}, "q2": {"c"}, "q_unsearched": {"z"}}
    r = calibrate_1d_gate(pre, pos, alpha_add=0.5, mode="sqrt_minl")
    assert r["certified"] and not r["full_set_fallback"]
    assert r["n_units"] == 2 and r["n_eligible_queries"] == 2
    # At the exact tie lambda=10, both q1 positives are admitted (strictly-below loss).
    assert r["lambda_"] == pytest.approx(10.0)
    assert r["calibration_l_add"] == pytest.approx(0.0)
    cl = calibrate_1d_gate(pre, pos, {"q1": "fold1", "q2": "fold1"}, alpha_add=0.5)
    assert cl["unit_type"] == "cluster" and cl["n_units"] == 1
    pre_int = tmp_path / "pre_int.tsv"
    pre_int.write_text("1\t2\t100\t100\t100\t100\t1\n")
    cl_int = calibrate_1d_gate(pre_int, {1: {2}}, {1: "fold1"}, alpha_add=0.5)
    assert cl_int["certified"] and cl_int["unit_type"] == "cluster" and cl_int["n_units"] == 1
    with pytest.raises(KeyError):
        calibrate_1d_gate(pre, pos, {"q1": "fold1"}, alpha_add=0.5)
    bad = calibrate_1d_gate(pre, pos, alpha_add=0.0)
    assert bad["lambda_"] == -math.inf and not bad["certified"] and bad["full_set_fallback"]


def test_calibrate_1d_gate_empty_grid_fallback(tmp_path):
    pre = tmp_path / "pre_empty.tsv"
    pre.write_text("q1\ta\t100\t100\t50\t25\t0\n")
    pos = {"q1": {"a"}}
    r_ok = calibrate_1d_gate(pre, pos, alpha_add=0.5)
    assert r_ok["lambda_"] == -math.inf
    assert r_ok["crc_upper"] == pytest.approx(0.5)
    assert r_ok["calibration_l_add"] == 0.0
    assert r_ok["certified"] and r_ok["full_set_fallback"]
    r_fail = calibrate_1d_gate(pre, pos, alpha_add=0.2)
    assert r_fail["lambda_"] == -math.inf
    assert r_fail["crc_upper"] == pytest.approx(0.5)
    assert not r_fail["certified"] and r_fail["full_set_fallback"]


@needs_mmap
def test_mmap_rejects_invalid_aa_weight_and_unwritable_timing_json(tmp_path, mini_db):
    for bad_w in ("nan", "inf", "-1", "1e9"):
        r = _run_search(mini_db, mini_db, tmp_path / "out.tsv", "--aa-weight", bad_w, check=False)
        assert r.returncode != 0
        assert "--aa-weight" in (r.stderr + r.stdout)
    bad_timing = tmp_path / "missing_dir" / "timing.json"
    r_t = _run_search(mini_db, mini_db, tmp_path / "out_ok.tsv", "--timing-json", bad_timing, check=False)
    assert r_t.returncode != 0
    assert "--timing-json" in (r_t.stderr + r_t.stdout)


@needs_mmap
def test_int8_extreme_scale_and_farrar_bounds(tmp_path, mini_db):
    from zerop.io import write_coords_bin, write_feat_bin

    # aa_weight=1000 overflows int16 substitution packing in int8 mode, works in fp32
    r_clip = _run_search(mini_db, mini_db, tmp_path / "clip.tsv", "--aa-weight", "1000", "--prec", "int8", check=False)
    assert r_clip.returncode != 0
    assert "fp32" in (r_clip.stderr + r_clip.stdout)

    out_fp32 = tmp_path / "ok_fp32.tsv"
    r_fp32 = _run_search(mini_db, mini_db, out_fp32, "--aa-weight", "1000", "--prec", "fp32", check=False)
    assert r_fp32.returncode == 0 and out_fp32.read_text().strip()

    # scaled gap_open=2000/2.1=15238 saturates SW_ZERO - thresh below SW_NEGINF and hangs Farrar loop
    r_gap = subprocess.run(
        [str(kernels.find_kernel("sw_fast_0p_mmap")), "search", str(mini_db), str(mini_db),
         str(tmp_path / "gap.tsv"), "--threads", "2", "--gap-open", "2000", "--gap-extend", "2.1", "--prec", "int8"],
        capture_output=True, text=True, timeout=10,
    )
    assert r_gap.returncode != 0
    assert "Farrar" in (r_gap.stderr + r_gap.stdout)

    # Also verify sw_fast_0p and sw_gotoh_mm_aln validation when built
    ents = featurize_files(PDBS[:2], workers=1)
    cb, fb, cands = tmp_path / "c.bin", tmp_path / "f.bin", tmp_path / "cands.tsv"
    write_coords_bin(cb, ents)
    write_feat_bin(fb, ents)
    cands.write_text(f"{ents[0].name}\t{ents[1].name}\n")

    try:
        fast = kernels.find_kernel("sw_fast_0p")
    except kernels.KernelNotFound:
        fast = None
    if fast is not None:
        r1 = subprocess.run([str(fast), str(cb), str(fb), str(cands), "55", "--aa-weight", "1000", "--prec", "int8"],
                            capture_output=True, text=True, timeout=10)
        assert r1.returncode != 0 and "fp32" in (r1.stderr + r1.stdout)
        r2 = subprocess.run([str(fast), str(cb), str(fb), str(cands), "55", "--gap-open", "2000", "--prec", "int8"],
                            capture_output=True, text=True, timeout=10)
        assert r2.returncode != 0 and "Farrar" in (r2.stderr + r2.stdout)
        r3 = subprocess.run([str(fast), str(cb), str(fb), str(cands), "55",
                             "--timing-json", str(tmp_path / "missing_dir" / "t.json")],
                            capture_output=True, text=True, timeout=10)
        assert r3.returncode != 0 and "timing json" in (r3.stderr + r3.stdout)

    try:
        mm_aln = kernels.find_kernel("sw_gotoh_mm_aln")
    except kernels.KernelNotFound:
        mm_aln = None
    if mm_aln is not None:
        for flag, val in (("--cos-shift", "nan"), ("--cos-scale", "inf"),
                          ("--gap-open", "-1"), ("--gap-extend", "0")):
            r_mm = subprocess.run([str(mm_aln), str(cb), str(fb), str(cands), "55", flag, val],
                                  capture_output=True, text=True, timeout=10)
            assert r_mm.returncode != 0
