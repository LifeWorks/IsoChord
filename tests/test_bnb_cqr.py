"""Tests for exact and CQR branch-and-bound 1D->3D rescoring."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from zerop import cli, kernels
from zerop import search as search_mod
from zerop.search import createdb, featurize_files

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
    td = tmp_path_factory.mktemp("bnb_cqr_db")
    ents = featurize_files(PDBS, workers=1)
    return createdb(ents, td / "db")


# Kernel-level tests run the default pure-MIT --rescore3d score. Set ZEROP_TEST_RESCORE3D=legacy
# (TM-align build) to rerun them on --rescore3d-legacy; branch-and-bound must be exact for both.
LEGACY3D = os.environ.get("ZEROP_TEST_RESCORE3D", "").strip().lower() == "legacy"


def _run_search(q, t, out, *args, check=True):
    exe = kernels.find_kernel("sw_fast_0p_mmap")
    args = [str(a) for a in args]
    if LEGACY3D:
        args = ["--rescore3d-legacy" if a == "--rescore3d" else a for a in args]
    return subprocess.run(
        [str(exe), "search", str(q), str(t), str(out), "--threads", "2", "--topk", "8", *args],
        capture_output=True, text=True, check=check,
    )


def _need_rescore3d():
    if not kernels.has_rescore3d("sw_fast_0p_mmap"):
        pytest.skip("kernel without --rescore3d")
    if LEGACY3D and not kernels.has_tmalign("sw_fast_0p_mmap"):
        pytest.skip("--rescore3d-legacy needs a TM-align build")


def _cqr_dict(eta=(1.0, 1.0, 1.0)):
    return {
        "schema": "zerop_cqr_quad_mondrian_v1",
        "alpha": 0.05,
        "features": [
            "score_1d", "score_1d/sqrt(min_len)", "score_1d/min_len",
            "min_len/max_len", "log(min_len)", "log(max_len)", "s1", "log1p(s1_rank)",
        ],
        "center": [0.0] * 8,
        "scale": [1.0] * 8,
        "bias": 0.0,
        "w1": [0.0] * 8,
        "w2": [0.0] * 8,
        "min_len_bin_edges": [50.0, 100.0],
        "bin_eta": list(eta),
    }


def _write_cqr(path, model=None, eta=(1.0, 1.0, 1.0)):
    data = _cqr_dict(eta) if model is None else model
    path.write_text(json.dumps(data))
    return path


@needs_mmap
@pytest.mark.parametrize("k", [1, 2, 3, 5])
@pytest.mark.parametrize("vec3d", [False, True])
def test_bnb_exact_byte_identical_to_unpruned(tmp_path, mini_db, k, vec3d):
    _need_rescore3d()
    isas = ["avx2"] + (["vnni256"] if kernels.has_vnni256("sw_fast_0p_mmap") else [])
    mode_args = ["--vec3d", "--tm-fast1"] if vec3d else []
    for isa in isas:
        base_out = tmp_path / f"base_{k}_{vec3d}_{isa}.tsv"
        bnb_out = tmp_path / f"bnb_{k}_{vec3d}_{isa}.tsv"
        base_timing = tmp_path / f"base_{k}_{vec3d}_{isa}.json"
        bnb_timing = tmp_path / f"bnb_{k}_{vec3d}_{isa}.json"
        common = [
            "--max-out", k, "--rev", "--rescore3d", "--no-exclude-self",
            "--isa", isa, *mode_args,
        ]
        _run_search(mini_db, mini_db, base_out, *common, "--timing-json", base_timing)
        _run_search(mini_db, mini_db, bnb_out, *common, "--bnb-exact", "--timing-json", bnb_timing)

        assert bnb_out.read_bytes() == base_out.read_bytes()
        base = json.loads(base_timing.read_text())
        bnb = json.loads(bnb_timing.read_text())
        assert bnb["bnb_mode"] == "exact"
        assert base["bnb_mode"] == "none"
        if k == 1:
            assert bnb["bnb_3d_skips"] > 0
        else:
            assert bnb["bnb_3d_skips"] >= 0
        assert bnb["total_3d_calls"] <= base["total_3d_calls"]
        assert bnb["mean_bnb_3d_skips_per_query"] == pytest.approx(bnb["bnb_3d_skips"] / len(PDBS))


@needs_mmap
def test_bnb_exact_fp32_byte_identical_to_unpruned(tmp_path, mini_db):
    _need_rescore3d()
    base_out = tmp_path / "base_fp32.tsv"
    bnb_out = tmp_path / "bnb_fp32.tsv"
    common = [
        "--max-out", "2", "--rev", "--rescore3d", "--no-exclude-self",
        "--isa", "avx2", "--prec", "fp32",
    ]
    _run_search(mini_db, mini_db, base_out, *common)
    _run_search(mini_db, mini_db, bnb_out, *common, "--bnb-exact")
    assert bnb_out.read_bytes() == base_out.read_bytes()


@needs_mmap
def test_bnb_exact_comp_bias_without_self_hits_byte_identical(tmp_path, mini_db):
    _need_rescore3d()
    base_out = tmp_path / "base_cb.tsv"
    bnb_out = tmp_path / "bnb_cb.tsv"
    common = ["--max-out", "2", "--rev", "--comp-bias", "--rescore3d", "--isa", "avx2"]
    _run_search(mini_db, mini_db, base_out, *common)
    _run_search(mini_db, mini_db, bnb_out, *common, "--bnb-exact")
    assert bnb_out.read_bytes() == base_out.read_bytes()


@needs_mmap
def test_bnb_exact_single_query_byte_identical_to_unpruned(tmp_path, mini_db):
    _need_rescore3d()
    qlist = tmp_path / "qlist.txt"
    qlist.write_text(PDBS[0].stem + "\n")
    base_out = tmp_path / "base_q1.tsv"
    bnb_out = tmp_path / "bnb_q1.tsv"
    common = ["--max-out", "2", "--rev", "--rescore3d", "--no-exclude-self", "--isa", "avx2"]
    _run_search(qlist, mini_db, base_out, *common)
    _run_search(qlist, mini_db, bnb_out, *common, "--bnb-exact")
    assert bnb_out.read_bytes() == base_out.read_bytes()


@needs_mmap
def test_bnb_exact_stage1_thresh_byte_identical_to_unpruned(tmp_path, mini_db):
    _need_rescore3d()
    base_out = tmp_path / "base_thresh.tsv"
    bnb_out = tmp_path / "bnb_thresh.tsv"
    common = [
        "--stage1-thresh", "-inf", "--max-out", "2",
        "--rev", "--rescore3d", "--no-exclude-self", "--isa", "avx2",
    ]
    exe = kernels.find_kernel("sw_fast_0p_mmap")
    argv0 = [str(exe), "search", str(mini_db), str(mini_db)]
    subprocess.run(argv0 + [str(base_out), "--threads", "2", *common], check=True, capture_output=True, text=True)
    subprocess.run(argv0 + [str(bnb_out), "--threads", "2", *common, "--bnb-exact"], check=True, capture_output=True, text=True)
    assert bnb_out.read_bytes() == base_out.read_bytes()


@needs_mmap
def test_bnb_cqr_unit_shift_matches_exact_bit_for_bit(tmp_path, mini_db):
    _need_rescore3d()
    model = _write_cqr(tmp_path / "cqr_unit.json")
    exact_out = tmp_path / "exact.tsv"
    cqr_out = tmp_path / "cqr.tsv"
    cqr_timing = tmp_path / "cqr.json"
    common = ["--max-out", "2", "--rev", "--rescore3d", "--no-exclude-self", "--isa", "avx2"]
    _run_search(mini_db, mini_db, exact_out, *common, "--bnb-exact")
    _run_search(mini_db, mini_db, cqr_out, *common, "--bnb-cqr", model, "--timing-json", cqr_timing)
    assert cqr_out.read_bytes() == exact_out.read_bytes()
    timing = json.loads(cqr_timing.read_text())
    assert timing["bnb_mode"] == "cqr"


@needs_mmap
def test_bnb_cqr_uses_stage1_cosine_feature(tmp_path, mini_db):
    _need_rescore3d()
    model_data = _cqr_dict(eta=(0.0, 0.0, 0.0))
    model_data["w1"][6] = 1.0
    model = _write_cqr(tmp_path / "cqr_s1.json", model=model_data)
    out = tmp_path / "cqr_s1.tsv"
    timing_path = tmp_path / "cqr_s1.json"
    _run_search(
        mini_db, mini_db, out,
        "--max-out", "1", "--rev", "--rescore3d", "--no-exclude-self",
        "--isa", "avx2", "--bnb-cqr", model, "--timing-json", timing_path,
    )
    rows = [line.split("\t") for line in out.read_text().splitlines()]
    assert len(rows) == len(PDBS)
    assert all(row[0] == row[1] for row in rows)
    timing = json.loads(timing_path.read_text())
    assert timing["bnb_3d_skips"] > 0


@needs_mmap
def test_bnb_cqr_aggressive_model_skips_extra_3d_calls(tmp_path, mini_db):
    _need_rescore3d()
    model = _write_cqr(tmp_path / "cqr_aggressive.json", eta=(1e-6, 1e-6, 1e-6))
    base_out = tmp_path / "base.tsv"
    cqr_out = tmp_path / "cqr.tsv"
    base_timing = tmp_path / "base.json"
    cqr_timing = tmp_path / "cqr.json"
    common = ["--max-out", "1", "--rev", "--rescore3d", "--no-exclude-self", "--isa", "avx2"]
    _run_search(mini_db, mini_db, base_out, *common, "--timing-json", base_timing)
    _run_search(mini_db, mini_db, cqr_out, *common, "--bnb-cqr", model, "--timing-json", cqr_timing)
    base = json.loads(base_timing.read_text())
    cqr = json.loads(cqr_timing.read_text())
    assert cqr["bnb_mode"] == "cqr"
    assert cqr["bnb_3d_skips"] > 0
    assert cqr["total_3d_calls"] < base["total_3d_calls"]


@needs_mmap
@pytest.mark.parametrize("kind,expected", [
    ("missing_file", "cannot open"),
    ("malformed", "invalid --bnb-cqr JSON"),
    ("bad_schema", "schema"),
    ("nonpositive_scale", "scale"),
    ("unsorted_edges", "strictly ascending"),
    ("bad_bin_count", "bin_eta.size()"),
])
def test_bnb_cqr_model_validation_errors(tmp_path, mini_db, kind, expected):
    _need_rescore3d()
    model_path = tmp_path / f"{kind}.json"
    if kind == "malformed":
        model_path.write_text('{"schema": ')
    elif kind != "missing_file":
        model = _cqr_dict()
        if kind == "bad_schema":
            model["schema"] = "wrong"
        elif kind == "nonpositive_scale":
            model["scale"][0] = 0.0
        elif kind == "unsorted_edges":
            model["min_len_bin_edges"] = [100.0, 50.0]
        elif kind == "bad_bin_count":
            model["bin_eta"] = [1.0]
        _write_cqr(model_path, model=model)

    args = [
        "--max-out", "1", "--rev", "--rescore3d", "--bnb-cqr", model_path,
    ]
    r = _run_search(mini_db, mini_db, tmp_path / "out.tsv", *args, check=False)
    assert r.returncode != 0
    assert "ERROR:" in r.stderr
    assert expected in r.stderr


@needs_mmap
@pytest.mark.parametrize("args,expected", [
    (["--rev", "--rescore3d", "--max-out", "1", "--bnb-exact", "--bnb-cqr", "MODEL"], "mutually exclusive"),
    (["--rev", "--max-out", "1", "--bnb-exact"], "require --rescore3d"),
    (["--rescore3d", "--max-out", "1", "--bnb-exact"], "require --rev"),
    (["--rev", "--rescore3d", "--max-out", "0", "--bnb-exact"], "require --max-out > 0"),
    (["--rev", "--rescore3d", "--max-out", "1", "--sort-hits", "0", "--bnb-exact"], "require --sort-hits 1"),
    (["--rev", "--rescore3d", "--max-out", "1", "--bnb-exact", "--gate-enable", "--gate-thresh", "1"], "--gate-enable"),
    (["--rev", "--rescore3d", "--max-out", "1", "--bnb-exact", "--gate-enable", "--gate-thresh", "1", "--skip-rev-early"], "--gate-enable"),
    (["--rev", "--rescore3d", "--max-out", "1", "--bnb-exact", "--dump-pre3d", "PRE3D"], "--dump-pre3d"),
    (["--rev", "--rescore3d", "--max-out", "1", "--bnb-exact", "--t548-neg-3d"], "--t548-neg-3d"),
    (["--rev", "--rescore3d", "--max-out", "1", "--bnb-exact", "--cands-tsv", "CANDS"], "--cands-tsv"),
    (["--rev", "--rescore3d-legacy", "--max-out", "1", "--bnb-cqr", "MODEL"], "fit on the MIT TM_ms score"),
])
def test_bnb_kernel_rejects_invalid_combinations(tmp_path, mini_db, args, expected):
    _need_rescore3d()
    model = _write_cqr(tmp_path / "valid_cqr.json")
    args = [str(model) if x == "MODEL" else str(tmp_path / "x.tsv") if x in ("PRE3D", "CANDS") else x for x in args]
    r = _run_search(mini_db, mini_db, tmp_path / "out.tsv", *args, check=False)
    assert r.returncode != 0
    assert "ERROR:" in r.stderr
    assert expected in r.stderr


def test_python_bnb_options_forwarded(monkeypatch, tmp_path):
    calls = []

    def fake_run(name, args, **kwargs):
        argv = [str(a) for a in args]
        calls.append((name, argv))
        Path(argv[3]).write_text("")
        return subprocess.CompletedProcess([name, *argv], 0, stdout="", stderr="")

    monkeypatch.setattr(kernels, "run", fake_run)
    search_mod.search_to_file(
        "qdb", "tdb", tmp_path / "exact.tsv", topk=20, max_out=3,
        rescore3d=True, bnb_exact=True,
    )
    search_mod.search_to_file(
        "qdb", "tdb", tmp_path / "cqr.tsv", topk=20, max_out=3,
        rescore3d=True, bnb_cqr=tmp_path / "model.json",
    )
    assert calls[0][0] == "sw_fast_0p_mmap"
    assert "--bnb-exact" in calls[0][1]
    assert "--bnb-cqr" not in calls[0][1]
    assert calls[1][0] == "sw_fast_0p_mmap"
    assert "--bnb-exact" not in calls[1][1]
    i = calls[1][1].index("--bnb-cqr")
    assert calls[1][1][i + 1] == str(tmp_path / "model.json")


@pytest.mark.parametrize("cmd", ["search", "easy-search"])
@pytest.mark.parametrize("mode", ["exact", "cqr"])
def test_cli_bnb_options_forwarded(monkeypatch, tmp_path, cmd, mode):
    calls = []

    def fake_run(name, args, **kwargs):
        argv = [str(a) for a in args]
        calls.append((name, argv))
        out = Path(argv[3])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("")
        return subprocess.CompletedProcess([name, *argv], 0, stdout="", stderr="")

    monkeypatch.setattr(kernels, "run", fake_run)
    monkeypatch.setattr(cli, "_entries_from_inputs", lambda inputs, workers: [])
    monkeypatch.setattr(search_mod, "createdb", lambda entries, prefix: str(prefix))
    positional = ["search", "qdb", "tdb"] if cmd == "search" else ["easy-search", "Q", "T"]
    bnb_args = ["--bnb-exact"] if mode == "exact" else ["--bnb-cqr", str(tmp_path / "model.json")]
    cli.main([*positional, "-o", str(tmp_path / "out.tsv"), "--rescore3d", "on", "--max-out", "3", *bnb_args])

    assert len(calls) == 1
    argv = calls[0][1]
    if mode == "exact":
        assert "--bnb-exact" in argv
        assert "--bnb-cqr" not in argv
    else:
        assert "--bnb-exact" not in argv
        i = argv.index("--bnb-cqr")
        assert argv[i + 1] == str(tmp_path / "model.json")


@pytest.mark.parametrize("kwargs,expected", [
    ({"bnb_exact": True, "bnb_cqr": "model.json"}, "mutually exclusive"),
    ({"bnb_exact": True, "rescore3d": False}, "require rescore3d=True"),
    ({"bnb_exact": True, "max_out": 0}, "require max_out > 0"),
    ({"bnb_exact": True, "rev": False}, "require reverse subtraction"),
    ({"bnb_exact": True, "gate_enable": True}, "cannot be combined with gate_enable"),
    ({"bnb_exact": True, "skip_rev_early": True}, "cannot be combined with skip_rev_early"),
    ({"bnb_exact": True, "dump_pre3d": "pre.tsv"}, "cannot be combined with dump_pre3d"),
    ({"bnb_exact": True, "extra": ("--sort-hits", "0")}, "sort_hits == 0"),
    ({"bnb_exact": True, "extra": ("--cands-tsv", "cands.tsv")}, "--cands-tsv"),
    ({"bnb_exact": True, "stage1_thresh": -1.0, "max_out": None}, "require max_out > 0"),
    ({"bnb_exact": True, "extra": ("--t548-neg-3d",)}, "--t548-neg-3d"),
    ({"bnb_cqr": "model.json", "rescore3d": "legacy"}, "fit on the MIT TM_ms score"),
])
def test_python_bnb_validation_errors_before_kernel(monkeypatch, tmp_path, kwargs, expected):
    def fail_if_called(*args, **kw):
        raise AssertionError("kernel was invoked despite invalid branch-and-bound options")

    monkeypatch.setattr(kernels, "run", fail_if_called)
    kwargs.setdefault("rescore3d", True)
    if "max_out" not in kwargs:
        kwargs["max_out"] = 2
    with pytest.raises(ValueError, match=expected):
        search_mod.search_to_file("qdb", "tdb", tmp_path / "out.tsv", topk=5, **kwargs)


@pytest.mark.parametrize("cmd", ["search", "easy-search"])
@pytest.mark.parametrize("bad_args", [
    ["--bnb-exact", "--bnb-cqr", "model.json", "--rescore3d", "on"],
    ["--bnb-exact", "--rescore3d", "off"],
    ["--bnb-exact", "--rescore3d", "on", "--max-out", "0"],
    ["--bnb-exact", "--rescore3d", "on", "--stage1-thresh", "-1.0"],
    ["--bnb-exact", "--rescore3d", "on", "--no-rev"],
    ["--bnb-exact", "--rescore3d", "on", "--gate-enable", "--gate-thresh", "1"],
    ["--bnb-exact", "--rescore3d", "on", "--gate-enable", "--gate-thresh", "1", "--skip-rev-early"],
    ["--bnb-exact", "--rescore3d", "on", "--dump-pre3d", "pre.tsv"],
    ["--bnb-cqr", "model.json", "--rescore3d", "legacy"],
])
def test_cli_bnb_validation_errors_without_traceback(monkeypatch, capsys, tmp_path, cmd, bad_args):
    monkeypatch.chdir(tmp_path)

    def fail_if_db_work_starts(*args, **kwargs):
        raise AssertionError("validation did not happen before DB work")

    monkeypatch.setattr(cli, "_entries_from_inputs", fail_if_db_work_starts)
    positional = ["search", "qdb", "tdb"] if cmd == "search" else ["easy-search", "Q", "T"]
    with pytest.raises(SystemExit) as excinfo:
        cli.main([*positional, "-o", "out.tsv", *bad_args])
    assert excinfo.value.code != 0
    captured = capsys.readouterr()
    assert "error" in captured.err.lower()
    assert "Traceback" not in captured.err + captured.out


@needs_mmap
def test_bnb_cqr_empty_path_rejected_and_tm_gt_1_parity(tmp_path):
    _need_rescore3d()
    import copy
    ents = featurize_files(PDBS[:2], workers=1)
    # Create an ungapped short synthetic helix-like 2-target inversion test where score_3d > score_1d (K/(K-1) > 1):
    # First also check empty --bnb-cqr "" fails cleanly in C++.
    db = createdb(ents, tmp_path / "empty_test_db")
    r_empty = _run_search(db, db, tmp_path / "e.tsv", "--rev", "--rescore3d", "--bnb-cqr", "", check=False)
    assert r_empty.returncode != 0
    assert "non-empty" in (r_empty.stderr + r_empty.stdout)

    # Also test near-duplicate short alignment (first 16 residues of ents[0]) so K/(K-1) = 16/15 > 1
    from zerop.io import Entry
    import numpy as np
    q = ents[0]
    q16 = Entry(
        name="q_short",
        ca=q.ca[:16].copy(),
        seq=q.seq[:16],
        feat=q.feat[:16].copy(),
        seg=q.seg[:16].copy(),
        vec=q.vec.copy() if q.vec is not None else None,
    )
    # Give t_mut identical CA coords (TM = 16/15 > 1) and flipped central AA so S_1D slightly drops
    mut_aa = "W" if q16.seq[8] != "W" else "A"
    t_mut = Entry(
        name="t_mut",
        ca=q16.ca.copy(),
        seq=q16.seq[:8] + mut_aa + q16.seq[9:],
        feat=q16.feat.copy(),
        seg=q16.seg.copy(),
        vec=q16.vec.copy() if q16.vec is not None else None,
    )
    # Perturb t_exact's middle CA slightly so its 1D AA match keeps it competitive while 3D LDDT/TM drops
    ca_pert = q16.ca.copy()
    ca_pert[8] += np.array([1.2, 0.0, 0.0], dtype=np.float32)
    t_exact = Entry(
        name="t_exact",
        ca=ca_pert,
        seq=q16.seq,
        feat=q16.feat.copy(),
        seg=q16.seg.copy(),
        vec=q16.vec.copy() if q16.vec is not None else None,
    )

    qdb = createdb([q16], tmp_path / "q16")
    tdb = createdb([t_exact, t_mut], tmp_path / "t16")
    for vec3d in (False, True):
        mode_args = ["--vec3d", "--tm-fast1"] if vec3d else []
        base_out = tmp_path / f"tm1_base_{vec3d}.tsv"
        bnb_out = tmp_path / f"tm1_bnb_{vec3d}.tsv"
        _run_search(qdb, tdb, base_out, "--max-out", "1", "--rev", "--rescore3d", *mode_args)
        _run_search(qdb, tdb, bnb_out, "--max-out", "1", "--rev", "--rescore3d", "--bnb-exact", *mode_args)
        assert bnb_out.read_bytes() == base_out.read_bytes()


@pytest.mark.parametrize("cmd", ["search", "easy-search"])
def test_cli_bnb_cqr_rejects_legacy_score_with_clear_message(monkeypatch, capsys, tmp_path, cmd):
    monkeypatch.chdir(tmp_path)
    positional = ["search", "qdb", "tdb"] if cmd == "search" else ["easy-search", "Q", "T"]
    with pytest.raises(SystemExit) as excinfo:
        cli.main([*positional, "-o", "out.tsv", "--bnb-cqr", "model.json", "--rescore3d", "legacy",
                  "--max-out", "5"])
    assert excinfo.value.code != 0
    assert "fit on the MIT TM_ms score" in capsys.readouterr().err
