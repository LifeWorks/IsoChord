"""Tests for zerop CLI/Python search option forwarding, validation, and live mini-DB behavior."""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from zerop import cli, kernels
from zerop import search as search_mod
from zerop.io import write_set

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


PRIMARY_SEARCH_ARGV_FLAGS = [
    "--cos-scale", "55.0", "--cos-shift", "-20.0",
    "--gap-open", "21.0", "--gap-extend", "2.1",
    "--csls", "0.0", "--aa-weight", "1.4",
    "--rev", "--comp-bias", "--rescore3d",
]
SEQ_ONLY_SEARCH_ARGV_FLAGS = [
    "--cos-scale", "55.0", "--cos-shift", "-20.0",
    "--gap-open", "21.0", "--gap-extend", "2.1",
    "--csls", "0.0", "--aa-weight", "1.4",
    "--rev", "--comp-bias",
]


def _flags(rescore=True):
    return list(PRIMARY_SEARCH_ARGV_FLAGS if rescore else SEQ_ONLY_SEARCH_ARGV_FLAGS)


def _base_argv(qdb="qdb", tdb="tdb", out="out.tsv", rescore=True):
    return ["search", qdb, tdb, out, "--topk", "1000", "--max-out", "1000", *_flags(rescore)]


@pytest.fixture
def captured_run(monkeypatch):
    calls = []

    def fake_run(name, args, **kwargs):
        argv = [str(a) for a in args]
        calls.append((name, argv))
        if len(argv) > 3 and argv[0] == "search":
            out = Path(argv[3])
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text("")
        return subprocess.CompletedProcess([name, *argv], 0, stdout="", stderr="")

    monkeypatch.setattr(kernels, "run", fake_run)
    return calls


class _FixedTemporaryDirectory:
    def __init__(self, path):
        self.path = Path(path)

    def __enter__(self):
        return str(self.path)

    def __exit__(self, exc_type, exc, tb):
        return False


@pytest.fixture
def easy_stub(monkeypatch, tmp_path):
    root = tmp_path / "easy-td"
    monkeypatch.setattr(cli.tempfile, "TemporaryDirectory", lambda *args, **kwargs: _FixedTemporaryDirectory(root))
    monkeypatch.setattr(cli, "_entries_from_inputs", lambda inputs, workers: [])
    monkeypatch.setattr(search_mod, "createdb", lambda entries, prefix: str(prefix))
    return SimpleNamespace(qdb=str(root / "q"), tdb=str(root / "t"))


@pytest.mark.parametrize("has3d", [True, False])
def test_search_to_file_default_argv_parity(monkeypatch, captured_run, tmp_path, has3d):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(kernels, "has_rescore3d", lambda name: has3d)
    search_mod.search_to_file("qdb", "tdb", "out.tsv")
    assert captured_run == [("sw_fast_0p_mmap", _base_argv(rescore=has3d))]


def test_search_to_file_default_threads_argv_parity(monkeypatch, captured_run, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(kernels, "has_rescore3d", lambda name: True)
    search_mod.search_to_file("qdb", "tdb", "out.tsv", threads=2)
    assert captured_run == [("sw_fast_0p_mmap", _base_argv() + ["--threads", "2"])]


@pytest.mark.parametrize("has3d", [True, False])
def test_cli_search_default_argv_parity(monkeypatch, captured_run, tmp_path, has3d):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(kernels, "has_rescore3d", lambda name: has3d)
    cli.main(["search", "qdb", "tdb", "-o", "out.tsv"])
    assert captured_run == [("sw_fast_0p_mmap", _base_argv(rescore=has3d))]


@pytest.mark.parametrize("has3d", [True, False])
def test_cli_easy_search_default_argv_parity(monkeypatch, captured_run, easy_stub, tmp_path, has3d):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(kernels, "has_rescore3d", lambda name: has3d)
    cli.main(["easy-search", "Q", "T", "-o", "out.tsv"])
    expected = _base_argv(easy_stub.qdb, easy_stub.tdb, "out.tsv", rescore=has3d)
    assert captured_run == [("sw_fast_0p_mmap", expected)]


def _positional(cmd):
    return ["search", "qdb", "tdb"] if cmd == "search" else ["easy-search", "Q", "T"]


def _db_args(cmd, easy_stub):
    return ("qdb", "tdb") if cmd == "search" else (easy_stub.qdb, easy_stub.tdb)


@pytest.mark.parametrize("cmd", ["search", "easy-search"])
def test_cli_gate_stage1_options_forwarded(monkeypatch, captured_run, easy_stub, tmp_path, cmd):
    monkeypatch.chdir(tmp_path)
    argv = [
        *_positional(cmd), "-o", "out.tsv",
        "--stage1-thresh=-2.5", "--stage1-min-k", "2", "--stage1-max-k", "20",
        "--max-out", "7", "--isa", "avx2",
        "--gate-enable", "--gate-mode", "sqrt_minl", "--gate-thresh", "1.25",
        "--skip-rev-early", "--timing-json", "timing.json",
        "--threads", "3", "--rescore3d", "on",
    ]
    cli.main(argv)
    qdb, tdb = _db_args(cmd, easy_stub)
    expected = [
        "search", qdb, tdb, "out.tsv",
        "--stage1-thresh", "-2.5", "--stage1-min-k", "2", "--stage1-max-k", "20",
        "--max-out", "7", *_flags(True),
        "--isa", "avx2", "--gate-enable", "--gate-mode", "sqrt_minl",
        "--gate-thresh", "1.25", "--skip-rev-early", "--timing-json", "timing.json",
        "--threads", "3",
    ]
    assert captured_run == [("sw_fast_0p_mmap", expected)]


@pytest.mark.parametrize("cmd", ["search", "easy-search"])
def test_cli_dump_pre3d_inf_threshold_options_forwarded(monkeypatch, captured_run, easy_stub, tmp_path, cmd):
    monkeypatch.chdir(tmp_path)
    argv = [
        *_positional(cmd), "-o", "out.tsv",
        "--stage1-thresh=-inf", "--max-out", "0", "--isa", "auto",
        "--dump-pre3d", "pre3d.tsv", "--timing-json", "timing.json",
        "--threads", "2", "--rescore3d", "off",
    ]
    cli.main(argv)
    qdb, tdb = _db_args(cmd, easy_stub)
    expected = [
        "search", qdb, tdb, "out.tsv",
        "--stage1-thresh", "-inf", "--stage1-min-k", "0", "--stage1-max-k", "0",
        "--max-out", "0", *_flags(False),
        "--isa", "auto", "--dump-pre3d", "pre3d.tsv", "--timing-json", "timing.json",
        "--threads", "2",
    ]
    assert captured_run == [("sw_fast_0p_mmap", expected)]


def test_cli_legacy_max_out_minus_one_allowed_in_topk_mode(monkeypatch, captured_run, tmp_path):
    monkeypatch.chdir(tmp_path)
    cli.main(["search", "qdb", "tdb", "-o", "out.tsv", "--max-out", "-1", "--rescore3d", "off"])
    expected = ["search", "qdb", "tdb", "out.tsv", "--topk", "1000", "--max-out", "-1", *_flags(False)]
    assert captured_run == [("sw_fast_0p_mmap", expected)]


def _gate_expected(out):
    return [
        "search", "qdb", "tdb", out,
        "--stage1-thresh", "0.25", "--stage1-min-k", "2", "--stage1-max-k", "9",
        "--max-out", "3", *_flags(True),
        "--isa", "avx2", "--gate-enable", "--gate-mode", "sqrt_lq",
        "--gate-thresh", "1.5", "--skip-rev-early", "--timing-json", "timing.json",
        "--threads", "4",
    ]


def _dump_expected(out):
    return [
        "search", "qdb", "tdb", out,
        "--stage1-thresh", "-inf", "--stage1-min-k", "1", "--stage1-max-k", "5",
        "--max-out", "0", *_flags(False),
        "--isa", "vnni256", "--dump-pre3d", "pre3d.tsv", "--timing-json", "timing.json",
        "--threads", "2",
    ]


def _call_search_with_all_new_kwargs(out_tsv):
    search_mod.search(
        "qdb", "tdb", out_tsv,
        topk=20, threads=4, rescore3d=True,
        stage1_thresh=0.25, stage1_min_k=2, stage1_max_k=9, max_out=3,
        isa="avx2", gate_enable=True, gate_mode="sqrt_lq", gate_thresh=1.5,
        skip_rev_early=True, timing_json="timing.json",
    )
    search_mod.search(
        "qdb", "tdb", out_tsv,
        topk=20, threads=2, rescore3d=False,
        stage1_thresh=-math.inf, stage1_min_k=1, stage1_max_k=5, max_out=0,
        isa="vnni256", dump_pre3d="pre3d.tsv", timing_json="timing.json",
    )


def test_search_forwards_all_new_kwargs_with_out_tsv_path(monkeypatch, captured_run, tmp_path):
    monkeypatch.chdir(tmp_path)
    _call_search_with_all_new_kwargs("out.tsv")
    assert captured_run == [
        ("sw_fast_0p_mmap", _gate_expected("out.tsv")),
        ("sw_fast_0p_mmap", _dump_expected("out.tsv")),
    ]


def test_search_forwards_all_new_kwargs_with_temporary_output(captured_run):
    _call_search_with_all_new_kwargs(None)
    assert len(captured_run) == 2
    for (name, got), (_, expected) in zip(captured_run, [
        ("sw_fast_0p_mmap", _gate_expected("unused")),
        ("sw_fast_0p_mmap", _dump_expected("unused")),
    ]):
        assert name == "sw_fast_0p_mmap"
        assert got[3].endswith("hits.tsv") and got[3] != "unused"
        assert got[:3] + got[4:] == expected[:3] + expected[4:]


VALIDATION_CASES = [
    ["--topk", "5", "--stage1-thresh=0"],
    ["--stage1-thresh", "nan"],
    ["--stage1-thresh", "+inf"],
    ["--stage1-thresh=inf"],
    ["--stage1-thresh", "-inf"],
    ["--stage1-min-k", "0"],
    ["--stage1-max-k", "1"],
    ["--stage1-thresh=0", "--stage1-min-k", "-1"],
    ["--stage1-thresh=0", "--stage1-max-k", "-1"],
    ["--stage1-thresh=0", "--stage1-min-k", "3", "--stage1-max-k", "2"],
    ["--stage1-thresh=0", "--max-out", "-1"],
    ["--gate-enable"],
    ["--gate-thresh", "1"],
    ["--gate-mode", "raw"],
    ["--skip-rev-early"],
    ["--gate-enable", "--gate-thresh", "nan"],
    ["--gate-enable", "--gate-thresh", "inf"],
    ["--gate-enable", "--gate-thresh", "1", "--rescore3d", "off"],
    ["--dump-pre3d", "x", "--gate-enable", "--gate-thresh", "1", "--rescore3d", "on"],
    ["--dump-pre3d", "x", "--gate-enable", "--gate-thresh", "1", "--skip-rev-early", "--rescore3d", "on"],
]


@pytest.mark.parametrize("cmd", ["search", "easy-search"])
@pytest.mark.parametrize("bad_args", VALIDATION_CASES)
def test_cli_validation_rejections_exit_nonzero_without_traceback(monkeypatch, capsys, tmp_path, cmd, bad_args):
    monkeypatch.chdir(tmp_path)

    def fail_if_db_work_starts(*args, **kwargs):
        raise AssertionError("validation did not happen before DB work")

    monkeypatch.setattr(cli, "_entries_from_inputs", fail_if_db_work_starts)
    with pytest.raises(SystemExit) as excinfo:
        cli.main([*_positional(cmd), "-o", "out.tsv", *bad_args])
    assert excinfo.value.code != 0
    captured = capsys.readouterr()
    assert "error" in captured.err.lower()
    assert "Traceback" not in captured.err + captured.out


@pytest.mark.parametrize("cmd", ["search", "easy-search"])
def test_cli_gate_auto_rejected_when_rescore3d_unavailable(monkeypatch, capsys, tmp_path, cmd):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(kernels, "has_rescore3d", lambda name: False)
    with pytest.raises(SystemExit) as excinfo:
        cli.main([*_positional(cmd), "-o", "out.tsv", "--gate-enable", "--gate-thresh", "1", "--rescore3d", "auto"])
    assert excinfo.value.code != 0
    assert "--gate-enable requires --rescore3d" in capsys.readouterr().err


@pytest.mark.parametrize("cmd", ["search", "easy-search"])
def test_cli_gate_auto_kernel_not_found_is_clean(monkeypatch, capsys, tmp_path, cmd):
    monkeypatch.chdir(tmp_path)

    def missing(name):
        raise kernels.KernelNotFound("missing")

    monkeypatch.setattr(kernels, "has_rescore3d", missing)
    with pytest.raises(SystemExit) as excinfo:
        cli.main([*_positional(cmd), "-o", "out.tsv", "--gate-enable", "--gate-thresh", "1", "--rescore3d", "auto"])
    assert excinfo.value.code != 0
    captured = capsys.readouterr()
    assert "--gate-enable requires --rescore3d" in captured.err
    assert "Traceback" not in captured.err + captured.out


@pytest.mark.parametrize("cmd", ["search", "easy-search"])
@pytest.mark.parametrize("stream", ["stderr", "stdout"])
def test_called_process_error_direct_exit_cleanly(monkeypatch, capsys, easy_stub, tmp_path, cmd, stream):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(kernels, "has_rescore3d", lambda name: True)
    msg = "kernel boom\n"

    def boom(name, args, **kwargs):
        raise subprocess.CalledProcessError(
            7, ["sw_fast_0p_mmap"], output=msg if stream == "stdout" else None,
            stderr=msg if stream == "stderr" else None,
        )

    monkeypatch.setattr(kernels, "run", boom)
    with pytest.raises(SystemExit) as excinfo:
        cli.main([*_positional(cmd), "-o", "out.tsv"])
    assert excinfo.value.code == 7
    captured = capsys.readouterr()
    assert "kernel boom" in captured.err
    assert "Traceback" not in captured.err + captured.out


def test_called_process_error_python_module_exit_cleanly(tmp_path):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    exe = bindir / "sw_fast_0p_mmap"
    exe.write_text("#!/bin/sh\nif [ \"$1\" = \"--has-tmalign\" ]; then echo 1; exit 0; fi\necho 'kernel boom' >&2\nexit 7\n")
    exe.chmod(0o755)
    env = os.environ.copy()
    env["ZEROP_BIN"] = str(bindir)
    old_pp = env.get("PYTHONPATH")
    env["PYTHONPATH"] = str(ROOT / "src") + ((os.pathsep + old_pp) if old_pp else "")
    r = subprocess.run(
        [sys.executable, "-m", "zerop.cli", "search", "qdb", "tdb", "-o", str(tmp_path / "out.tsv")],
        capture_output=True, text=True, env=env,
    )
    assert r.returncode == 7
    assert "kernel boom" in r.stderr
    assert "Traceback" not in r.stderr + r.stdout


def test_cli_info_vnni256_type_matches_kernel_presence():
    env = os.environ.copy()
    old_pp = env.get("PYTHONPATH")
    env["PYTHONPATH"] = str(ROOT / "src") + ((os.pathsep + old_pp) if old_pp else "")
    r = subprocess.run([sys.executable, "-m", "zerop.cli", "info"], capture_output=True, text=True, env=env, check=True)
    data = json.loads(r.stdout)
    assert "vnni256" in data
    try:
        kernels.find_kernel("sw_fast_0p_mmap")
    except kernels.KernelNotFound:
        assert data["vnni256"] is None
    else:
        assert isinstance(data["vnni256"], bool)


def test_cli_info_vnni256_none_when_kernel_missing(monkeypatch, capsys):
    def missing(name):
        raise kernels.KernelNotFound("missing")

    monkeypatch.setattr(kernels, "find_kernel", missing)
    cli.main(["info"])
    data = json.loads(capsys.readouterr().out)
    assert data["vnni256"] is None
    assert data["tmalign"] is None


@pytest.fixture(scope="module")
def mini_assets(tmp_path_factory):
    td = tmp_path_factory.mktemp("cli_search_opts_live")
    ents = search_mod.featurize_files(PDBS, workers=1)
    prefix = td / "features"
    write_set(prefix, ents, require_tier0=True)
    db = search_mod.createdb(ents, td / "db")
    return SimpleNamespace(db=db, prefix=prefix)


def _live_cli_args(cmd, assets, out, extra):
    if cmd == "search":
        return ["search", str(assets.db), str(assets.db), "-o", str(out), "--threads", "2", *extra]
    return ["easy-search", str(assets.prefix), str(assets.prefix), "-o", str(out),
            "--workers", "1", "--threads", "2", *extra]


@needs_mmap
@pytest.mark.parametrize("cmd", ["search", "easy-search"])
def test_live_inf_threshold_dump_pre3d_and_timing_json(tmp_path, mini_assets, cmd):
    out = tmp_path / f"{cmd}_hits.tsv"
    pre = tmp_path / f"{cmd}_pre3d.tsv"
    timing = tmp_path / f"{cmd}_timing.json"
    cli.main(_live_cli_args(cmd, mini_assets, out, [
        "--stage1-thresh=-inf", "--dump-pre3d", str(pre), "--timing-json", str(timing),
    ]))
    lines = [ln for ln in out.read_text().splitlines() if ln.strip()]
    assert len(lines) == len(PDBS) * (len(PDBS) - 1)
    pre_lines = [ln for ln in pre.read_text().splitlines() if ln.strip()]
    assert len(pre_lines) == len(lines)
    for ln in pre_lines:
        cols = ln.split("\t")
        assert len(cols) == 8
        assert math.isfinite(float(cols[7]))
    tjson = json.loads(timing.read_text())
    assert "total_pairs" in tjson
    assert tjson["total_pairs"] > 0


@needs_mmap
@pytest.mark.parametrize("cmd", ["search", "easy-search"])
def test_live_finite_stage1_threshold(tmp_path, mini_assets, cmd):
    out = tmp_path / f"{cmd}_finite.tsv"
    cli.main(_live_cli_args(cmd, mini_assets, out, [
        "--stage1-thresh=0.0", "--stage1-min-k", "1", "--stage1-max-k", "3", "--max-out", "2",
    ]))
    lines = [ln for ln in out.read_text().splitlines() if ln.strip()]
    assert 0 < len(lines) <= 2 * len(PDBS)


@needs_mmap
@pytest.mark.parametrize("cmd", ["search", "easy-search"])
def test_live_gate_skip_rev_early_produces_output(tmp_path, mini_assets, cmd):
    if not kernels.has_rescore3d("sw_fast_0p_mmap"):
        pytest.skip("kernel without --rescore3d")
    out = tmp_path / f"{cmd}_gated.tsv"
    cli.main(_live_cli_args(cmd, mini_assets, out, [
        "--gate-enable", "--gate-mode", "sqrt_minl", "--gate-thresh", "2.0", "--skip-rev-early",
    ]))
    assert [ln for ln in out.read_text().splitlines() if ln.strip()]


@needs_mmap
def test_python_search_gate_hits_include_accepted_and_gated_out(tmp_path, mini_assets):
    if not kernels.has_rescore3d("sw_fast_0p_mmap"):
        pytest.skip("kernel without --rescore3d")
    pre = tmp_path / "pre3d_for_threshold.tsv"
    search_mod.search_to_file(mini_assets.db, mini_assets.db, tmp_path / "base.tsv",
                              topk=5, threads=2, rescore3d=True, dump_pre3d=pre)
    stats = []
    for ln in pre.read_text().splitlines():
        c = ln.split("\t")
        if c[6] == "1":
            stats.append(float(c[5]) / math.sqrt(min(int(c[2]), int(c[3]))))
    distinct = sorted(set(stats))
    assert len(distinct) >= 2
    threshold = distinct[len(distinct) // 2]
    hits = search_mod.search(
        mini_assets.db, mini_assets.db, None,
        topk=5, threads=2, rescore3d=True,
        gate_enable=True, gate_mode="sqrt_minl", gate_thresh=threshold,
        skip_rev_early=True,
    )
    assert hits
    assert any(h.is_gated_out for h in hits)
    assert any(not h.is_gated_out for h in hits)


_SCOPE_DIR_ENV = os.environ.get("ZEROP_SCOPE64_DIR", "")
_REF_SRC_ENV = os.environ.get("ZEROP_REF_SRC", "")
SCOPE_DIR = Path(_SCOPE_DIR_ENV) if _SCOPE_DIR_ENV else None
SCOPE_Q64 = (SCOPE_DIR / "scope_probe64_0p") if SCOPE_DIR else None
SCOPE_TARGET = (SCOPE_DIR / "scope_target_0p") if SCOPE_DIR else None
REF_SRC = Path(_REF_SRC_ENV) if _REF_SRC_ENV else None
REF_BIN_DIR = Path(os.environ.get("ZEROP_BIN") or (ROOT / "bin"))


def _mmap_db_exists(prefix):
    return prefix is not None and all(
        Path(str(prefix) + ext).is_file()
        for ext in (".meta", ".tier0_fp16", ".feat_u8", ".rscale_f32", ".aa", ".ca")
    )


SCOPE_READY = (
    _mmap_db_exists(SCOPE_Q64)
    and _mmap_db_exists(SCOPE_TARGET)
    and REF_SRC is not None
    and (REF_SRC / "zerop" / "search.py").is_file()
    and (REF_BIN_DIR / "sw_fast_0p_mmap").is_file()
)


@needs_mmap
@pytest.mark.skipif(not SCOPE_READY, reason="set ZEROP_SCOPE64_DIR and ZEROP_REF_SRC for SCOPe64 parity test")
def test_scope64_default_topk_search_to_file_parity(tmp_path):
    snippet = ("import sys; from zerop.search import search_to_file; "
               "search_to_file(sys.argv[1], sys.argv[2], sys.argv[3], threads=4)")
    outputs = []
    try:
        for tag, src in (("ref", REF_SRC), ("worktree", ROOT / "src")):
            out = tmp_path / f"scope64_{tag}.tsv"
            env = os.environ.copy()
            env["PYTHONPATH"] = str(src)
            env["ZEROP_BIN"] = str(REF_BIN_DIR)
            r = subprocess.run(
                [sys.executable, "-c", snippet, str(SCOPE_Q64), str(SCOPE_TARGET), str(out)],
                capture_output=True, text=True, env=env,
            )
            assert r.returncode == 0, r.stderr
            outputs.append(out)
        assert outputs[0].read_bytes() == outputs[1].read_bytes()
    finally:
        for out in outputs:
            out.unlink(missing_ok=True)


def test_cli_creates_parent_dirs_for_side_outputs(monkeypatch, captured_run, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(kernels, "has_rescore3d", lambda name: False)
    pre = tmp_path / "nested_pre" / "sub" / "pre3d.tsv"
    timing = tmp_path / "nested_time" / "timing.json"
    cli.main([
        "search", "qdb", "tdb", "-o", str(tmp_path / "nested_out" / "hits.tsv"),
        "--dump-pre3d", str(pre), "--timing-json", str(timing),
    ])
    assert pre.parent.is_dir()
    assert timing.parent.is_dir()
