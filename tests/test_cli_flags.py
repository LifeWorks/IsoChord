"""Tests for newly exposed zerop CLI search flags (--aa-weight, --no-rev, --tm-fast1, --stage1-thresh)."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from zerop import cli, search
from zerop.io import Entry


def _helix_entry(name: str, n: int = 40, phase: float = 0.0) -> Entry:
    t = np.arange(n, dtype=np.float32) * 1.75 + phase
    ca = np.stack([2.3 * np.cos(t), 2.3 * np.sin(t), 1.5 * np.arange(n, dtype=np.float32)], axis=1)
    # Build rough N, CA, C backbone
    bb = np.zeros((n, 3, 3), dtype=np.float32)
    bb[:, 1, :] = ca
    bb[:, 0, :] = ca + np.array([-0.5, 0.5, -0.5], dtype=np.float32)
    bb[:, 2, :] = ca + np.array([0.5, -0.5, 0.5], dtype=np.float32)
    from zerop.features import featurize
    from zerop.pool import domain_vector
    seg = np.zeros(n, dtype=np.int32)
    X = featurize(bb, seg)
    seq = "A" * n
    return Entry(name, ca, seq, X, seg, domain_vector(X, seg))


def test_cli_search_flags_forwarded(tmp_path: Path):
    captured = []

    def fake_run(kernel, args):
        captured.append((kernel, [str(a) for a in args]))
        out_p = Path(args[3])
        out_p.write_text("q1\tt1\t100.0\n")

    out_tsv = tmp_path / "hits.tsv"
    with patch("zerop.kernels.run", side_effect=fake_run), \
         patch("zerop.kernels.has_rescore3d", return_value=True):
        cli.main([
            "search", "qdb", "tdb", "-o", str(out_tsv),
            "--aa-weight", "0.0", "--no-rev", "--tm-fast1",
            "--stage1-thresh", "0.25", "--stage1-min-k", "5", "--stage1-max-k", "50",
            "--max-out", "25", "--threads", "2",
        ])

    assert len(captured) == 1
    kernel, args = captured[0]
    assert kernel == "sw_fast_0p_mmap"
    assert "--aa-weight" in args and args[args.index("--aa-weight") + 1] == "0.0"
    assert "--rev" not in args
    assert "--comp-bias" not in args
    assert "--rescore3d" in args
    assert "--tm-fast1" in args
    assert "--stage1-thresh" in args and args[args.index("--stage1-thresh") + 1] == "0.25"
    assert "--stage1-min-k" in args and args[args.index("--stage1-min-k") + 1] == "5"
    assert "--stage1-max-k" in args and args[args.index("--stage1-max-k") + 1] == "50"
    assert "--max-out" in args and args[args.index("--max-out") + 1] == "25"
    assert "--topk" not in args


def test_cli_search_end_to_end_no_rev_and_aa0(tmp_path: Path):
    e1 = _helix_entry("h1", 40, 0.0)
    e2 = _helix_entry("h2", 42, 0.2)
    db = search.createdb([e1, e2], tmp_path / "db")
    out_tsv = tmp_path / "hits.tsv"
    cli.main([
        "search", str(db), str(db), "-o", str(out_tsv),
        "--aa-weight", "0.0", "--no-rev", "--rescore3d", "off",
        "--stage1-thresh", "-1.0", "--threads", "2",
    ])
    lines = [ln for ln in out_tsv.read_text().splitlines() if ln.strip()]
    assert len(lines) >= 2


def test_gpu_diag_dispatch_and_csr_only_output(tmp_path):
    out = tmp_path / "shards" / "rank"
    index = tmp_path / "db.diagidx"
    with patch("zerop.kernels.run") as run, patch("zerop.kernels.has_rescore3d") as probe:
        cli.main(["search", "qdb", "tdb", "--gpu", "0", "--stage1-mode", "diag",
                  "--diag-d", "256", "--diag-bits", "1", "--diag-top2-band", "32",
                  "--diag-null", "empirical", "--diag-query-mode", "ternary", "--diag-reducer", "top3",
                  "--diag-znorm", "--diag-load-index", str(index), "--stage1-only",
                  "--out-bin", str(out), "--stage1-thresh=1.25", "--stage1-max-k", "50"])
        probe.assert_not_called()
    (kernel, args), _ = run.call_args
    assert kernel == "sw_fast_0p_gpu"
    assert args[:4] == ["search", "qdb", "tdb", "none"]
    assert out.parent.is_dir()
    for flag, expected in {
        "--gpu": 0, "--stage1-mode": "diag", "--diag-d": 256, "--diag-bits": 1,
        "--diag-top2-band": 32, "--diag-load-index": str(index), "--out-bin": str(out),
        "--diag-null": "empirical", "--diag-query-mode": "ternary", "--diag-reducer": "top3",
        "--stage1-thresh": 1.25, "--stage1-max-k": 50,
    }.items():
        assert args[args.index(flag) + 1] == expected
    assert "--diag-znorm" in args and "--stage1-only" in args
    assert "--rescore3d" not in args and "--topk" not in args


def test_search_to_file_gpu_forwards_zero_and_returns_prefix(tmp_path):
    prefix = tmp_path / "rank"
    with patch("zerop.kernels.run") as run:
        actual = search.search_to_file("qdb", "tdb", gpu=0, diag_d=512, diag_bits=1,
                                       diag_top2_band=0, diag_znorm=True, diag_load_index="db.diagidx",
                                       diag_null="gaussian", diag_query_mode="1bit", diag_reducer="top2",
                                       stage1_mode="diag", out_bin=prefix, stage1_only=True)
    (kernel, args), _ = run.call_args
    assert actual == prefix and kernel == "sw_fast_0p_gpu"
    assert args[:4] == ["search", "qdb", "tdb", "none"]
    for flag, value in (("--gpu", 0), ("--diag-d", 512), ("--diag-bits", 1), ("--diag-top2-band", 0),
                        ("--diag-null", "gaussian"), ("--diag-query-mode", "1bit"), ("--diag-reducer", "top2"),
                        ("--diag-load-index", "db.diagidx"), ("--out-bin", prefix)):
        assert args[args.index(flag) + 1] == value
    assert "--stage1-only" in args and "--diag-znorm" in args


def test_gpu_only_flags_report_how_to_enable_gpu(capsys, tmp_path):
    for flag, value in (("--stage1-mode", "tier0"), ("--diag-d", "256"), ("--diag-znorm", None),
                        ("--diag-null", "empirical"), ("--diag-query-mode", "ternary"),
                        ("--diag-reducer", "top3"),
                        ("--out-bin", "prefix"), ("--stage1-only", None)):
        cmd = ["search", "qdb", "tdb", flag] + ([value] if value is not None else [])
        with pytest.raises(SystemExit) as exc:
            cli.main(cmd)
        assert exc.value.code == 2
        error = capsys.readouterr().err
        assert flag in error and "require --gpu DEVICE" in error
    with pytest.raises(ValueError, match="--stage1-mode.*require --gpu"):
        search.search_to_file("qdb", "tdb", tmp_path / "hits", stage1_mode="tier0")
    with pytest.raises(ValueError, match="--stage1-only requires --out-bin"):
        search.search_to_file("qdb", "tdb", tmp_path / "hits", stage1_only=True, gpu=0)


def test_easy_search_diag_v6_flags(tmp_path):
    out = tmp_path / "rank"
    with patch("zerop.kernels.run") as run, patch("zerop.search.createdb", return_value="db"), \
         patch("zerop.cli._entries_from_inputs", return_value=[]):
        cli.main(["easy-search", "queries", "targets", "--gpu", "--stage1-mode", "diag",
                  "--diag-null", "empirical", "--diag-query-mode", "ternary", "--diag-reducer", "top3",
                  "--out-bin", str(out), "--stage1-only"])
    (kernel, args), _ = run.call_args
    assert kernel == "sw_fast_0p_gpu"
    for flag, value in (("--diag-null", "empirical"), ("--diag-query-mode", "ternary"), ("--diag-reducer", "top3")):
        assert args[args.index(flag) + 1] == value


def test_python_search_diag_v6_requires_diag_gpu_mode(tmp_path):
    with pytest.raises(ValueError, match="require --stage1-mode diag"):
        search.search("qdb", "tdb", tmp_path / "hits", gpu=0, stage1_mode="tier0", diag_reducer="top3")
    with pytest.raises(ValueError, match="--diag-reducer must be top2 or top3"):
        search.search("qdb", "tdb", tmp_path / "hits", gpu=0, stage1_mode="diag", diag_reducer="top4")


def test_python_search_forwards_diag_v6_flags(tmp_path):
    out = tmp_path / "hits.tsv"
    out.write_text("q\tt\t123\n")
    with patch("zerop.kernels.run") as run:
        hits = search.search("qdb", "tdb", out, gpu=0, stage1_mode="diag",
                             diag_null="empirical", diag_query_mode="ternary", diag_reducer="top3")
    assert len(hits) == 1
    (kernel, args), _ = run.call_args
    assert kernel == "sw_fast_0p_gpu"
    for flag, value in (("--diag-null", "empirical"), ("--diag-query-mode", "ternary"), ("--diag-reducer", "top3")):
        assert args[args.index(flag) + 1] == value


@pytest.mark.parametrize("positive_level, expected_cutoff", [(None, 2.0), ("fold_incl", 8.0)])
def test_calibrate_crc_positive_level(tmp_path, capsys, positive_level, expected_cutoff):
    labels = tmp_path / "scope.txt"
    labels.write_text("a.1.1.1\na.1.1.1\na.1.2.1\na.2.1.1\na.2.2.1\n")
    scores = tmp_path / "scores.npy"
    np.save(scores, [[100., 8, 2, 0, 0], [8., 100, 2, 0, 0], [2., 2, 100, 0, 0],
                     [0., 0, 0, 100, 8], [0., 0, 0, 8, 100]])
    args = ["calibrate-crc", str(scores), "--labels", str(labels), "--alpha", "0.60"]
    if positive_level:
        args += ["--positive-level", positive_level]
    cli.main(args)
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["positive_level"] == (positive_level or "fold_excl")
    assert receipt["n_units"] == 2 and receipt["certified"]
    assert receipt["lambda_"] == expected_cutoff
