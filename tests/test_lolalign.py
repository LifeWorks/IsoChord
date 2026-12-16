"""LoL-align protocol, CLI, and optional live-backend tests."""

from __future__ import annotations

import csv
import ctypes
import gzip
import json
import math
import os
import struct
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

from zerop import LolAlignHit, LolAlignNotFound, Stage2CRCLookup, cli, lolalign_hits
from zerop import constants as K
from zerop import kernels
from zerop import lolalign as lol
from zerop.calibrate import CRC_LEVELS, CRC_TABLES, SVA_TABLES, SVALookup, default_cal_table
from zerop.io import Entry, write_set
from zerop.lolalign import select_lolalign_shortlist
from zerop.search import Hit, createdb, featurize_files

DATA = Path(__file__).with_name("data")
QUERY = "d1abaa_"
RELATED = "d1egra_"
UNRELATED = "d1afia_"
QUERY_PATH = DATA / f"{QUERY}.ent"
TARGET_PATHS = [DATA / f"{name}.ent" for name in (RELATED, UNRELATED)]
HITS = [Hit(QUERY, UNRELATED, 20.0, 0.1, 0.2), Hit(QUERY, RELATED, 10.0, 0.3, 0.4)]
HEADER = ("query target lol_score lol_prob zerop_score zerop_lddt zerop_tm alnlen fident "
          "qstart qend tstart tend lddt tm_score qaln taln").split()


def _have_mmap_kernel():
    try:
        kernels.find_kernel("sw_fast_0p_mmap")
        return True
    except kernels.KernelNotFound:
        return False


needs_mmap = pytest.mark.skipif(not _have_mmap_kernel(), reason="sw_fast_0p_mmap not built")


def _tsv(text):
    return list(csv.DictReader(text.splitlines(), delimiter="\t"))


def _write_headers(prefix, entries):
    offset = 0
    with Path(f"{prefix}_h").open("wb") as blob, Path(f"{prefix}_h.index").open("w") as index:
        for key, header in entries:
            data = f"{header}\n\0".encode()
            index.write(f"{key}\t{offset}\t{len(data)}\n")
            blob.write(data)
            offset += len(data)


@pytest.fixture
def no_backend(monkeypatch):
    monkeypatch.delenv("ZEROP_FOLDSEEK_BIN", raising=False)
    monkeypatch.delenv("ZEROP_LOLALIGN_LIB", raising=False)
    monkeypatch.setattr(lol.shutil, "which", lambda name: None)


@pytest.fixture
def mock_foldseek(tmp_path, monkeypatch, no_backend):
    script = tmp_path / "mock-foldseek"
    events = tmp_path / "foldseek.jsonl"
    monkeypatch.setenv("MOCK_FOLDSEEK_LOG", str(events))
    script.write_text(f"#!{sys.executable}\n" + textwrap.dedent(r'''
        import json
        import os
        import sys
        from pathlib import Path

        command, *args = sys.argv[1:]
        event = {"command": command, "args": args}
        if command == "lolalign" and args == ["-h"]:
            print("usage: foldseek lolalign --lolalign-multidomain --candidate-seeds --refine-seeds")
        elif command == "createdb":
            stage, db = map(Path, args[:2])
            files = sorted(stage.iterdir())
            event["files"] = {p.name: p.read_text() for p in files}
            # Assign keys independent of order or filename to test the header join.
            offset = 0
            with Path(f"{db}_h").open("wb") as blob, Path(f"{db}_h.index").open("w") as index:
                names = [p.stem for p in reversed(files)]
                if os.environ.get("MOCK_FOLDSEEK_CHAINS") and stage.name == "q_stage":
                    names = [f"{name}_{chain}" for name in names for chain in ("A", "B")]
                for i, name in enumerate(names, 7):
                    data = (name + "\n\0").encode()
                    index.write(f"{i}\t{offset}\t{len(data)}\n")
                    blob.write(data)
                    offset += len(data)
        elif command == "lolalign":
            if "-a" not in args:
                raise SystemExit("lolalign requires -a to write a backtrace")
            if os.environ.get("MOCK_FOLDSEEK_FAIL"):
                print("failed to align the shortlist", file=sys.stderr)
                raise SystemExit(7)
            pref = Path(args[2])
            event["data"] = pref.read_bytes().decode()
            event["index"] = Path(f"{pref}.index").read_text()
            event["dbtype"] = list(Path(f"{pref}.dbtype").read_bytes())
        elif command == "convertalis":
            qdb, tdb, aln, output = map(Path, args[:4])
            columns = args[args.index("--format-output") + 1].split(",")
            seqs = "\tA-DE\tACDE" if columns[-2:] == ["qaln", "taln"] else ""
            qnames, tnames = {}, {}
            for db, names in [(qdb, qnames), (tdb, tnames)]:
                blob = Path(f"{db}_h").read_bytes()
                for line in Path(f"{db}_h.index").read_text().splitlines():
                    key, offset, size = map(int, line.split())
                    names[key] = blob[offset:offset+size].decode().split()[0].strip("\0")
            pref = aln.with_name("pref")
            data = pref.read_bytes()
            with output.open("w") as f:
                for line in Path(f"{pref}.index").read_text().splitlines():
                    qkey, offset, size = map(int, line.split())
                    for match in data[offset:offset+size-1].decode().splitlines():
                        tkey = int(match.split()[0])
                        # Emit duplicate results and give the weaker 0p hit a stronger LoL score.
                        score, prob = (0.6254, 0.9588) if tnames[tkey] == "t1" else (0.4, 0.0214)
                        for s in [0.1, score]:
                            f.write(f"{qnames[qkey]}\t{tnames[tkey]}\t{s:.3E}\t{prob:.4f}\t4\t0.75"
                                    f"\t1\t3\t2\t5\t0.7\t0.6{seqs}\n")
        else:
            raise SystemExit(f"unexpected command: {command}")
        with open(os.environ["MOCK_FOLDSEEK_LOG"], "a") as log:
            print(json.dumps(event), file=log)
    ''').lstrip())
    script.chmod(0o755)
    monkeypatch.setenv("ZEROP_FOLDSEEK_BIN", str(script))

    def read_events():
        return [json.loads(line) for line in events.read_text().splitlines()]

    return script, read_events


@pytest.fixture(scope="module")
def dbs(tmp_path_factory):
    if not _have_mmap_kernel():
        pytest.skip("sw_fast_0p_mmap not built")
    folder = tmp_path_factory.mktemp("lolalign-dbs")
    entries = featurize_files([QUERY_PATH, *TARGET_PATHS], workers=1)
    db = createdb(entries, folder / "raw")
    compressed = createdb(entries, folder / "compressed")
    kernels.run("sw_fast_0p_mmap", ["compressca", compressed, "--verify"])
    Path(f"{compressed}.ca").unlink()
    return db, compressed, entries


@pytest.fixture
def hits_tsv(tmp_path):
    path = tmp_path / "hits.tsv"
    path.write_text(f"query\ttarget\tscore\tlddt\ttm\n{QUERY}\t{UNRELATED}\t20\t0.1\t0.2\n"
                    f"{QUERY}\t{RELATED}\t10\t0.3\t0.4\n")
    return path


def test_stage2_crc_exact_values_and_conservative_grid():
    lookup = Stage2CRCLookup(mode="legacy")
    assert lookup.threshold(0.12) == {
        "threshold": 66.3925, "alpha_requested": 0.12, "alpha_certified": 0.10,
        "level": "sfam_excl", "table": "scope_aa14_legacy", "cal_cfnr": 0.0881, "crc_upper": 0.0983,
        "mean_k_cal": 613.11, "median_k_cal": 565.0, "n_clusters": 89, "n_eligible_queries": 999,
    }
    assert lookup.threshold(0.25)["alpha_certified"] == 0.25
    assert lookup.threshold(0.25 - 5e-13)["alpha_certified"] == 0.25
    assert lookup.threshold(0.99)["alpha_certified"] == 0.50
    assert lookup.threshold(0.20)["threshold"] == 174.4679
    assert lookup.threshold(0.30, "fold_excl")["threshold"] == 70.7353


@pytest.mark.parametrize("table", CRC_TABLES)
@pytest.mark.parametrize("level", CRC_LEVELS)
def test_stage2_crc_uses_all_packaged_tables_and_levels(table, level):
    assert set(CRC_TABLES) == {name for name in SVA_TABLES if name.endswith("_legacy")}
    lookup = Stage2CRCLookup(table, mode="legacy")
    low = lookup.threshold(0.35, level)
    high = lookup.threshold(0.50, level)
    assert low["table"] == table and low["level"] == level
    assert low["threshold"] <= high["threshold"]
    assert low["crc_upper"] <= low["alpha_certified"] == 0.30 < low["alpha_requested"]
    assert high["crc_upper"] <= high["alpha_certified"] == 0.50
    assert high["n_clusters"] > 0 and high["n_eligible_queries"] > 0


@pytest.mark.parametrize("alias,level", [
    ("sfam", "superfamily"), ("hom", "superfamily"), ("homology", "superfamily"),
    ("top", "fold"), ("topology", "fold"), ("hom_excl", "sfam_excl"), ("top_excl", "fold_excl"),
])
def test_stage2_crc_level_aliases(alias, level):
    lookup = Stage2CRCLookup(mode="legacy")
    assert lookup.threshold(0.30, alias) == lookup.threshold(0.30, level)


@pytest.mark.parametrize("alpha", [0.0, -0.1, 1.0, float("nan"), float("inf"), -float("inf")])
def test_stage2_crc_rejects_invalid_alpha(alpha):
    with pytest.raises(ValueError, match=r"FNR alpha must be finite and in \(0, 1\)"):
        Stage2CRCLookup(mode="legacy").threshold(alpha)


def test_stage2_crc_rejects_uncertifiable_grid_requests():
    lookup = Stage2CRCLookup(mode="legacy")
    with pytest.raises(ValueError, match=r"fold_excl.*min_achievable_crc_bound=0.1187.*alpha >= 0.15"):
        lookup.threshold(0.10, "fold_excl")
    # A request can exceed the minimum bound and still lack a certified grid point.
    with pytest.raises(ValueError, match=r"fold_excl.*alpha >= 0.15"):
        lookup.threshold(0.14, "fold_excl")
    with pytest.raises(ValueError, match="Unknown calibration table"):
        Stage2CRCLookup("unknown", mode="legacy")
    with pytest.raises(ValueError, match="Unknown CRC level"):
        lookup.threshold(0.30, "family")


def test_default_cal_table_matches_aa_weight_and_panel(capsys):
    assert default_cal_table(None) == "scope_aa14"
    assert default_cal_table(K.AA_WEIGHT + 5e-7, "cath") == "cath_aa14"
    assert default_cal_table(0.0, "cath") == "cath_aa00"
    assert capsys.readouterr().err == ""
    assert default_cal_table(2.0) == "scope_aa14"
    assert "no calibration table for aa_weight=2" in capsys.readouterr().err


def test_shortlist_default_top_and_all_select_unique_hits_per_query():
    hits = [Hit(q, str(i), 110 - i) for i in range(110) for q in ("q1", "q2")]
    best_duplicate = Hit("q1", "0", 111)
    hits.append(best_duplicate)
    assert select_lolalign_shortlist(iter(hits), top=1) == [best_duplicate, hits[1]]
    assert len(select_lolalign_shortlist(hits)) == 200
    assert len(select_lolalign_shortlist(hits, top=0)) == 220


def test_shortlist_fnr_includes_cutoff_ties_and_uses_certified_grid():
    hits = [Hit("q", "above", 70.0, 0.5, 0.5), Hit("q", "tie", 66.3925, 0.5, 0.5),
            Hit("q", "below", 66.3924, 0.5, 0.5)]
    assert select_lolalign_shortlist(hits, score_mode="legacy", fnr=0.12) == hits[:2]
    assert select_lolalign_shortlist(hits, score_mode="legacy", fnr=0.12, cal_table="cath_aa14_legacy") == []


@pytest.mark.parametrize("level,key", [
    ("family", "fam_p"), ("sfam_excl", "sfam_p"), ("superfamily", "sfam_p"),
    ("fold_excl", "fold_p"), ("topology", "fold_p"),
])
def test_shortlist_min_prob_includes_ties_and_uses_inclusive_sva(level, key):
    scores = [240.0, 90.0, 5.0]
    hits = [Hit("q", str(i), score, 0.0, 0.0) for i, score in enumerate(scores)]
    probabilities = SVALookup("cath_aa00").predict(scores)
    assert probabilities[key][0] > probabilities[key][1] > probabilities[key][2]
    assert select_lolalign_shortlist(hits, min_prob=probabilities[key][1], level=level,
                                    cal_table="cath_aa00") == hits[:2]


def test_shortlist_min_score_and_rank_bounds_apply_per_query():
    a, b, c = [Hit("q1", str(i), score) for i, score in enumerate([120, 100, 90])]
    d, e, f = [Hit("q2", str(i), score) for i, score in enumerate([170, 150, 100])]
    g = Hit("q3", "single", -10)
    hits = [a, d, b, e, c, f, g]
    assert select_lolalign_shortlist(hits, min_score=100) == [a, b, d, e, f]
    assert select_lolalign_shortlist(hits, min_score=130, min_k=2, max_k=2) == [a, b, d, e, g]
    assert select_lolalign_shortlist(hits, min_score=100, max_k=2) == [a, b, d, e]
    assert select_lolalign_shortlist(hits, min_score=100, min_k=3) == [a, b, c, d, e, f, g]
    assert select_lolalign_shortlist(hits, min_score=200) == []


@pytest.mark.parametrize("options,message", [
    (dict(top=0, fnr=0.2), "mutually exclusive"),
    (dict(min_prob=0.25, min_score=100), "mutually exclusive"),
    (dict(top=-1), "top >= 0"), (dict(min_k=1), "require fnr"),
    (dict(min_score=10, min_k=-1), "min_k and max_k >= 0"),
    (dict(min_score=10, max_k=-1), "min_k and max_k >= 0"),
    (dict(min_score=10, min_k=3, max_k=2), "min_k <= max_k"),
    (dict(min_score=float("inf")), "min_score must be finite"),
    (dict(min_prob=0.0), "min_prob must be finite"),
    (dict(min_prob=1.1), "min_prob must be finite"),
    (dict(min_prob=float("nan")), "min_prob must be finite"),
])
def test_shortlist_rejects_invalid_options(options, message):
    with pytest.raises(ValueError, match=message):
        select_lolalign_shortlist([], **options)


def test_shortlist_checks_each_hit_for_both_rescore_columns():
    hits = [Hit("q", "a", 300, 0.0, 0.0), Hit("q", "b", 1, 0.0)]
    with pytest.raises(ValueError, match="--rescore3d on"):
        select_lolalign_shortlist(hits, score_mode="legacy", fnr=0.20, max_k=1)
    with pytest.raises(ValueError, match="finite lDDT and TM"):
        select_lolalign_shortlist([Hit("q", "a", 300, float("nan"), 0.5)], score_mode="legacy", fnr=0.20)
    assert select_lolalign_shortlist(hits, score_mode="legacy", fnr=0.20, max_k=1, force_cal=True) == hits[:1]


def test_shortlist_library_defaults_match_cli_and_accept_aa_weight():
    # Default level for min_prob is fold (matching CLI), and level=None works cleanly.
    scores = [180.0, 90.0]
    hits = [Hit("q", str(i), s, 0.5, 0.5) for i, s in enumerate(scores)]
    probs = SVALookup("scope_aa14").predict(scores)
    mid = 0.5 * (probs["fold_p"][1] + probs["fold_p"][0])
    assert select_lolalign_shortlist(hits, min_prob=mid) == select_lolalign_shortlist(hits, min_prob=mid, level="fold")
    assert select_lolalign_shortlist(hits, min_prob=mid, level=None) == hits[:1]
    # aa_weight=0.0 routes to scope_aa00 rather than scope_aa14.
    cut_aa14 = Stage2CRCLookup("scope_aa14_legacy", mode="legacy").threshold(0.20, "sfam_excl")["threshold"]
    cut_aa00 = Stage2CRCLookup("scope_aa00_legacy", mode="legacy").threshold(0.20, "sfam_excl")["threshold"]
    assert cut_aa00 < cut_aa14
    mid_score = 0.5 * (cut_aa00 + cut_aa14)
    mid_hit = [Hit("q", "mid", mid_score, 0.5, 0.5)]
    assert select_lolalign_shortlist(mid_hit, score_mode="legacy", fnr=0.20, aa_weight=0.0) == mid_hit
    assert select_lolalign_shortlist(mid_hit, score_mode="legacy", fnr=0.20, aa_weight=K.AA_WEIGHT) == []


def test_foldseek_discovery(mock_foldseek, monkeypatch, tmp_path):
    script, _ = mock_foldseek
    assert lol.find_foldseek_lolalign() == script
    monkeypatch.delenv("ZEROP_FOLDSEEK_BIN")
    monkeypatch.setattr(lol.shutil, "which", lambda name: str(script))
    assert lol.resolve_backend().path == script

    old = tmp_path / "old"
    old.write_text("#!/bin/sh\nprintf 'Unknown command lolalign\\n' >&2\n")
    old.chmod(0o755)
    with pytest.raises(LolAlignNotFound, match="does not support lolalign"):
        lol.find_foldseek_lolalign(old)
    old.write_text("#!/bin/sh\nprintf '%s\\n' '--lolalign-multidomain' >&2\nexit 1\n")
    assert lol.find_foldseek_lolalign(old) == old


def test_foldseek_probe_uses_timeout(monkeypatch, tmp_path):
    exe = tmp_path / "foldseek"

    def timeout(args, *, timeout, **kwargs):
        assert args == [str(exe), "lolalign", "-h"]
        assert timeout == 10
        raise subprocess.TimeoutExpired(args, timeout)

    monkeypatch.setattr(lol.subprocess, "run", timeout)
    with pytest.raises(LolAlignNotFound, match="Could not probe.*timed out"):
        lol.find_foldseek_lolalign(exe)


def test_foldseek_probe_rejects_true():
    with pytest.raises(LolAlignNotFound, match="does not support lolalign"):
        lol.find_foldseek_lolalign("/bin/true")


@pytest.mark.parametrize("command", ("search", "easy-search"))
@pytest.mark.parametrize("args", [
    ["--lolalign-top", "0"], ["--lolalign-multidomain", "0"], ["--lolalign-backend", "auto"],
    ["--foldseek-bin", "executable"], ["--lolalign-lib", "library"],
    ["--lolalign-candidate-seeds", "10"], ["--lolalign-refine-seeds", "0"],
    ["--lolalign-keep-zerop", "raw.tsv"], ["--no-aln-seq"],
    ["--lolalign-fnr", "0.20"], ["--lolalign-min-prob", "0.25"], ["--lolalign-min-score", "175"],
    ["--lolalign-level", "fold_excl"], ["--lolalign-table", "cath_aa14"],
    ["--lolalign-min-k", "0"], ["--lolalign-max-k", "0"], ["--lolalign-force-cal"],
])
def test_search_flags_require_lolalign(command, args, capsys):
    with pytest.raises(SystemExit) as exit_info:
        cli.main([command, "q", "t", *args])
    assert exit_info.value.code == 2
    assert f"{args[0]} requires --lolalign" in capsys.readouterr().err


@pytest.mark.parametrize("flag,value", [("top", "-1"), ("candidate-seeds", "0"), ("refine-seeds", "-1")])
@pytest.mark.parametrize("integrated", (True, False))
def test_seed_and_top_validation(flag, value, integrated, capsys):
    if integrated:
        argv = ["search", "q", "t", "--lolalign"]
        flag = f"lolalign-{flag}"
    else:
        argv = ["lolalign", "hits.tsv", "-o", "out.tsv", "--query-db", "q"]
    with pytest.raises(SystemExit) as exit_info:
        cli.main([*argv, f"--{flag}", value])
    assert exit_info.value.code == 2
    assert f"--{flag} must be" in capsys.readouterr().err


@pytest.mark.parametrize("command", ("search", "easy-search", "lolalign"))
@pytest.mark.parametrize("flags,message", [
    (["--top", "0", "--fnr", "0.20"], "not allowed with argument"),
    (["--fnr", "0.20", "--min-prob", "0.25"], "not allowed with argument"),
    (["--min-k", "0"], "requires"), (["--max-k", "0"], "requires"),
    (["--fnr", "0.10", "--level", "fold_excl"], "min_achievable_crc_bound=0.1187"),
    (["--min-score", "nan"], "min_score must be finite"),
    (["--min-prob", "1.2"], "min_prob must be finite"),
    (["--level", "fold_excl"], "requires"),
    (["--table", "cath_aa14"], "requires"),
    (["--top", "10", "--level", "fold_excl"], "requires"),
    (["--min-score", "100", "--table", "scope_aa14"], "requires"),
])
def test_cli_cutoff_validation_precedes_backend_discovery(command, flags, message, monkeypatch, capsys):
    def unexpected(*args):
        pytest.fail("validation reached backend discovery")

    monkeypatch.setattr(cli, "resolve_backend", unexpected)
    if command == "lolalign":
        argv = [command, "hits.tsv", "-o", "out.tsv", "--query-db", "q", "--score-mode", "legacy"]
    else:
        argv = [command, "q", "t", "--lolalign", "--rescore3d", "legacy"]
        flags = ["--lolalign-" + flag[2:] if flag.startswith("--") else flag for flag in flags]
    with pytest.raises(SystemExit) as exit_info:
        cli.main([*argv, *flags])
    assert exit_info.value.code == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("rescore", ["auto", "on", "off"])
@pytest.mark.parametrize("force", [False, True])
def test_search_crc_rejects_other_score_modes(rescore, force, capsys):
    argv = ["search", "q", "t", "--lolalign", "--lolalign-fnr", "0.20", "--rescore3d", rescore]
    if force:
        argv.append("--lolalign-force-cal")
    with pytest.raises(SystemExit) as exit_info:
        cli.main(argv)
    assert exit_info.value.code == 2
    assert "requires --rescore3d legacy" in capsys.readouterr().err


def test_crc_rejects_mit_mode_even_with_an_explicit_legacy_table():
    with pytest.raises(ValueError, match="MIT scores need a CRC refit"):
        Stage2CRCLookup("scope_aa14_legacy", mode="mit")
    with pytest.raises(ValueError, match="MIT scores need a CRC refit"):
        select_lolalign_shortlist([], fnr=0.20, force_cal=True, cal_table="scope_aa14_legacy")


def test_search_sva_requires_rescore3d_unless_forced(monkeypatch, mock_foldseek, capsys):
    runs = []
    monkeypatch.setattr(cli, "cmd_search", runs.append)
    argv = ["search", "q", "t", "--lolalign", "--lolalign-min-prob", "0.25"]
    with pytest.raises(SystemExit) as exit_info:
        cli.main([*argv, "--rescore3d", "off"])
    assert exit_info.value.code == 2 and not runs
    assert "requires --rescore3d on or --lolalign-force-cal" in capsys.readouterr().err
    cli.main([*argv, "--rescore3d", "off", "--lolalign-force-cal"])
    assert runs[0].lolalign_options["force_cal"] is True
    monkeypatch.setattr(kernels, "has_rescore3d", lambda _name: False)
    with pytest.raises(SystemExit) as exit_info:
        cli.main(argv)
    assert exit_info.value.code == 2
    assert "requires --rescore3d on or --lolalign-force-cal" in capsys.readouterr().err


@pytest.mark.parametrize("command,flag", [
    ("search", "--lolalign-force-cal"),
    ("lolalign", "--force"),
])
def test_force_cal_rejected_outside_calibrated_modes(command, flag, capsys):
    argv = (["search", "q", "t", "--lolalign", "--lolalign-min-score", "100", flag]
            if command == "search" else
            ["lolalign", "hits.tsv", "-o", "out.tsv", "--query-db", "q", "--min-score", "100", flag])
    with pytest.raises(SystemExit) as exit_info:
        cli.main(argv)
    assert exit_info.value.code == 2
    assert f"{flag} requires" in capsys.readouterr().err


@pytest.mark.parametrize("command", ("search", "easy-search"))
@pytest.mark.parametrize("flags,topk,level,expect_stage1_warn", [
    (["--lolalign-fnr", "0.20"], 4096, "sfam_excl", False),
    (["--lolalign-fnr", "0.20", "--topk", "23"], 23, "sfam_excl", True),
    (["--lolalign-fnr", "0.20", "--stage1-thresh", "0.1"], None, "sfam_excl", True),
    (["--lolalign-fnr", "0.20", "--max-out", "500"], 4096, "sfam_excl", True),
    (["--lolalign-min-prob", "0.25"], 1000, "fold", False),
])
def test_search_cutoff_default_topk_and_level(command, flags, topk, level, expect_stage1_warn,
                                              monkeypatch, mock_foldseek, capsys):
    runs = []
    monkeypatch.setattr(cli, "cmd_" + command.replace("-", "_"), runs.append)
    legacy = "--lolalign-fnr" in flags
    cli.main([command, "q", "t", "--lolalign", "--aa-weight", "0",
              "--rescore3d", "legacy" if legacy else "on", *flags])
    run, = runs
    err = capsys.readouterr().err
    assert cli._search_kwargs(run)["topk"] == topk
    assert run.lolalign_options["level"] == level
    assert run.lolalign_options["cal_table"] == ("scope_aa00_legacy" if legacy else "scope_aa00")
    assert ("calibrated at Stage-1 --topk 4096" in err) == expect_stage1_warn


def test_search_calibration_warns_on_score_modifiers_and_table_mismatch(monkeypatch, mock_foldseek, capsys):
    runs = []
    monkeypatch.setattr(cli, "cmd_search", runs.append)
    cli.main(["search", "q", "t", "--lolalign", "--lolalign-fnr", "0.20",
              "--rescore3d", "legacy", "--tm-fast1", "--no-rev", "--aa-weight", "0",
              "--lolalign-table", "scope_aa14_legacy"])
    err = capsys.readouterr().err
    assert "--tm-fast1, --no-rev" in err
    assert "explicit calibration table scope_aa14_legacy was calibrated at aa_weight=1.4" in err


@pytest.mark.parametrize("command", ("search", "easy-search"))
@pytest.mark.parametrize("flags,message", [
    ([], "Alternatively, pass --lolalign-lib"),
    (["--lolalign-backend", "foldseek", "--foldseek-bin", "missing"], "Could not probe Foldseek"),
    (["--lolalign-backend", "0p-lib", "--lolalign-lib", "missing"], "shared library does not exist"),
])
def test_unavailable_backend_stops_before_search(command, flags, message, monkeypatch, no_backend, capsys):
    def unexpected(_):
        pytest.fail("search started before LoL-align discovery")

    monkeypatch.setattr(cli, "cmd_search", unexpected)
    monkeypatch.setattr(cli, "cmd_easy_search", unexpected)
    with pytest.raises(SystemExit) as exit_info:
        cli.main([command, "q", "t", "--lolalign", *flags])
    assert exit_info.value.code == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("flags,message", [
    ([], "choose one LoL-align query source"),
    (["--query-db", "q", "--query", "q.pdb"], "choose one LoL-align query source"),
    (["--query-db", "q", "--target", "t.pdb"], "--target requires --query"),
    (["--query", "q.pdb", "--target-fsdb", "tdb"], "--target-fsdb requires --query-fsdb"),
    (["--query-fsdb", "q", "--backend", "0p-lib"], "--query-fsdb requires the foldseek backend"),
])
def test_dedicated_sources_validation(flags, message, capsys):
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["lolalign", "hits.tsv", "-o", "out.tsv", *flags])
    assert exit_info.value.code == 2
    assert message in capsys.readouterr().err


def test_keep_zerop_requires_distinct_output(capsys):
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["search", "q", "t", "--lolalign", "-o", "-", "--lolalign-keep-zerop", "/dev/stdout"])
    assert exit_info.value.code == 2
    assert "must be different destinations" in capsys.readouterr().err


def test_prefilter_layout(tmp_path):
    pref = tmp_path / "pref"
    lol._write_prefilter_db(pref, {8: [100], 3: [9, 12]})
    first, second = b"9\t100\t0\n12\t100\t0\n\0", b"100\t100\t0\n\0"
    assert pref.read_bytes() == first + second
    assert Path(f"{pref}.index").read_text() == f"3\t0\t{len(first)}\n8\t{len(first)}\t{len(second)}\n"
    assert Path(f"{pref}.dbtype").read_bytes() == struct.pack("<I", 7)


def test_read_foldseek_headers(tmp_path):
    db = tmp_path / "fs"
    _write_headers(db, [(9, "second.cif.gz annotated"), (1, "first.pdb")])
    assert lol._read_foldseek_headers(db) == {9: "second.cif.gz", 1: "first.pdb"}
    Path(f"{db}_h.index").write_text("0\t0\t1000\n")
    with pytest.raises(ValueError, match="Invalid Foldseek header record"):
        lol._read_foldseek_headers(db)


def test_mmap_raw_and_d16(dbs):
    raw, compressed, entries = dbs
    with lol.MmapDbReader(raw) as raw_reader, lol.MmapDbReader(compressed) as d16_reader:
        for entry in entries:
            seq, ca = raw_reader.get_seq_ca(entry.name)
            assert seq == entry.seq
            np.testing.assert_array_equal(ca, entry.ca)
            assert ca.dtype == np.float32
            raw_entry = raw_reader.get_entry(entry.name)
            d16_entry = d16_reader.get_entry(entry.name)
            np.testing.assert_array_equal(d16_entry.ca.view(np.uint32), raw_entry.ca.view(np.uint32))
            np.testing.assert_array_equal(d16_entry.feat, raw_entry.feat)
            np.testing.assert_allclose(d16_entry.feat, entry.feat, atol=0.006)
        with pytest.raises(ValueError, match="missing from 0p database"):
            raw_reader.get_seq_ca("missing")


@needs_mmap
def test_mmap_hash_lookup(tmp_path):
    # The first two names have the same 32-bit FNV-1a hash.
    names = ["costarring", "liquid", "d1abaa_", "1abc_A", "1abc_B"]
    entries = []
    for i, name in enumerate(names, 1):
        ca = np.arange(i * 3, dtype=np.float32).reshape(i, 3)
        entries.append(Entry(name, ca, "A" * i, np.ones((i, K.DIM), np.float32),
                             np.zeros(i, np.int32), np.ones(K.TIER0_DIM, np.float32)))
    db = createdb(entries, tmp_path / "db")
    with lol.MmapDbReader(db) as reader:
        assert [reader.find_name(name) for name in names] == list(range(len(entries)))
        assert reader.find_name("missing") is None
        for entry in entries:
            seq, ca = reader.get_seq_ca(entry.name)
            assert seq == entry.seq
            np.testing.assert_array_equal(ca, entry.ca)
        with pytest.raises(ValueError, match="missing from 0p database.*--target-db"):
            reader.get_entry("missing")


@needs_mmap
def test_mmap_d16_jumps_and_crc(tmp_path):
    ca = np.array([[np.nan, 0, 0], [2, 3, 4], [41.23, 42, 43], [41.231, 42.002, 43.003]], dtype=np.float32)
    entry = Entry("edge", ca, "ACDE", np.ones((4, K.DIM), np.float32),
                  np.zeros(4, np.int32), np.ones(K.TIER0_DIM, np.float32))
    db = createdb([entry], tmp_path / "db")
    kernels.run("sw_fast_0p_mmap", ["compressca", db, "--verify"])
    with lol.MmapDbReader(db) as reader:
        seq, decoded = reader.get_seq_ca(entry.name)
        assert seq == entry.seq
        np.testing.assert_array_equal(decoded.view(np.uint32), ca.view(np.uint32))
    meta = Path(f"{db}.meta")
    record = bytearray(meta.read_bytes())
    record[64 + 16] ^= 1
    meta.write_bytes(record)
    with pytest.raises(ValueError, match="DomRec CRC32 mismatch"):
        lol.MmapDbReader(db)


def test_mock_rank_join_cap_stage_and_dedup(mock_foldseek, tmp_path):
    _, events = mock_foldseek
    compressed = tmp_path / f"{UNRELATED}.pdb.gz"
    with gzip.open(compressed, "wt") as f:
        f.write(TARGET_PATHS[1].read_text())
    cif = tmp_path / f"{RELATED}.cif.gz"
    with gzip.open(cif, "wt") as f:
        f.write("data_test\n#\n")
    hits = [HITS[0], Hit(QUERY, UNRELATED, 1.0), HITS[1], Hit(QUERY, "not-staged", 1.0)]
    result = lolalign_hits(hits, query_paths=QUERY_PATH, target_paths=tmp_path, top=2,
                           multidomain=0, candidate_seeds=12, refine_seeds=0, threads=2)
    assert [r.target for r in result] == [RELATED, UNRELATED]
    assert all(isinstance(r, LolAlignHit) for r in result)
    assert [(r.lol_score, r.lol_prob, r.zerop_score, r.zerop_lddt, r.zerop_tm) for r in result] == [
        (0.6254, 0.9588, 10.0, 0.3, 0.4), (0.4, 0.0214, 20.0, 0.1, 0.2),
    ]
    _, query, target, align, convert = events()
    assert query["files"] == {"q0.pdb": QUERY_PATH.read_text()}
    assert target["files"] == {"t0.pdb": TARGET_PATHS[1].read_text(), "t1.cif": "data_test\n#\n"}
    assert align["args"][4:] == ["--lolalign-multidomain", "0", "--candidate-seeds", "12",
                                 "--refine-seeds", "0", "-a", "--threads", "2", "-v", "1"]
    assert align["dbtype"] == [7, 0, 0, 0]
    assert align["data"] == "8\t100\t0\n7\t100\t0\n\0"
    assert convert["args"][4:6] == ["--format-output",
                                   "query,target,evalue,bits,alnlen,fident,qstart,qend,tstart,tend,lddt,alntmscore,qaln,taln"]


def test_foldseek_db_source_warns_and_defaults_target(mock_foldseek, hits_tsv, tmp_path, capsys):
    _, events = mock_foldseek
    prefix = tmp_path / "prebuilt"
    _write_headers(prefix, [(52, f"{QUERY}.ent.gz original query"), (14, f"{RELATED}.CIF")])
    cli.main(["lolalign", str(hits_tsv), "-o", "-", "--query-fsdb", str(prefix), "--threads", "2"])
    captured = capsys.readouterr()
    rows = _tsv(captured.out)
    assert len(rows) == 1 and rows[0]["target"] == RELATED
    assert list(rows[0]) == HEADER
    assert rows[0]["zerop_lddt"] == "0.3"
    assert UNRELATED in captured.err and "missing" in captured.err and "--target-fsdb" in captured.err
    assert [evt["command"] for evt in events()] == ["lolalign", "lolalign", "convertalis"]
    assert events()[1]["index"] == "52\t0\t10\n"
    with pytest.raises(ValueError, match=f"Zero shortlisted pairs.*{UNRELATED}.*--target-fsdb"):
        lolalign_hits([HITS[0]], query_fsdb=prefix)


def test_foldseek_joins_chain_keys_to_one_structure(mock_foldseek, monkeypatch):
    _, events = mock_foldseek
    monkeypatch.setenv("MOCK_FOLDSEEK_CHAINS", "1")
    hit, = lolalign_hits([HITS[0]], query_paths=QUERY_PATH, target_paths=TARGET_PATHS)
    assert (hit.query, hit.target, hit.lol_score) == (QUERY, UNRELATED, 0.4)
    assert events()[3]["index"] == "7\t0\t9\n8\t9\t9\n"


def test_prebuilt_matches_exact_before_stripped_and_breaks_ties(mock_foldseek, tmp_path):
    prefix = tmp_path / "prebuilt"
    _write_headers(prefix, [(11, "q"), (14, "t"), (3, "t.pdb"), (42, "b.gz")])
    hits = [Hit("q", "t", 1.0), Hit("q", "b", 2.0), Hit("q", "t", 0.5), Hit("b", "q", 3)]
    rows = lolalign_hits(hits, query_fsdb=prefix, top=0)
    assert [(r.query, r.target, r.zerop_score) for r in rows] == [("q", "b", 2.0), ("q", "t", 1.0), ("b", "q", 3)]


def test_prebuilt_groups_chain_headers(mock_foldseek, tmp_path):
    _, events = mock_foldseek
    qdb, tdb = tmp_path / "qdb", tmp_path / "tdb"
    _write_headers(qdb, [(10, "1abc_A"), (20, "1abc_B"), (30, "1abc2_A")])
    _write_headers(tdb, [(3, "d1abaa_"), (5, "d1abaa__A"), (6, "with_underscore_A"),
                         (8, "with_underscore_B"), (9, "with_other_A")])
    hits = [Hit("1abc", "with_underscore", 1.0), Hit("1abc", "d1abaa_", 2.0)]
    rows = lolalign_hits(hits, query_fsdb=qdb, target_fsdb=tdb)
    assert [(r.query, r.target) for r in rows] == [("1abc", "d1abaa_"), ("1abc", "with_underscore")]
    assert events()[1]["data"].split("\0") == ["6\t100\t0\n8\t100\t0\n3\t100\t0\n"] * 2 + [""]


def test_foldseek_nonzero_exit_reaches_cli(mock_foldseek, hits_tsv, monkeypatch, capsys):
    monkeypatch.setenv("MOCK_FOLDSEEK_FAIL", "1")
    with pytest.raises(SystemExit, match="LoL-align: Foldseek lolalign failed \\(exit 7\\): failed to align the shortlist"):
        cli.main(["lolalign", str(hits_tsv), "--query", str(DATA), "-o", "-"])
    assert capsys.readouterr().out == ""


def test_no_aln_seq_omits_foldseek_columns(mock_foldseek, hits_tsv, capsys):
    _, events = mock_foldseek
    cli.main(["lolalign", str(hits_tsv), "--query", str(DATA), "--no-aln-seq", "-o", "-"])
    args = events()[-1]["args"]
    assert args[args.index("--format-output") + 1] == (
        "query,target,evalue,bits,alnlen,fident,qstart,qend,tstart,tend,lddt,alntmscore"
    )
    rows = _tsv(capsys.readouterr().out)
    assert len(rows) == 2
    assert list(rows[0]) == HEADER[:-2]


@needs_mmap
def test_dedicated_cli_mmap(mock_foldseek, dbs, hits_tsv, capsys):
    _, events = mock_foldseek
    cli.main(["lolalign", str(hits_tsv), "-o", "/dev/stdout", "--query-db", str(dbs[1]),
              "--no-aln-seq", "--top", "1", "--threads", "2"])
    rows = _tsv(capsys.readouterr().out)
    assert list(rows[0]) == HEADER[:-2]
    assert [r["target"] for r in rows] == [UNRELATED]
    assert [evt["command"] for evt in events()] == ["lolalign", "createdb", "createdb", "lolalign", "convertalis"]
    for event in events()[1:3]:
        assert len(event["files"]) == 1
        pdb = next(iter(event["files"].values()))
        assert pdb.endswith("TER\nEND\n")
        assert {line[12:16].strip() for line in pdb.splitlines() if line.startswith("ATOM")} == {"CA"}


def test_dedicated_cli_raw(mock_foldseek, hits_tsv, tmp_path):
    out = tmp_path / "out.tsv"
    cli.main(["lolalign", str(hits_tsv), "-o", str(out), "--query", str(DATA), "--top", "0"])
    assert {row["target"] for row in _tsv(out.read_text())} == {RELATED, UNRELATED}


def test_missing_raw_target_has_source_hint(mock_foldseek):
    with pytest.raises(ValueError, match="missing from the supplied source.*unknown.*--target"):
        lolalign_hits([Hit(QUERY, "unknown", 1)], query_paths=QUERY_PATH, target_paths=DATA)


@needs_mmap
def test_search_cli_lolalign_keeps_original(mock_foldseek, dbs, tmp_path, capsys):
    out = tmp_path / "original" / "hits.tsv"
    cli.main(["search", str(dbs[0]), str(dbs[1]), "--lolalign", "--topk", "3", "--threads", "2",
              "--rescore3d", "off", "--lolalign-top", "1", "--lolalign-keep-zerop", str(out),
              "--no-aln-seq", "-o", "-"])
    rows = _tsv(capsys.readouterr().out)
    original = [line.split("\t") for line in out.read_text().splitlines()]
    originals = {(q, t): float(score) for q, t, score in original}
    assert len(original) > len(rows) == 3
    assert list(rows[0]) == HEADER[:-2]
    assert all(r["zerop_lddt"] == r["zerop_tm"] == "" for r in rows)
    assert all(float(r["zerop_score"]) == originals[r["query"], r["target"]] for r in rows)


@needs_mmap
def test_easy_search_cli_stages_full_atoms(mock_foldseek, tmp_path):
    _, events = mock_foldseek
    output = tmp_path / "lol.tsv"
    cli.main(["easy-search", str(QUERY_PATH), *map(str, TARGET_PATHS), "--lolalign", "-o", str(output),
              "--rescore3d", "on", "--workers", "1", "--threads", "2", "--tmp", str(tmp_path)])
    rows = _tsv(output.read_text())
    assert len(rows) == 2 and all(r["zerop_lddt"] and r["zerop_tm"] for r in rows)
    qstage = events()[1]
    assert list(qstage["files"].values()) == [QUERY_PATH.read_text()]
    assert Path(qstage["args"][0]).parent.parent == tmp_path
    assert not Path(qstage["args"][0]).exists()


def test_info_reports_backends(mock_foldseek, capsys, monkeypatch):
    script, _ = mock_foldseek
    cli.main(["info"])
    assert json.loads(capsys.readouterr().out)["lolalign"] == {
        "foldseek": str(script), "foldseek_has_lolalign": True,
        "lolalign_lib": None, "available_backends": ["foldseek"],
    }
    monkeypatch.setenv("ZEROP_FOLDSEEK_BIN", str(script.with_name("missing")))
    assert not lol.detect_lolalign()["foldseek_has_lolalign"]


def test_empty_shortlist_writes_header(mock_foldseek, tmp_path):
    _, events = mock_foldseek
    out = tmp_path / "out"
    assert lolalign_hits([], out, query_paths="unused.pdb") == []
    assert out.read_text().split() == HEADER
    assert len(events()) == 1


@pytest.mark.parametrize("flag,value", [("--fnr", "0.20"), ("--min-prob", "0.25")])
def test_lolalign_rejects_three_column_hits_unless_forced(flag, value, mock_foldseek, tmp_path, capsys):
    hits = tmp_path / "unrescored.tsv"
    hits.write_text(f"{QUERY}\t{RELATED}\t1000\n")
    argv = ["lolalign", str(hits), "-o", "-", "--query", str(QUERY_PATH), "--target", str(DATA),
            "--threads", "2", "--score-mode", "legacy" if flag == "--fnr" else "mit"]
    with pytest.raises(SystemExit, match=r"lDDT and TM.*--rescore3d on.*--force"):
        cli.main([*argv, flag, value])
    assert capsys.readouterr().out == ""
    cli.main([*argv, flag, value, "--force"])
    captured = capsys.readouterr()
    assert [row["target"] for row in _tsv(captured.out)] == [RELATED]
    assert "selected 1/1 pairs" in captured.err
    cli.main([*argv, "--min-score", "1000"])
    captured = capsys.readouterr()
    assert [row["target"] for row in _tsv(captured.out)] == [RELATED]
    assert "score_cutoff=1000.0 selected 1/1 pairs" in captured.err


@pytest.mark.parametrize("max_k,expected_count", [(1, 1), (2, 2)])
def test_lolalign_reports_crc_clipping_only_when_hits_are_removed(max_k, expected_count, mock_foldseek, capsys):
    hits = [Hit(QUERY, RELATED, 300, 0.5, 0.5), Hit(QUERY, UNRELATED, 175, 0.4, 0.4)]
    results = lolalign_hits(hits, "-", query_paths=QUERY_PATH, target_paths=TARGET_PATHS,
                            score_mode="legacy", fnr=0.20, max_k=max_k, threads=2)
    captured = capsys.readouterr()
    assert len(results) == len(_tsv(captured.out)) == expected_count
    if max_k == 1:
        assert results[0].target == RELATED
    assert captured.out.splitlines()[0].split("\t") == HEADER
    assert "table=scope_aa14_legacy level=sfam_excl" in captured.err
    assert f"score_cutoff=174.4679 selected {expected_count}/2 pairs" in captured.err
    assert ("Clipping relaxes the unclipped CRC bound" in captured.err) == (max_k == 1)


def test_lolalign_warns_on_zero_crc_cutoff_and_excl_sva(mock_foldseek, capsys):
    hits = [Hit(QUERY, RELATED, 300, 0.5, 0.5)]
    lolalign_hits(hits, query_paths=QUERY_PATH, target_paths=TARGET_PATHS,
                  score_mode="legacy", fnr=0.30, level="fold_excl", cal_table="cath_aa14_legacy", threads=2)
    err = capsys.readouterr().err
    assert "keeping all nonnegative Stage-2 hits" in err
    lolalign_hits(hits, query_paths=QUERY_PATH, target_paths=TARGET_PATHS,
                  min_prob=0.1, level="sfam_excl", threads=2)
    err = capsys.readouterr().err
    assert "SVA min_prob at level=sfam_excl uses the inclusive superfamily probability" in err


def _lib_entry(name, ca, seq):
    feat = np.zeros((len(seq), K.DIM), dtype=np.float32)
    feat[:, 0] = 1
    return Entry(name, np.array(ca, np.float32), seq, feat, np.zeros(len(seq), np.int32))


def _array_at(address, ctype, length):
    return np.ctypeslib.as_array((ctype * length).from_address(address))


@pytest.fixture
def fake_library(tmp_path, monkeypatch, no_backend):
    library = tmp_path / "liblol.so"
    library.touch()
    fns = {}

    def load(path):
        assert path == str(library)
        from types import SimpleNamespace
        return SimpleNamespace(**fns)

    monkeypatch.setattr(lol.ctypes, "CDLL", load)
    return library, fns


def test_library_discovery(fake_library, monkeypatch):
    library, symbols = fake_library
    monkeypatch.setenv("ZEROP_LOLALIGN_LIB", str(library))
    with pytest.raises(LolAlignNotFound, match="must export"):
        lol.find_lolalign_lib()
    symbols[lol._SCORE_SYMBOL] = lambda *args: None
    assert lol.find_lolalign_lib() == library
    assert lol.resolve_backend().name == "0p-lib"
    assert lol.detect_lolalign()["available_backends"] == ["0p-lib"]
    with pytest.raises(LolAlignNotFound, match="does not exist"):
        lol.find_lolalign_lib(library.with_name("missing"))


def test_scores_only_abi_and_feature_prefix(fake_library, tmp_path):
    library, symbols = fake_library
    prefix = tmp_path / "features"
    q = _lib_entry("q", [[0, 0, 0], [2, 1, 0], [4, 0, 0]], "ARN")
    t = _lib_entry("t", [[0, 0, 0], [2, 0, 0]], "DC")
    write_set(prefix, [q, t])

    def score(nqueries, qids, offsets, tids, xp, yp, zp, aap, gp, lengths, b62,
              p_pos, q_neg, mode, p1, p2, p3, seeds, refine, csls, orient, aa_weight, md, scores):
        assert nqueries == 2
        intview = lambda p, n: _array_at(p, ctypes.c_int, n)
        floatview = lambda p, n: _array_at(p, ctypes.c_float, n)
        assert intview(qids, 2).tolist() == [0, 1]
        assert intview(offsets, 3).tolist() == [0, 1, 2]
        assert intview(tids, 2).tolist() == [1, 0]
        assert intview(lengths, 2).tolist() == [3, 2]
        assert (p_pos, q_neg, mode, p1, p2, p3, seeds, refine, csls, orient, aa_weight, md) == (
            55, 1, 0, 0.0, 0.0, 0.0, 5, 0, 0.0, 0.0, 0.75, 0,
        )
        assert floatview(xp[0], 3).tolist() == [0, 2, 4]
        assert floatview(yp[0], 3).tolist() == [0, 1, 0]
        assert floatview(zp[0], 3).tolist() == [0, 0, 0]
        assert intview(aap[1], 2).tolist() == [3, 4]
        expected = np.stack([np.full(2, math.sqrt(55)), np.full(2, math.sqrt(20))], axis=1)
        np.testing.assert_allclose(floatview(gp[1], 112).reshape(2, 56)[:, [0, 55]], expected)
        inc = Path(__file__).resolve().parents[1] / "cpp" / "blosum62.inc"
        matrix = [int(x) for line in inc.read_text().splitlines()[1:]
                  for x in line.strip().strip("{},").split(",")]
        np.testing.assert_array_equal(floatview(b62, 400), matrix)
        floatview(scores, 2)[:] = [0.625, 0.375]

    symbols[lol._SCORE_SYMBOL] = score
    output = tmp_path / "scores.tsv"
    result = lolalign_hits([Hit("q", "t", 20), Hit("t", "q", 10)], output, query_paths=prefix,
                           lolalign_lib=library, candidate_seeds=5, refine_seeds=0, multidomain=0, aa_weight=0.75)
    assert [r.lol_score for r in result] == [0.625, 0.375]
    assert _tsv(output.read_text())[0] == dict(zip(HEADER, ["q", "t", "0.625", "", "20"] + [""] * 12))


def test_path_abi_reconstructs_gaps_and_exact_geometry(fake_library, tmp_path):
    library, symbols = fake_library
    q = _lib_entry("q", [[30, 1, 2], [0, 0, 0], [25, 0, 0], [4, 0, 0], [4, 3, 0]], "GARCD")
    t = _lib_entry("t", [[1, 3, 2], [1, 7, 2], [1, 8, 2], [-2, 7, 2]], "ACEF")

    def align(*args):
        scores, offsets, qpath, tpath, lengths = args[-5:]
        assert _array_at(offsets, ctypes.c_int, 2).tolist() == [0, 4]
        _array_at(scores, ctypes.c_float, 1)[0] = 0.5
        _array_at(qpath, ctypes.c_int, 4)[:3] = [1, 3, 4]
        _array_at(tpath, ctypes.c_int, 4)[:3] = [0, 1, 3]
        _array_at(lengths, ctypes.c_int, 1)[0] = 3

    symbols[lol._PATH_SYMBOL] = align
    output = tmp_path / "path.tsv"
    hit, = lolalign_hits([Hit("q", "t", 20)], output, query_entries=[q], target_entries=[t],
                         backend="0p-lib", lolalign_lib=library)
    assert (hit.qaln, hit.taln, hit.alnlen, hit.fident) == ("ARC-D", "A-CEF", 5, 0.4)
    assert (hit.qstart, hit.qend, hit.tstart, hit.tend) == (2, 5, 1, 4)
    assert hit.lddt == 1.0
    assert hit.tm_score == pytest.approx(3 / len(q.seq))


def test_lddt_thresholds_and_unaligned_query_neighbor():
    query = np.array([[0, 0, 0], [2, 0, 0], [1, 0, 0]], dtype=np.float32)
    target = np.array([[0, 0, 0], [3, 0, 0]], dtype=np.float32)
    path = np.array([0, 1])
    lddt, _ = lol._lddt_and_tm(query, target, path, path)
    assert lddt == 0.25  # Two of the four thresholds pass, and one of two neighbors is aligned.


@pytest.mark.parametrize("shared_source", [True, False], ids=["shared", "separate"])
@pytest.mark.parametrize("all_skipped", [False, True], ids=["mixed", "all-skipped"])
def test_library_skips_oversized_pairs(fake_library, capsys, tmp_path, shared_source, all_skipped):
    library, symbols = fake_library
    q = _lib_entry("q", [[0, 0, 0]], "A")
    t = _lib_entry("t", np.zeros((2048, 3)), "A" * 2048)
    long_q = _lib_entry("long-q", np.zeros((2049, 3)), "A" * 2049)
    long_t = _lib_entry("long-t", np.zeros((2049, 3)), "A" * 2049)
    sources = (dict(query_entries=[q, t, long_q, long_t]) if shared_source
               else dict(query_entries=[q, long_q], target_entries=[t, long_t]))
    hits = [Hit("long-q", "t", 1), Hit("q", "long-t", 2), Hit("long-q", "long-t", 3)]
    if not all_skipped:
        hits.append(Hit("q", "t", 4))

    def score(nqueries, qids, offsets, tids, xp, yp, zp, aap, gp, lengths, *args):
        assert not all_skipped
        assert nqueries == 1
        assert _array_at(qids, ctypes.c_int, 1).tolist() == [0]
        assert _array_at(offsets, ctypes.c_int, 2).tolist() == [0, 1]
        assert _array_at(tids, ctypes.c_int, 1).tolist() == [1]
        assert _array_at(lengths, ctypes.c_int, 2).tolist() == [1, 2048]
        _array_at(args[-1], ctypes.c_float, 1)[0] = 0.625

    symbols[lol._SCORE_SYMBOL] = score
    output = tmp_path / "out.tsv"
    result = lolalign_hits(hits, output, **sources, lolalign_lib=library)
    warning = capsys.readouterr().err
    assert "skipped 3 pair(s) involving chains over 2048 residues" in warning
    assert "1 oversized query chain(s), 1 oversized target chain(s)" in warning
    if all_skipped:
        assert result == []
        assert output.read_text().split() == HEADER
    else:
        assert [(h.query, h.target, h.lol_score) for h in result] == [("q", "t", 0.625)]


@pytest.mark.parametrize("cpu_count,threads,expected", [(8, None, 8), (None, None, 1), (8, 2, 2)])
def test_library_thread_count(fake_library, monkeypatch, cpu_count, threads, expected):
    library, symbols = fake_library
    monkeypatch.setattr(lol.os, "cpu_count", lambda: cpu_count)
    calls = []
    symbols["omp_get_max_threads"] = lambda: 4

    def set_threads(count):
        calls.append(count)

    symbols["omp_set_num_threads"] = set_threads
    symbols[lol._SCORE_SYMBOL] = lambda *args: None
    q = _lib_entry("q", [[0, 0, 0]], "A")
    lolalign_hits([Hit("q", "q", 1)], query_entries=[q], lolalign_lib=library, threads=threads)
    assert calls == [expected, 4]


@needs_mmap
def test_easy_search_lib_reuses_entries(fake_library, monkeypatch, tmp_path):
    library, symbols = fake_library
    symbols[lol._SCORE_SYMBOL] = lambda *args: None

    def unexpected(*args, **kwargs):
        pytest.fail("LoL-align featurized structures again")

    monkeypatch.setattr(lol, "featurize_files", unexpected)
    out = tmp_path / "out.tsv"
    cli.main(["easy-search", str(QUERY_PATH), *map(str, TARGET_PATHS), "--lolalign",
              "--lolalign-lib", str(library), "--threads", "2", "--workers", "1", "-o", str(out)])
    assert {r["target"] for r in _tsv(out.read_text())} == {RELATED, UNRELATED}


@pytest.mark.parametrize("backend,env", [("foldseek", "ZEROP_FOLDSEEK_BIN"), ("0p-lib", "ZEROP_LOLALIGN_LIB")])
@pytest.mark.parametrize("multidomain", [0, 1], ids=["md0", "md1"])
@pytest.mark.parametrize("source", ["raw-ent", pytest.param("ca-d16", marks=needs_mmap)])
def test_live_lolalign(backend, env, multidomain, source, request, tmp_path, monkeypatch):
    if not os.environ.get(env):
        pytest.skip(f"set {env} to run the live {backend} integration tests")
    if source == "raw-ent":
        sources = dict(query_paths=[QUERY_PATH], target_paths=TARGET_PATHS)
    else:
        _, compressed, _ = request.getfixturevalue("dbs")
        sources = dict(query_db=compressed, target_db=compressed)
    calls = []
    if backend == "foldseek":
        run_foldseek = lol._run_foldseek

        def record_command(exe, command, *args):
            calls.append((command, args))
            run_foldseek(exe, command, *args)

        monkeypatch.setattr(lol, "_run_foldseek", record_command)
    output = tmp_path / "aligned.tsv"
    results = lolalign_hits(HITS, output, **sources, backend=backend, multidomain=multidomain,
                            threads=2, workers=1, tmp=tmp_path)
    assert [r.target for r in results] == [RELATED, UNRELATED]
    assert results[0].lol_score > results[1].lol_score
    if backend == "foldseek":
        args, = (args for command, args in calls if command == "lolalign")
        assert "-a" in args
        assert any(h.query != h.target and 0.0 < h.lol_prob < 1.0 and h.qaln and h.taln for h in results)
    for hit in results:
        assert math.isfinite(hit.lol_score)
        assert hit.qaln and hit.taln and ("-" in hit.qaln or "-" in hit.taln)
        assert len(hit.qaln) == len(hit.taln) == hit.alnlen
        assert 0.0 <= hit.fident <= 1.0
        assert math.isfinite(hit.lddt) and 0.0 <= hit.lddt <= 1.05
        assert math.isfinite(hit.tm_score) and 0.0 <= hit.tm_score <= 1.05
        if backend == "foldseek":
            assert 0.0 <= hit.lol_prob <= 1.0
        else:
            assert hit.lol_prob is None
    assert output.read_text().splitlines()[0].split("\t") == HEADER


@needs_mmap
@pytest.mark.parametrize("backend,env", [("foldseek", "ZEROP_FOLDSEEK_BIN"), ("0p-lib", "ZEROP_LOLALIGN_LIB")])
@pytest.mark.parametrize("flags,summary", [
    (["--lolalign-fnr", "0.20"], "level=sfam_excl fnr=0.2"),
    (["--lolalign-fnr", "0.30", "--lolalign-level", "fold_excl"], "level=fold_excl fnr=0.3"),
    (["--lolalign-min-prob", "0.25"], "level=fold min_prob=0.25 (inclusive fold probability)"),
], ids=["sfam-excl", "fold-excl", "fold-sva"])
def test_live_cli_calibrated_shortlists(backend, env, flags, summary, tmp_path, capsys):
    if not os.environ.get(env):
        pytest.skip(f"set {env} to run the live {backend} integration tests")
    raw = tmp_path / "raw.tsv"
    cli.main(["easy-search", str(QUERY_PATH), *map(str, TARGET_PATHS), "--lolalign",
              "--lolalign-backend", backend, "--rescore3d", "legacy" if "--lolalign-fnr" in flags else "on",
              "--threads", "2", "--workers", "1", "--lolalign-keep-zerop", str(raw), *flags])
    captured = capsys.readouterr()
    assert summary in captured.err and "selected 1/2 pairs" in captured.err
    rows = _tsv(captured.out)
    assert [row["target"] for row in rows] == [RELATED]
    assert float(rows[0]["lol_score"]) > 0
    assert rows[0]["zerop_lddt"] and rows[0]["zerop_tm"] and rows[0]["qaln"]
    assert {hit.target for hit in lol._read_hits(raw)} == {RELATED, UNRELATED}
    if flags == ["--lolalign-fnr", "0.20"]:
        cli.main(["lolalign", str(raw), "--query", str(QUERY_PATH), "--target", *map(str, TARGET_PATHS),
                  "--backend", backend, "--fnr", "0.20", "--score-mode", "legacy", "--threads", "2", "--workers", "1", "-o", "-"])
        standalone = capsys.readouterr()
        assert _tsv(standalone.out) == rows
        assert summary in standalone.err and "selected 1/2 pairs" in standalone.err
