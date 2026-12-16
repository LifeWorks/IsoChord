"""GPU `score-csr --reuse-sw-csr` must refuse scores computed with different scoring flags.

Reused Stage-2 scores were once accepted without checking how they were scored, so a
`--conf-weight` run could mix reused unweighted scores with newly computed weighted ones (and
label the output confidence-weighted). These tests need a CUDA device and a built
`sw_fast_0p_gpu` (`cmake -DZEROP_WITH_CUDA=ON`); they skip otherwise.

Environment:
  ZEROP_GPU_BIN         path to sw_fast_0p_gpu (default <repo>/bin/sw_fast_0p_gpu)
  ZEROP_CUDA_TOOLCHAIN  CUDA toolkit root whose libraries the binary needs (optional)
  ZEROP_TEST_GPU        CUDA device index (default 0)
"""
from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from zerop.search import createdb, featurize_files

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).resolve().parent / "data"
PDBS = sorted(DATA.glob("*.ent"))
GPU_BIN = Path(os.environ.get("ZEROP_GPU_BIN", ROOT / "bin" / "sw_fast_0p_gpu"))
GPU = os.environ.get("ZEROP_TEST_GPU", "0")


def _cuda_env() -> dict:
    env = dict(os.environ)
    root = None
    for var in ("ZEROP_CUDA_TOOLCHAIN", "CUDA_HOME", "CUDA_PATH"):
        if env.get(var):
            root = Path(env[var])
            break
    if root is None and shutil.which("nvcc"):
        root = Path(shutil.which("nvcc")).resolve().parents[1]
    if root is not None:
        libs = [p for p in (root / "targets" / "x86_64-linux" / "lib", root / "lib64") if p.is_dir()]
        if libs:
            env["LD_LIBRARY_PATH"] = os.pathsep.join([*map(str, libs), env.get("LD_LIBRARY_PATH", "")])
    return env


ENV = _cuda_env()


def _require_gpu():
    if not GPU_BIN.is_file():
        pytest.skip(f"{GPU_BIN} not built (cmake -DZEROP_WITH_CUDA=ON)")
    try:
        drv = ctypes.CDLL("libcuda.so.1")
    except OSError as exc:
        pytest.skip(f"CUDA driver unavailable: {exc}")
    count = ctypes.c_int()
    if drv.cuInit(0) or drv.cuDeviceGetCount(ctypes.byref(count)) or count.value <= int(GPU):
        pytest.skip(f"CUDA device {GPU} unavailable")


def _run(*args):
    return subprocess.run([str(GPU_BIN), *map(str, args)], capture_output=True, text=True, env=ENV)


def _ok(*args):
    r = _run(*args)
    assert r.returncode == 0, f"{args}\n{r.stdout[-2000:]}\n{r.stderr[-4000:]}"
    return r


def _read_csr(prefix: Path) -> dict:
    qids = np.fromfile(f"{prefix}.qids.u32", dtype="<u4")
    off = np.fromfile(f"{prefix}.offsets.u64", dtype="<u8")
    tids = np.fromfile(f"{prefix}.tids.u32", dtype="<u4")
    scores = np.fromfile(f"{prefix}.scores.f32", dtype="<f4")
    return {(int(q), int(tids[k])): float(scores[k])
            for i, q in enumerate(qids) for k in range(int(off[i]), int(off[i + 1]))}


@pytest.fixture(scope="module")
def csr(tmp_path_factory):
    _require_gpu()
    td = tmp_path_factory.mktemp("score_csr_reuse")
    db = createdb(featurize_files(PDBS, workers=1), td / "db")
    total_res = sum(len(e.seq) for e in featurize_files(PDBS, workers=1))
    # Non-unit pLDDT-style confidences, so weighted and unweighted Stage-2 scores differ.
    conf = np.where(np.arange(total_res) % 3 == 0, 64, 255).astype(np.uint8)
    conf.tofile(f"{db}.conf_u8")
    inp = td / "in"
    _ok("search", db, db, "none", "--topk", 5, "--max-out", 5, "--out-bin", inp, "--gpu", GPU)
    base = td / "base"
    _ok("score-csr", db, inp, base, "--rev", "--comp-bias", "--gpu", GPU)
    return td, db, inp, base


def test_same_flags_reuse_still_works(csr):
    td, db, inp, base = csr
    out = td / "reuse_same"
    r = _ok("score-csr", db, inp, out, "--rev", "--comp-bias", "--reuse-sw-csr", base, "--gpu", GPU)
    assert "computed=0" in r.stderr and "reused=0" not in r.stderr, r.stderr
    assert _read_csr(out) == _read_csr(base)


@pytest.mark.parametrize("flags, field", [
    (("--rev", "--comp-bias", "--conf-weight"), "conf_weight"),
    (("--rev", "--comp-bias", "--aa-weight", "0"), "aa_weight"),
    (("--comp-bias",), "rev"),
    (("--rev",), "comp_bias"),
    (("--rev", "--comp-bias", "--cos-shift", "-19"), "cos_shift"),
])
def test_mismatched_scoring_flags_are_rejected(csr, flags, field):
    td, db, inp, base = csr
    out = td / f"reject_{field}"
    r = _run("score-csr", db, inp, out, *flags, "--reuse-sw-csr", base, "--gpu", GPU)
    assert r.returncode != 0, f"reuse with {flags} was accepted:\n{r.stderr}"
    assert "scoring settings differ" in r.stderr and field in r.stderr, r.stderr
    assert not Path(f"{out}.csr.json").exists()


def test_weighted_scores_really_differ(csr):
    # The hazard the check prevents: a fresh weighted run gives different scores.
    td, db, inp, base = csr
    out = td / "weighted"
    _ok("score-csr", db, inp, out, "--rev", "--comp-bias", "--conf-weight", "--gpu", GPU)
    w, u = _read_csr(out), _read_csr(base)
    assert w.keys() == u.keys()
    assert any(w[k] != u[k] for k in w)
    # Weighted output can in turn be reused by a weighted run.
    again = td / "weighted_reuse"
    r = _ok("score-csr", db, inp, again, "--rev", "--comp-bias", "--conf-weight",
            "--reuse-sw-csr", out, "--gpu", GPU)
    assert "computed=0" in r.stderr, r.stderr
    assert _read_csr(again) == w


def test_3d_rescored_csr_is_not_reusable(csr):
    td, db, inp, base = csr
    csr3d = td / "csr3d"
    _ok("search", db, db, "none", "--topk", 5, "--max-out", 5, "--rev", "--rescore3d", "--out-bin", csr3d,
        "--gpu", GPU)
    r = _run("score-csr", db, inp, td / "reject_3d", "--reuse-sw-csr", csr3d, "--gpu", GPU)
    assert r.returncode != 0 and "format" in r.stderr, r.stderr


def _manifest(prefix: Path) -> dict:
    import json
    return json.loads(Path(f"{prefix}.csr.json").read_text())


def test_manifest_records_db_identity(csr):
    td, db, inp, base = csr
    for prefix in (inp, base):
        m = _manifest(prefix)
        assert m["query_db_identity"] == m["target_db_identity"]
        ident = m["target_db_identity"]
        assert ident.startswith("v2;meta=") and "conf=unweighted" in ident
        assert ";feat=" in ident and ";rscale=" in ident  # full-feature gallery: structural sidecars bound


def test_same_size_modified_conf_u8_is_rejected(csr, tmp_path):
    # Weighted scores are bound to the .conf_u8 bytes, not just its length.
    td, db, inp, _ = csr
    work = tmp_path / "db_copy"
    work.mkdir()
    for f in Path(db).parent.glob(Path(db).name + ".*"):
        shutil.copy2(f, work / f.name)
    db2 = work / Path(db).name
    weighted = tmp_path / "weighted"
    _ok("score-csr", db2, inp, weighted, "--rev", "--comp-bias", "--conf-weight", "--gpu", GPU)
    assert _manifest(weighted)["conf_weight"] is True
    conf = np.fromfile(f"{db2}.conf_u8", dtype=np.uint8)
    conf2 = conf.copy()
    conf2[conf2 == 64] = 128  # same length, different non-unit confidences
    assert conf2.size == conf.size and (conf2 != conf).any()
    conf2.tofile(f"{db2}.conf_u8")
    out = tmp_path / "reject_conf"
    r = _run("score-csr", db2, inp, out, "--rev", "--comp-bias", "--conf-weight", "--reuse-sw-csr", weighted,
             "--gpu", GPU)
    assert r.returncode != 0, f"reuse after a .conf_u8 edit was accepted:\n{r.stderr}"
    assert "scoring settings differ" in r.stderr and "db_identity" in r.stderr, r.stderr
    assert not Path(f"{out}.csr.json").exists()


def test_reuse_from_other_db_with_same_count_is_rejected(csr, tmp_path):
    td, db, inp, base = csr
    work = tmp_path / "db_aa"
    work.mkdir()
    for f in Path(db).parent.glob(Path(db).name + ".*"):
        shutil.copy2(f, work / f.name)
    db2 = work / Path(db).name
    aa = np.fromfile(f"{db2}.aa", dtype=np.uint8)
    aa[0] = (int(aa[0]) + 1) % 20  # same size and domain count, different residues
    aa.tofile(f"{db2}.aa")
    r = _run("score-csr", db2, inp, tmp_path / "reject_aa", "--rev", "--comp-bias", "--reuse-sw-csr", base,
             "--gpu", GPU)
    assert r.returncode != 0 and "db_identity" in r.stderr, r.stderr


def test_manifest_without_identity_is_unverifiable(csr, tmp_path):
    td, db, inp, base = csr
    legacy = tmp_path / "legacy"
    for suffix in ("qids.u32", "offsets.u64", "tids.u32", "scores.f32"):
        shutil.copy2(f"{base}.{suffix}", f"{legacy}.{suffix}")
    text = Path(f"{base}.csr.json").read_text()
    text = "\n".join(ln for ln in text.splitlines() if "_db_identity" not in ln) + "\n"
    Path(f"{legacy}.csr.json").write_text(text)
    r = _run("score-csr", db, inp, tmp_path / "reject_legacy", "--rev", "--comp-bias", "--reuse-sw-csr", legacy,
             "--gpu", GPU)
    assert r.returncode != 0 and "cannot be verified" in r.stderr, r.stderr


def test_effective_conf_weight_is_recorded(csr, tmp_path):
    # --conf-weight on a DB with no non-unit .conf_u8 scores unweighted; the manifest must say so,
    # so unweighted runs can reuse it and weighted runs cannot be fooled by it later.
    td, db, inp, base = csr
    work = tmp_path / "db_noconf"
    work.mkdir()
    for f in Path(db).parent.glob(Path(db).name + ".*"):
        if not f.name.endswith(".conf_u8"):
            shutil.copy2(f, work / f.name)
    db2 = work / Path(db).name
    np.full(np.fromfile(f"{db}.conf_u8", dtype=np.uint8).size, 255, dtype=np.uint8).tofile(f"{db2}.conf_u8")
    req = tmp_path / "requested_weighted"
    r = _ok("score-csr", db2, inp, req, "--rev", "--comp-bias", "--conf-weight", "--gpu", GPU)
    assert "no non-unit" in r.stderr
    m = _manifest(req)
    assert m["conf_weight"] is False and "conf=unweighted" in m["target_db_identity"]
    assert _read_csr(req) == _read_csr(base)
    # An unweighted run may reuse it, and so may another effectively-unweighted --conf-weight run.
    for flags in (("--rev", "--comp-bias"), ("--rev", "--comp-bias", "--conf-weight")):
        again = tmp_path / ("again" + "_".join(f.strip("-") for f in flags))
        r = _ok("score-csr", db2, inp, again, *flags, "--reuse-sw-csr", req, "--gpu", GPU)
        assert "computed=0" in r.stderr, r.stderr
    # Once real confidences appear, the unweighted CSR no longer matches a weighted run.
    shutil.copy2(f"{db}.conf_u8", f"{db2}.conf_u8")
    r = _run("score-csr", db2, inp, tmp_path / "now_weighted", "--rev", "--comp-bias", "--conf-weight",
             "--reuse-sw-csr", req, "--gpu", GPU)
    assert r.returncode != 0 and "conf_weight" in r.stderr, r.stderr


@pytest.mark.parametrize("which", ["in", "reuse"])
def test_output_prefix_aliasing_an_input_is_rejected(csr, tmp_path, which):
    td, db, inp, base = csr
    # Work on copies so a failure cannot damage the shared fixture.
    src_in, src_base = tmp_path / "in", tmp_path / "base"
    for src, dst in ((inp, src_in), (base, src_base)):
        for suffix in ("csr.json", "qids.u32", "offsets.u64", "tids.u32", "scores.f32"):
            shutil.copy2(f"{src}.{suffix}", f"{dst}.{suffix}")
    before = {p: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}
    victim = src_in if which == "in" else src_base
    for out in (victim, tmp_path / "link"):
        if out != victim:
            for suffix in ("csr.json", "qids.u32", "offsets.u64", "tids.u32", "scores.f32"):
                Path(f"{out}.{suffix}").symlink_to(f"{victim}.{suffix}")
        r = _run("score-csr", db, src_in, out, "--rev", "--comp-bias", "--reuse-sw-csr", src_base, "--gpu", GPU)
        assert r.returncode != 0 and "would overwrite input" in r.stderr, r.stderr
    for p, data in before.items():
        assert p.read_bytes() == data, p


def test_rescore3d_rejects_stage1_only_csr(csr, tmp_path):
    td, db, inp, base = csr
    s1 = tmp_path / "stage1"
    _ok("search", db, db, "none", "--topk", 5, "--rev", "--stage1-only", "--out-bin", s1, "--gpu", GPU)
    assert _manifest(s1).get("stage1_only") is True
    r = _run("rescore3d", db, db, s1, tmp_path / "s1_3d", "--gpu", GPU)
    assert r.returncode != 0 and "stage1_only" in r.stderr, r.stderr
    assert not Path(f"{tmp_path / 's1_3d'}.csr.json").exists()


def test_rescore3d_rejects_mismatched_stage2_parameters(csr, tmp_path):
    td, db, inp, _ = csr
    sw = tmp_path / "sw_rev"
    _ok("search", db, db, "none", "--topk", 5, "--max-out", 5, "--rev", "--out-bin", sw, "--gpu", GPU)
    r = _run("rescore3d", db, db, sw, tmp_path / "bad_3d", "--cos-shift", "-19", "--gpu", GPU)
    assert r.returncode != 0 and "cos_shift" in r.stderr and "traceback settings" in r.stderr, r.stderr
    _ok("rescore3d", db, db, sw, tmp_path / "good_3d", "--gpu", GPU)


def test_rescore3d_legacy_rejected_without_tmalign_build():
    _require_gpu()
    r = _run("--has-tmalign")
    if r.stdout.strip() == "1":
        pytest.skip("TM-align build: --rescore3d-legacy is supported")
    assert r.returncode == 0 and r.stdout.strip() == "0"
    assert _run("--has-rescore3d").stdout.strip() == "1"
    for args in (("search", "x", "y", "none", "--rev", "--rescore3d-legacy"),
                 ("rescore3d", "x", "y", "in", "out", "--legacy")):
        r = _run(*args)
        assert r.returncode == 2 and "-DZEROP_WITH_TMALIGN=ON" in r.stderr, r.stderr


# ---- structural DB identity (feature and compact galleries) ----

MMAP_BIN = ROOT / "bin" / "sw_fast_0p_mmap"


def _copy_db(db, dst: Path, skip=()) -> Path:
    dst.mkdir()
    for f in Path(db).parent.glob(Path(db).name + ".*"):
        if f.is_file() and not any(f.name.endswith(s) for s in skip):
            shutil.copy2(f, dst / f.name)
    return dst / Path(db).name


def test_same_size_modified_feat_u8_is_rejected(csr, tmp_path):
    # .meta, .aa and .conf_u8 unchanged; only the stored structural features differ.
    td, db, inp, base = csr
    db2 = _copy_db(db, tmp_path / "db_feat")
    feat = np.fromfile(f"{db2}.feat_u8", dtype=np.uint8)
    feat2 = feat.copy()
    feat2[: feat2.size // 2] ^= 0x01
    assert feat2.size == feat.size and (feat2 != feat).any()
    feat2.tofile(f"{db2}.feat_u8")
    for sfx in (".meta", ".aa", ".conf_u8"):
        assert Path(f"{db2}{sfx}").read_bytes() == Path(f"{db}{sfx}").read_bytes()
    out = tmp_path / "reject_feat"
    r = _run("score-csr", db2, inp, out, "--rev", "--comp-bias", "--reuse-sw-csr", base, "--gpu", GPU)
    assert r.returncode != 0, f"reuse after a .feat_u8 edit was accepted:\n{r.stderr}"
    assert "db_identity" in r.stderr and "feat=" in r.stderr, r.stderr
    assert not Path(f"{out}.csr.json").exists()


@pytest.fixture(scope="module")
def compact(csr, tmp_path_factory):
    """A compact copy of the fixture DB: .meta/.aa/.conf_u8 plus .ca_d16, no .feat_u8/.rscale_f32."""
    if not MMAP_BIN.is_file():
        pytest.skip(f"{MMAP_BIN} not built")
    td, db, inp, base = csr
    root = tmp_path_factory.mktemp("compact")
    cdb = _copy_db(db, root / "db", skip=(".feat_u8", ".rscale_f32", ".ca", ".ca_d16", ".diagidx", ".tier0_fp16"))
    r = subprocess.run([str(MMAP_BIN), "compressca", str(db), f"{cdb}.ca_d16", "--verify"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    cbase = root / "cbase"
    _ok("score-csr", cdb, inp, cbase, "--rev", "--comp-bias", "--gpu", GPU)
    ident = _manifest(cbase)["target_db_identity"]
    assert ";ca=" in ident and ";feat=" not in ident, ident
    return cdb, inp, cbase


def test_compact_reuse_with_unchanged_coordinates_works(compact, tmp_path):
    cdb, inp, cbase = compact
    r = _ok("score-csr", cdb, inp, tmp_path / "again", "--rev", "--comp-bias", "--reuse-sw-csr", cbase, "--gpu", GPU)
    assert "computed=0" in r.stderr, r.stderr


def test_same_size_modified_ca_d16_is_rejected(compact, tmp_path):
    cdb, inp, cbase = compact
    db2 = _copy_db(cdb, tmp_path / "db_ca")
    raw = bytearray(Path(f"{db2}.ca_d16").read_bytes())
    size = len(raw)
    anchors = np.frombuffer(raw, dtype="<f4", count=3, offset=64).copy()  # first anchor after the 64-byte header
    anchors += np.float32(0.5)
    raw[64:76] = anchors.tobytes()
    Path(f"{db2}.ca_d16").write_bytes(bytes(raw))
    assert Path(f"{db2}.ca_d16").stat().st_size == size
    for sfx in (".meta", ".aa", ".conf_u8"):
        assert Path(f"{db2}{sfx}").read_bytes() == Path(f"{cdb}{sfx}").read_bytes()
    out = tmp_path / "reject_ca"
    r = _run("score-csr", db2, inp, out, "--rev", "--comp-bias", "--reuse-sw-csr", cbase, "--gpu", GPU)
    assert r.returncode != 0, f"reuse after a .ca_d16 edit was accepted:\n{r.stderr}"
    assert "db_identity" in r.stderr and "ca=" in r.stderr, r.stderr
    assert not Path(f"{out}.csr.json").exists()


# ---- standalone rescore3d input checks ----

@pytest.fixture(scope="module")
def sw_rev(csr, tmp_path_factory):
    td, db, inp, base = csr
    sw = tmp_path_factory.mktemp("sw_rev") / "sw"
    _ok("search", db, db, "none", "--topk", 5, "--max-out", 5, "--rev", "--out-bin", sw, "--gpu", GPU)
    return sw


def _copy_csr(src: Path, dst: Path, manifest_text=None):
    for suffix in ("qids.u32", "offsets.u64", "tids.u32", "scores.f32"):
        shutil.copy2(f"{src}.{suffix}", f"{dst}.{suffix}")
    Path(f"{dst}.csr.json").write_text(manifest_text if manifest_text is not None
                                       else Path(f"{src}.csr.json").read_text())


def test_rescore3d_rejects_precision_mismatch(csr, tmp_path):
    td, db, inp, _ = csr
    sw32 = tmp_path / "sw_fp32"
    _ok("search", db, db, "none", "--topk", 5, "--max-out", 5, "--rev", "--prec", "fp32", "--out-bin", sw32,
        "--gpu", GPU)
    assert _manifest(sw32)["prec"] == "fp32"
    r = _run("rescore3d", db, db, sw32, tmp_path / "bad_3d", "--gpu", GPU)  # default int8 traceback
    assert r.returncode != 0 and "prec" in r.stderr and "traceback settings" in r.stderr, r.stderr
    assert not Path(f"{tmp_path / 'bad_3d'}.csr.json").exists()
    _ok("rescore3d", db, db, sw32, tmp_path / "good_3d", "--prec", "fp32", "--gpu", GPU)


@pytest.mark.parametrize("token", ['"stage1_only":true', '"stage1_only" :\n true'])
def test_rescore3d_rejects_compact_stage1_only_json(csr, sw_rev, tmp_path, token):
    td, db, inp, _ = csr
    text = Path(f"{sw_rev}.csr.json").read_text()
    assert "stage1_only" not in text
    forged = tmp_path / "forged"
    _copy_csr(sw_rev, forged, text.replace("{", "{" + token + ",", 1))
    r = _run("rescore3d", db, db, forged, tmp_path / "forged_3d", "--gpu", GPU)
    assert r.returncode != 0 and "stage1_only" in r.stderr, r.stderr
    assert not Path(f"{tmp_path / 'forged_3d'}.csr.json").exists()


def test_rescore3d_rejects_other_db_contents(csr, sw_rev, tmp_path):
    td, db, inp, _ = csr
    assert _manifest(sw_rev)["target_db_identity"].startswith("v2;")
    db2 = _copy_db(db, tmp_path / "db_feat3d")
    feat = np.fromfile(f"{db2}.feat_u8", dtype=np.uint8)
    feat[:64] ^= 0x01
    feat.tofile(f"{db2}.feat_u8")
    r = _run("rescore3d", db2, db2, sw_rev, tmp_path / "other_3d", "--gpu", GPU)
    assert r.returncode != 0 and "db_identity" in r.stderr, r.stderr


# ---- every output path vs every protected input ----

def _snapshot(*dirs):
    return {p: p.read_bytes() for d in dirs for p in Path(d).iterdir() if p.is_file() and not p.is_symlink()}


def test_cross_suffix_symlink_output_is_rejected(csr, tmp_path):
    td, db, inp, base = csr
    src_in = tmp_path / "in"
    _copy_csr(inp, src_in)
    before = _snapshot(tmp_path)
    out = tmp_path / "out"
    Path(f"{out}.scores.f32").symlink_to(f"{src_in}.tids.u32")  # different suffix, same file
    r = _run("score-csr", db, src_in, out, "--rev", "--comp-bias", "--gpu", GPU)
    assert r.returncode != 0 and "would overwrite input" in r.stderr and "tids.u32" in r.stderr, r.stderr
    assert _snapshot(tmp_path) == before


def test_rescore3d_out_tsv_naming_input_csr_is_rejected(csr, sw_rev, tmp_path):
    td, db, inp, _ = csr
    src = tmp_path / "sw"
    _copy_csr(sw_rev, src)
    before = _snapshot(tmp_path)
    for victim in (f"{src}.tids.u32", f"{src}.csr.json"):
        r = _run("rescore3d", db, db, src, tmp_path / "out3d", "--out-tsv", victim, "--gpu", GPU)
        assert r.returncode != 0 and "--out-tsv" in r.stderr and "would overwrite input" in r.stderr, r.stderr
    assert _snapshot(tmp_path) == before


def test_timing_json_naming_db_sidecar_is_rejected(csr, sw_rev, tmp_path):
    td, db, inp, base = csr
    db2 = _copy_db(db, tmp_path / "db_t")
    src = tmp_path / "sw"
    _copy_csr(sw_rev, src)
    before = _snapshot(tmp_path / "db_t", tmp_path)
    hard = tmp_path / "hardlink.json"
    os.link(f"{db2}.aa", hard)  # a hard link to a DB sidecar under another name
    cases = [
        ("score-csr", db2, src, tmp_path / "o1", "--rev", "--comp-bias", "--timing-json", f"{db2}.meta"),
        ("score-csr", db2, src, tmp_path / "o2", "--rev", "--comp-bias", "--timing-json", hard),
        ("rescore3d", db2, db2, src, tmp_path / "o3", "--timing-json", f"{db2}.conf_u8"),
        ("search", db2, db2, "none", "--topk", 5, "--rev", "--out-bin", tmp_path / "o4", "--timing-json", f"{db2}.feat_u8"),
    ]
    for args in cases:
        r = _run(*args, "--gpu", GPU)
        assert r.returncode != 0 and "--timing-json" in r.stderr and "would overwrite input" in r.stderr, (args, r.stderr)
    hard.unlink()
    assert _snapshot(tmp_path / "db_t", tmp_path) == before


def test_build_diag_index_cannot_replace_db_sidecar(csr, tmp_path):
    td, db, inp, base = csr
    db2 = _copy_db(db, tmp_path / "db_i")
    before = _snapshot(tmp_path / "db_i")
    victims = [f"{db2}{sfx}" for sfx in (".ca", ".tier0_fp16", ".meta", ".feat_u8") if Path(f"{db2}{sfx}").exists()]
    assert victims
    for victim in victims:
        r = _run("build-diag-index", db2, victim, "--gpu", GPU)
        assert r.returncode != 0 and "would overwrite input" in r.stderr, (victim, r.stderr)
    assert _snapshot(tmp_path / "db_i") == before
