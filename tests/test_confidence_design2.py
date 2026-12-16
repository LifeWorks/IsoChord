"""Design-2 confidence sidecar, confidence-weighted SW, and PAE-gate tests."""
from __future__ import annotations

import ctypes
import json
import math
import os
import subprocess
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from zerop import cli, kernels
from zerop.confidence import (
    _lddt_of_sigma, chop_pae_blocks, conf_to_u8, confidence_from_backbone,
    load_pae_json, pae_block_vectors, plddt_to_conf,
)
from zerop.constants import AA_WEIGHT, COS_SCALE, COS_SHIFT, DIM, GAP_EXTEND, GAP_OPEN, TIER0_DIM
from zerop.features import featurize
from zerop.io import Entry, load_set, read_blocks, write_set
from zerop.pool import domain_vector
from zerop.search import createdb, createdb_from_prefix, search_to_file, stage1_block_search, stage1_dual_channel_merge
from zerop.structure import read_structure

ROOT = Path(__file__).resolve().parents[1]
BINARY_DIR = Path(os.environ.get("ZEROP_BIN", ROOT / "bin"))
BIN = BINARY_DIR / "sw_fast_0p_mmap"
GPU_BIN = BINARY_DIR / "sw_fast_0p_gpu"
EXT = Path(os.environ.get("ZEROP_CONFIDENCE_DATA", ROOT / "confidence_data"))
B62_ORDER = "ARNDCQEGHILKMFPSTWYV"
B62 = {
    "A": [4,-1,-2,-2,0,-1,-1,0,-2,-1,-1,-1,-1,-2,-1,1,0,-3,-2,0],
    "R": [-1,5,0,-2,-3,1,0,-2,0,-3,-2,2,-1,-3,-2,-1,-1,-3,-2,-3],
    "N": [-2,0,6,1,-3,0,0,0,1,-3,-3,0,-2,-3,-2,1,0,-4,-2,-3],
    "D": [-2,-2,1,6,-3,0,2,-1,-1,-3,-4,-1,-3,-3,-1,0,-1,-4,-3,-3],
    "C": [0,-3,-3,-3,9,-3,-4,-3,-3,-1,-1,-3,-1,-2,-3,-1,-1,-2,-2,-1],
    "Q": [-1,1,0,0,-3,5,2,-2,0,-3,-2,1,0,-3,-1,0,-1,-2,-1,-2],
    "E": [-1,0,0,2,-4,2,5,-2,0,-3,-3,1,-2,-3,-1,0,-1,-3,-2,-2],
    "G": [0,-2,0,-1,-3,-2,-2,6,-2,-4,-4,-2,-3,-3,-2,0,-2,-2,-3,-3],
    "H": [-2,0,1,-1,-3,0,0,-2,8,-3,-3,-1,-2,-1,-2,-1,-2,-2,2,-3],
    "I": [-1,-3,-3,-3,-1,-3,-3,-4,-3,4,2,-3,1,0,-3,-2,-1,-3,-1,3],
    "L": [-1,-2,-3,-4,-1,-2,-3,-4,-3,2,4,-2,2,0,-3,-2,-1,-2,-1,1],
    "K": [-1,2,0,-1,-3,1,1,-2,-1,-4,-2,5,-1,-3,-1,0,-1,-3,-2,-2],
    "M": [-1,-1,-2,-3,-1,0,-2,-3,-2,1,2,-1,5,0,-2,-1,-1,-1,-1,1],
    "F": [-2,-3,-3,-3,-2,-3,-3,-3,-1,0,0,-3,0,6,-4,-2,-2,1,3,-1],
    "P": [-1,-2,-2,-1,-3,-1,-1,-2,-2,-3,-3,-1,-2,-4,7,-1,-1,-4,-3,-2],
    "S": [1,-1,1,0,-1,0,0,0,-1,-2,-2,0,-1,-2,-1,4,1,-3,-2,-2],
    "T": [0,-1,0,-1,-1,-1,-1,-2,-2,-1,-1,-1,-1,-2,-1,1,5,-2,-2,0],
    "W": [-3,-3,-4,-4,-2,-2,-3,-2,-2,-3,-2,-3,-1,1,-4,-3,-2,11,2,-3],
    "Y": [-2,-2,-2,-3,-2,-1,-2,-3,2,-1,-1,-2,-1,3,-3,-2,-2,2,7,-1],
    "V": [0,-3,-3,-3,-1,-2,-2,-3,-3,3,1,-2,1,-1,-2,-2,0,-3,-1,4],
}


def _have_mmap():
    return BIN.exists()


needs_mmap = pytest.mark.skipif(not _have_mmap(), reason="sw_fast_0p_mmap not built")


def _entry(name, L, seed, conf):
    rng = np.random.default_rng(seed)
    t = np.arange(L, dtype=np.float32) * 3.8
    ca = np.stack([
        np.cos(t * 0.31 + seed) * (t + 1.0) * 0.23,
        np.sin(t * 0.27 + seed) * (t + 1.0) * 0.21,
        t * 0.19 + np.sin(t * 0.11),
    ], axis=1).astype(np.float32)
    X = rng.normal(size=(L, DIM)).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    seq = "".join(rng.choice(list(B62_ORDER), size=L))
    vec = rng.normal(size=TIER0_DIM).astype(np.float32)
    return Entry(name, ca, seq, X, np.ones(L, np.int32), vec, np.asarray(conf, dtype=np.uint8))


def _make_db(tmp_path, conf_values, name="db"):
    c1, c2 = conf_values
    ents = [_entry("q0", 19, 11, c1), _entry("t0", 23, 17, c2)]
    return createdb(ents, tmp_path / name), ents


def _run_mmap(db, qlist, out, *extra, check=True):
    cmd = [str(BIN), "search", str(qlist), str(db), str(out),
           "--topk", "10", "--max-out", "10", "--threads", "1", "--no-exclude-self",
           "--cos-scale", str(COS_SCALE), "--cos-shift", str(COS_SHIFT),
           "--aa-weight", str(AA_WEIGHT), "--gap-open", str(GAP_OPEN), "--gap-extend", str(GAP_EXTEND),
           *map(str, extra)]
    r = subprocess.run(cmd, text=True, capture_output=True)
    if check and r.returncode != 0:
        raise AssertionError(f"kernel failed rc={r.returncode}\nSTDERR:\n{r.stderr}\nCMD: {' '.join(cmd)}")
    return r


def test_confidence_conversion_modes():
    x = np.array([0.0, 49.9, 50.0, 65.0, 80.0, 100.0], dtype=np.float32)
    np.testing.assert_allclose(plddt_to_conf(x, "ramp"), [0, 0, 0, 0.5, 1, 1], atol=1e-6)
    np.testing.assert_allclose(plddt_to_conf(x, "linear"), [0, 0.499, 0.5, 0.65, 0.8, 1], atol=1e-3)
    np.testing.assert_array_equal(plddt_to_conf(x, "mask50"), [0, 0, 1, 1, 1, 1])
    g = plddt_to_conf(x, "gaussian")
    assert np.all(np.diff(g) >= -1e-6) and g[0] < 0.01 and g[-1] == pytest.approx(1.0)
    q = conf_to_u8([0.0, 0.5, 1.0])
    assert q.tolist() == [0, 128, 255]


def test_lddt_two_sided_gaussian_curve():
    sigmas = np.geomspace(0.2, 1e6, 200)
    assert np.all(np.diff(_lddt_of_sigma(sigmas)) < 0)
    np.testing.assert_array_equal(_lddt_of_sigma([0.0, 1e-6, np.inf]), [1.0, 1.0, 0.0])
    expected = sum(math.erf(t / math.sqrt(2.0)) for t in (0.5, 1.0, 2.0, 4.0)) / 4.0
    assert _lddt_of_sigma(1.0) == pytest.approx(expected, abs=1e-15)
    g = plddt_to_conf([30, 50, 70, 90], mode="gaussian")
    assert np.all(np.diff(g) > 0)
    assert 0.15 < g[0] < 0.30 and 0.60 < g[1] < 0.75 and 0.95 < g[3] < 0.99


def test_load_pae_json_symmetry(tmp_path):
    path = tmp_path / "pae.json"
    path.write_text(json.dumps([{"predicted_aligned_error": [[0, 2], [9, 1]]}]))
    sym = load_pae_json(path)
    assert sym.dtype == np.float32
    np.testing.assert_array_equal(sym, [[0, 5.5], [5.5, 1]])
    np.testing.assert_array_equal(load_pae_json(path, symmetric=False), [[0, 2], [9, 1]])


def test_structure_bfactor_occupancy_extraction(tmp_path):
    pdb = tmp_path / "mini.pdb"
    pdb.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  0.50 35.00           C\n"
        "ATOM      2  CA  GLY A   2       3.800   0.000   0.000  1.00 85.00           C\n"
        "ATOM      3  CA  SER A   3       7.600   0.000   0.000  0.00 95.00           C\n"
        "END\n"
    )
    b = read_structure(pdb)
    np.testing.assert_allclose(b.bfactor, [35.0, 85.0, 95.0])
    np.testing.assert_allclose(b.occ, [0.5, 1.0, 0.0])
    np.testing.assert_allclose(confidence_from_backbone(b), [0.5, 1.0, 0.0])
    np.testing.assert_allclose(confidence_from_backbone(b, bfactor_is_plddt=True), [0.0, 1.0, 0.0])


def test_ca_altloc_occupancy_sums_and_coordinates_keep_highest(tmp_path):
    pdb = tmp_path / "altlocs.pdb"
    pdb.write_text(
        "ATOM      1  CA AALA A   1       0.000   0.000   0.000  0.50 30.00           C\n"
        "ATOM      2  CA BALA A   1       1.000   0.000   0.000  0.50 40.00           C\n"
        "ATOM      3  CA AGLY A   2       2.800   0.000   0.000  0.20 15.00           C\n"
        "ATOM      4  CA BGLY A   2       3.800   0.000   0.000  0.50 20.00           C\n"
        "ATOM      5  CA ASER A   3       7.600   0.000   0.000  0.60 35.00           C\n"
        "ATOM      6  CA BSER A   3       8.600   0.000   0.000  0.50 45.00           C\n"
        "END\n"
    )
    b = read_structure(pdb)
    np.testing.assert_allclose(b.ca[:, 0], [0, 3.8, 7.6])
    np.testing.assert_array_equal(b.bfactor, [30, 20, 35])
    np.testing.assert_allclose(confidence_from_backbone(b), [1, 0.7, 1])


@needs_mmap
@pytest.mark.parametrize(("target_header", "flags"), [
    ("REMARK   2 RESOLUTION.    2.00 ANGSTROMS.\n", ["--bfactor-is-plddt"]),
    ("EXPDTA    X-RAY DIFFRACTION\n", ["--query-bfactor-is-plddt", "--target-bfactor-is-plddt"]),
    ("EXPDTA    ELECTRON MICROSCOPY\n", ["--bfactor-is-plddt"]),
])
def test_easy_search_mixed_afdb_query_and_experimental_target(tmp_path, monkeypatch, target_header, flags):
    query = tmp_path / ("AF-P12345-F1-model_v6.pdb" if "--bfactor-is-plddt" in flags else "model.pdb")
    target = tmp_path / "expt.pdb"
    atoms = (
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C\n"
        "ATOM      2  CA  GLY A   2       3.800   0.000   0.000  0.50 35.00           C\n"
        "ATOM      3  CA  SER A   3       7.600   0.000   0.000  1.00 90.00           C\n"
        "END\n"
    )
    query.write_text(atoms)
    target.write_text(target_header + atoms)
    sidecars = []

    def read_confidence(qdb, tdb, *_args, **_kwargs):
        sidecars.extend(Path(f"{db}.conf_u8").read_bytes() for db in (qdb, tdb))

    monkeypatch.setattr(cli, "_run_search_output_or_exit", read_confidence)
    with pytest.warns(UserWarning, match=r"expt\.pdb: ignoring B-factors as pLDDT \(experimental structure\)"):
        cli.main(["easy-search", str(query), str(target), "--tmp", str(tmp_path), *flags])
    assert sidecars == [bytes([0, 0, 255]), bytes([255, 128, 255])]


def _zigzag_backbone(L=9):
    ca = np.zeros((L, 3), dtype=np.float64)
    ca[:, 0] = np.arange(L) * 3.8
    ca[:, 1] = (np.arange(L) % 2) * 1.7
    bb = np.full((L, 3, 3), np.nan)
    bb[:, 1] = ca
    return bb, np.ones(L, np.int32)


def test_pae_gate_fallback_and_filtering():
    bb, seg = _zigzag_backbone()
    base = featurize(bb, seg)
    high = np.full((len(bb), len(bb)), 31.75, dtype=np.float32)
    np.fill_diagonal(high, 0.0)
    gated_fallback = featurize(bb, seg, pae=high, pae_max=10.0)
    # Rows without any eligible partner fall back to the unfiltered baseline partner set.
    np.testing.assert_array_equal(gated_fallback.view(np.uint32), base.view(np.uint32))

    low = high.copy()
    low[1, 6] = low[6, 1] = 4.0
    gated = featurize(bb, seg, pae=low, pae_max=10.0)
    assert gated.shape == base.shape and np.isfinite(gated).all()
    assert not np.array_equal(gated.view(np.uint32), base.view(np.uint32))


def test_real_afdb_confidence_and_pae_smoke():
    pdb_dir, pae_dir = EXT / "afdb_pdb", EXT / "afdb_pae"
    if not pdb_dir.is_dir() or not pae_dir.is_dir():
        pytest.skip("external AFDB confidence test data absent")
    pdb = sorted(pdb_dir.glob("*.pdb"))[:1]
    if not pdb:
        pytest.skip("external AFDB confidence test data absent")
    sid = pdb[0].stem
    pae_path = pae_dir / f"{sid}.json"
    if not pae_path.is_file():
        pytest.skip("matching external PAE absent")
    b = read_structure(pdb[0])
    pae = load_pae_json(pae_path)
    assert pae.shape == (len(b), len(b))
    conf = confidence_from_backbone(b, bfactor_is_plddt=True)
    assert conf.shape == (len(b),) and np.all((conf >= 0) & (conf <= 1))
    X = featurize(b.bb, b.seg, pae=pae, pae_max=10.0)
    assert X.shape == (len(b), DIM) and np.isfinite(X).all()


def test_pae_blocks_and_segment_breaks():
    bb, seg = _zigzag_backbone(84)
    seg[25:] = 8
    first = np.r_[0:18, 19:38]
    second = np.arange(38, 74)
    plddt = np.full(len(bb), 85.0)
    plddt[[18, *range(74, 84)]] = 49.0
    plddt[0] = 50.0
    pae = np.full((len(bb), len(bb)), 30.0, dtype=np.float32)
    for block in (first, second):
        pae[np.ix_(block, block)] = 10.0
    pae[0, 1], pae[1, 0] = 6.0, 14.0
    pae[74:, :] = pae[:, 74:] = 1.0

    found = chop_pae_blocks(plddt, pae)
    assert len(found) == 2
    np.testing.assert_array_equal(found[0], first)
    np.testing.assert_array_equal(found[1], second)
    z, idx = pae_block_vectors(bb, seg, plddt, pae)
    assert z.shape == (2, TIER0_DIM) and z.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(z, axis=1), 1.0, atol=1e-6)
    np.testing.assert_array_equal(idx[0], first)
    np.testing.assert_array_equal(idx[1], second)
    split_seg = np.repeat(np.arange(3, dtype=np.int32), [18, 6, 13])
    np.testing.assert_array_equal(z[0], domain_vector(featurize(bb[first], split_seg), split_seg))
    np.testing.assert_array_equal(z[1], domain_vector(featurize(bb[second], seg[second]), seg[second]))

    fallback, idx = pae_block_vectors(bb, seg, plddt, pae, min_len=38, pae_gate=10.0)
    assert idx == []
    np.testing.assert_array_equal(fallback, domain_vector(featurize(bb, seg, pae=pae), seg)[None, :])


def test_real_afdb_v6_pae_blocks():
    manifest = EXT / "manifest_v2.json"
    if not manifest.is_file():
        pytest.skip("external AFDB v6 manifest absent")
    for row in json.loads(manifest.read_text()):
        pdb = EXT / "afdb_pdb" / Path(row["afdb_pdb"]).name
        pae_path = EXT / "afdb_pae" / Path(row["afdb_pae"]).name
        if row["afdb_version"] == 6 and row["global_plddt"] > 90 and pdb.is_file() and pae_path.is_file():
            break
    else:
        pytest.skip("matching AFDB v6 PDB and PAE files absent")
    b = read_structure(pdb)
    pae = load_pae_json(pae_path)
    z, blocks = pae_block_vectors(b.bb, b.seg, b.bfactor, pae)
    assert blocks and z.shape == (len(blocks), TIER0_DIM)
    np.testing.assert_allclose(np.linalg.norm(z, axis=1), 1.0, atol=1e-6)
    residues = np.concatenate(blocks)
    assert len(residues) == len(np.unique(residues))
    for block in blocks:
        assert len(block) >= 35 and (np.diff(block) > 0).all()
        assert (b.bfactor[block] >= 50).all() and (pae[np.ix_(block, block)] <= 10).all()


def test_stage1_block_search_matches_parentwise_cosine():
    rng = np.random.default_rng(7)
    q = rng.normal(size=(5, TIER0_DIM)).astype(np.float32)
    t = rng.normal(size=(6, TIER0_DIM)).astype(np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    qmap, tmap = np.array([2, 0, 2, 1, 0]), np.array([0, 3, 1, 2, 0, 1])
    dots = q @ t.T
    expected = np.array([[dots[np.ix_(qmap == i, tmap == j)].max() for j in range(4)] for i in range(3)])
    order = np.argsort(-expected, kind="stable")[:, :3]
    scores, ids = stage1_block_search(q, qmap, t, tmap, 3, 4, topk=3)
    np.testing.assert_array_equal(ids, order)
    np.testing.assert_allclose(scores, np.take_along_axis(expected, order, axis=1), atol=1e-7)

    scores, ids = stage1_block_search(q, np.arange(len(q)), t, np.arange(len(t)),
                                      len(q), len(t), topk=len(t))
    order = np.argsort(-dots, kind="stable")
    np.testing.assert_array_equal(ids, order)
    np.testing.assert_allclose(scores, np.take_along_axis(dots, order, axis=1), atol=1e-7)
    _, tied_ids = stage1_block_search(q[:1], [0], t[[0, 0]], [0, 1], 1, 2, topk=1)
    np.testing.assert_array_equal(tied_ids, [[0]])


def test_stage1_dual_channel_merge_deduplicates_at_matched_budget():
    struct_ids = [0, 1, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    seq_ids = [0, 1, 10, 2, 4, 11, 5, 12]
    np.testing.assert_array_equal(stage1_dual_channel_merge(struct_ids, seq_ids, topk=10),
                                  [0, 1, 2, 3, 10, 4, 5, 6, 7, 11])
    np.testing.assert_array_equal(stage1_dual_channel_merge([0], [0, 1, 2], topk=3), [0, 1, 2])
    np.testing.assert_array_equal(stage1_dual_channel_merge([[1, 2]], [[3, 4]], topk=2, struct_ratio=0.5),
                                  [[1, 3]])


@needs_mmap
def test_block_sidecars_round_trip_and_database_build(tmp_path):
    entries = [_entry("q0", 19, 11, np.zeros(19)), _entry("t0", 23, 17, np.zeros(23))]
    block_vecs = np.eye(3, TIER0_DIM, dtype=np.float32)
    entries[0].block_vecs, entries[1].block_vecs = block_vecs[:2], block_vecs[2:]
    src = tmp_path / "raw"
    paths = write_set(src, entries)
    vecs, parent = read_blocks(src, len(entries))
    assert paths["block_vecs"].name == "raw.blocks.tier0.bin"
    assert paths["block_map"].name == "raw.blocks.map.u32"
    assert vecs.dtype == np.float32 and parent.dtype == np.uint32
    np.testing.assert_array_equal(parent, [0, 0, 1])
    np.testing.assert_array_equal(vecs, np.vstack([e.block_vecs for e in entries]))
    for actual, expected in zip(load_set(src), entries):
        np.testing.assert_array_equal(actual.block_vecs, expected.block_vecs)
    db = createdb_from_prefix(src, tmp_path / "from_prefix")
    direct = createdb(entries, tmp_path / "direct")
    for prefix in (db, direct):
        db_vecs, db_parent = read_blocks(prefix, len(entries))
        np.testing.assert_array_equal(db_vecs, vecs)
        np.testing.assert_array_equal(db_parent, parent)
    for e in entries:
        e.block_vecs = None
    write_set(src, entries)
    createdb_from_prefix(src, db)
    assert read_blocks(src, len(entries)) is None and read_blocks(db, len(entries)) is None
    createdb_from_prefix(src, db, pae_chop=True)
    fallback, fallback_map = read_blocks(db, len(entries))
    np.testing.assert_array_equal(fallback, np.stack([e.vec for e in entries]))
    np.testing.assert_array_equal(fallback_map, [0, 1])


@needs_mmap
def test_pae_chop_cli_builds_sidecars(tmp_path, capsys):
    bb, _ = _zigzag_backbone(17)
    pdb = tmp_path / "synthetic.pdb"
    pdb.write_text("".join(
        f"ATOM  {i:5d}  CA  ALA A{i:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00{85.0:6.2f}           C\n"
        for i, (x, y, z) in enumerate(bb[:, 1], 1)) + "END\n")
    pae = np.full((len(bb), len(bb)), 30.0, dtype=np.float32)
    pae[:8, :8] = pae[8:, 8:] = 8.0
    pdb.with_suffix(".json").write_text(json.dumps({"pae": pae.tolist()}))
    flags = ["--pae-dir", str(tmp_path), "--pae-chop-max", "8", "--pae-chop-min-plddt", "85",
             "--pae-chop-min-len", "8"]
    raw, db = tmp_path / "raw", tmp_path / "db"
    cli.main(["featurize", str(pdb), "-o", str(raw), *flags])
    assert read_blocks(raw, 1) is None
    cli.main(["featurize", str(pdb), "-o", str(raw), *flags, "--pae-chop"])
    cli.main(["createdb", str(pdb), "-o", str(db), *flags, "--pae-chop"])
    capsys.readouterr()
    raw_vecs, raw_map = read_blocks(raw, 1)
    db_vecs, db_map = read_blocks(db, 1)
    assert raw_vecs.shape == (2, TIER0_DIM)
    np.testing.assert_array_equal(raw_map, [0, 0])
    np.testing.assert_array_equal(db_vecs, raw_vecs)
    np.testing.assert_array_equal(db_map, raw_map)


@needs_mmap
def test_conf_u8_created_and_all255_bit_identity(tmp_path):
    conf = [np.full(19, 255, np.uint8), np.full(23, 255, np.uint8)]
    db, _ = _make_db(tmp_path, conf)
    assert Path(str(db) + ".conf_u8").is_file()
    assert Path(str(db) + ".conf_u8").stat().st_size == 42
    qlist = tmp_path / "q.txt"
    qlist.write_text("q0\n")
    outs = {}
    for mode, extra in [("off", ()), ("on", ("--conf-weight",))]:
        out = tmp_path / f"{mode}.tsv"
        result = _run_mmap(db, qlist, out, "--isa", "avx2", *extra)
        assert ("WARNING: --conf-weight found no non-unit .conf_u8" in result.stderr) == (mode == "on")
        outs[mode] = out.read_bytes()
    assert outs["on"] == outs["off"]
    r = subprocess.run([str(BIN), "search", str(qlist), str(db), str(tmp_path / "v.tsv"),
                        "--topk", "10", "--max-out", "10", "--threads", "1", "--no-exclude-self",
                        "--isa", "vnni256", "--conf-weight"], text=True, capture_output=True)
    if r.returncode == 0:
        assert (tmp_path / "v.tsv").read_bytes() == outs["off"]
    else:
        assert "lacks AVX-512" in r.stderr or "VNNI" in r.stderr


@needs_mmap
def test_missing_conf_sidecar_is_exactly_backward_compatible(tmp_path):
    db, ents = _make_db(tmp_path, [np.full(19, 255, np.uint8), np.full(23, 255, np.uint8)], "noconf")
    for e in ents:
        e.conf = None
    # Rebuild without confidence entries; createdb must not leave or require a stale sidecar.
    db = createdb(ents, tmp_path / "noconf2")
    assert not Path(str(db) + ".conf_u8").exists()
    qlist = tmp_path / "q.txt"
    qlist.write_text("q0\n")
    off = tmp_path / "off.tsv"
    on = tmp_path / "on.tsv"
    _run_mmap(db, qlist, off, "--isa", "avx2")
    result = _run_mmap(db, qlist, on, "--isa", "avx2", "--conf-weight")
    assert "WARNING: --conf-weight found no non-unit .conf_u8" in result.stderr
    assert on.read_bytes() == off.read_bytes()


@needs_mmap
@pytest.mark.parametrize("size", [0, 41, 43])
def test_mmap_rejects_confidence_sidecar_size_mismatch(tmp_path, size):
    db, _ = _make_db(tmp_path, [np.full(19, 255), np.full(23, 255)])
    Path(f"{db}.conf_u8").write_bytes(bytes([255]) * size)
    result = _run_mmap(db, db, tmp_path / "out.tsv", "--conf-weight", check=False)
    assert result.returncode != 0
    assert ".conf_u8 must contain one byte per residue" in result.stderr


@pytest.fixture
def diag_gpu():
    if not GPU_BIN.is_file():
        pytest.skip("sw_fast_0p_gpu not built")
    try:
        driver = ctypes.CDLL("libcuda.so.1")
    except OSError as exc:
        pytest.skip(f"CUDA driver is unavailable: {exc}")
    device = ctypes.c_int()
    if driver.cuInit(0) or driver.cuDeviceGet(ctypes.byref(device), 0):
        pytest.skip("CUDA device 0 is unavailable")
    capability = [ctypes.c_int(), ctypes.c_int()]
    for attribute, value in zip((75, 76), capability):
        assert driver.cuDeviceGetAttribute(ctypes.byref(value), attribute, device) == 0
    if tuple(value.value for value in capability) < (7, 5):
        pytest.skip("diag requires CUDA compute capability 7.5 or newer")
    return GPU_BIN


def _gpu_diag_dump(binary, query, target, path, *extra):
    result = subprocess.run(
        [str(binary), "search", str(query), str(target), "none", "--stage1-mode", "diag",
         "--stage1-only", "--out-bin", str(path) + ".csr", "--no-exclude-self", "--topk", "4",
         "--diag-dump-scores", str(path), "--timing-json", str(path) + ".timing.json", *extra],
        text=True, capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    timing = json.loads(Path(f"{path}.timing.json").read_text())
    assert timing["conf_weight_scope"] == "stage1"
    if "--conf-weight" in extra and not timing["conf_weight"]:
        assert "WARNING: --conf-weight found no non-unit .conf_u8" in result.stderr
    raw = path.read_bytes()
    assert raw[:8] == b"DIAGSC1\0"
    shape = tuple(np.frombuffer(raw, dtype="<u8", count=2, offset=8))
    return raw, np.frombuffer(raw, dtype="<f4", offset=24).reshape(shape)


DIAG_CONFIDENCE_MODES = [
    pytest.param((), id="native"),
    pytest.param(("--diag-null", "empirical"), id="empirical"),
    pytest.param(("--diag-query-mode", "ternary"), id="ternary"),
    pytest.param(("--diag-null", "empirical", "--diag-query-mode", "ternary",
                  "--diag-reducer", "top3"), id="empirical-ternary-top3"),
]


@needs_mmap
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("mode", DIAG_CONFIDENCE_MODES)
def test_gpu_diag_confidence_unit_and_missing_bit_identity(tmp_path, diag_gpu, streaming, mode):
    entries = [_entry(f"p{i}", n, i, np.full(n, 255, np.uint8))
               for i, n in enumerate((5, 41, 87, 1200))]
    db = createdb(entries, tmp_path / "db")
    opts = (*mode, "--diag-tau", "1")
    if streaming:
        opts += ("--max-block-bytes", str(32 << 20))
    raw, scores = _gpu_diag_dump(diag_gpu, db, db, tmp_path / "off", *opts)
    assert np.max(scores) > 0
    assert _gpu_diag_dump(diag_gpu, db, db, tmp_path / "unit", *opts, "--conf-weight")[0] == raw
    Path(str(db) + ".conf_u8").unlink()
    assert _gpu_diag_dump(diag_gpu, db, db, tmp_path / "missing", *opts, "--conf-weight")[0] == raw
    for suffix in ("qids.u32", "offsets.u64", "tids.u32", "scores.f32"):
        off, unit, missing = [(tmp_path / f"{arm}.csr.{suffix}").read_bytes()
                              for arm in ("off", "unit", "missing")]
        assert off == unit == missing
    # Exercise confidence-enabled scoring on unit windows, including a short
    # chain, by placing a masked chain in a separate query DB.
    mixed = [*entries[:-1], replace(entries[-1], conf=np.zeros_like(entries[-1].conf))]
    query_db = createdb(mixed, tmp_path / "mixed-query")
    _, mixed_scores = _gpu_diag_dump(diag_gpu, query_db, db, tmp_path / "mixed", *opts, "--conf-weight")
    assert scores[0, 0] > 0
    np.testing.assert_array_equal(mixed_scores[:-1].view(np.uint32), scores[:-1].view(np.uint32))
    np.testing.assert_array_equal(mixed_scores[-1].view(np.uint32), 0)


@needs_mmap
@pytest.mark.parametrize("mode", [*DIAG_CONFIDENCE_MODES, pytest.param(("--diag-bits", "4"), id="4bit"),
                                  pytest.param(("--diag-bits", "8"), id="8bit")])
def test_gpu_diag_confidence_zero_masks_spaghetti(tmp_path, diag_gpu, mode):
    length = 53
    low = conf_to_u8(plddt_to_conf(np.full(length, 35.0), "ramp"))
    steps = np.random.default_rng(91).normal(size=(length, 3))
    ca = np.cumsum(3.8 * steps / np.linalg.norm(steps, axis=1, keepdims=True), axis=0).astype(np.float32)
    bb = np.full((length, 3, 3), np.nan, dtype=np.float32)
    bb[:, 1] = ca
    seg = np.ones(length, dtype=np.int32)
    feat = featurize(bb, seg)
    spaghetti = Entry("spaghetti", ca, "A" * length, feat, seg, domain_vector(feat, seg), low)
    queries = [spaghetti, replace(spaghetti, name="unit", conf=np.full(length, 255, np.uint8)),
               replace(spaghetti, name="half", conf=np.full(length, 128, np.uint8))]
    targets = [replace(spaghetti, name="low"), queries[1]]
    targets.extend(_entry(f"null{i}", 99, i, np.full(99, 255, np.uint8)) for i in range(8))
    qdb = createdb(queries, tmp_path / "query")
    tdb = createdb(targets, tmp_path / "target")
    opts = (*mode, "--diag-tau", "1")
    _, off = _gpu_diag_dump(diag_gpu, qdb, tdb, tmp_path / "off", *opts)
    _, on = _gpu_diag_dump(diag_gpu, qdb, tdb, tmp_path / "on", *opts, "--conf-weight")
    assert off[0, 0] > 1
    np.testing.assert_array_equal(on[0].view(np.uint32), 0)
    np.testing.assert_array_equal(on[:, 0].view(np.uint32), 0)
    assert on[1, 1] > 1
    if "--diag-bits" not in mode:
        # The same projected signs yield half the weight, modulo fixed-point rounding.
        assert on[2, 1] == pytest.approx(on[1, 1] * 128 / 255, abs=0.1)
    if "--diag-null" in mode:
        off_timing = json.loads((tmp_path / "off.timing.json").read_text())
        on_timing = json.loads((tmp_path / "on.timing.json").read_text())
        masked_windows = (length - 8) // 3 + 1
        assert on_timing["diag_null_n_windows"] == off_timing["diag_null_n_windows"] - masked_windows


def test_gpu_diag_confidence_routed_by_python(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(kernels, "run", lambda kernel, args: calls.append((kernel, args)))
    search_to_file("q", "t", tmp_path / "out.tsv", gpu=0, stage1_mode="diag", conf_weight=True,
                   diag_null="empirical", diag_query_mode="ternary", diag_reducer="top3")
    cli.main(["search", "q", "t", "-o", str(tmp_path / "cli.tsv"),
              "--gpu", "0", "--stage1-mode", "diag", "--conf-weight",
              "--diag-null", "empirical", "--diag-query-mode", "ternary", "--diag-reducer", "top3"])
    assert len(calls) == 2
    for kernel, args in calls:
        assert kernel == "sw_fast_0p_gpu"
        assert "--conf-weight" in args
        assert args[args.index("--stage1-mode") + 1] == "diag"
        assert args[args.index("--diag-null") + 1] == "empirical"
        assert args[args.index("--diag-query-mode") + 1] == "ternary"
        assert args[args.index("--diag-reducer") + 1] == "top3"
    search_to_file("q", "t", tmp_path / "tier0.tsv", gpu=0, conf_weight=True)
    cli.main(["search", "q", "t", "-o", str(tmp_path / "tier0-cli.tsv"),
              "--gpu", "0", "--stage1-mode", "tier0", "--conf-weight"])
    assert len(calls) == 4
    for kernel, args in calls[2:]:
        assert kernel == "sw_fast_0p_gpu"
        assert "--conf-weight" in args


def _gpu_sw(binary, query, target, path, *extra, admission=("--topk", "10")):
    prefix = str(path) + ".csr"
    result = subprocess.run(
        [str(binary), "search", str(query), str(target), str(path), "--out-bin", prefix,
         "--no-exclude-self", "--max-out", "0", "--timing-json", str(path) + ".timing.json",
         *admission, *extra],
        text=True, capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    timing = json.loads(Path(f"{path}.timing.json").read_text())
    assert timing["conf_weight_scope"] == "stage1+stage2"
    manifest = json.loads(Path(f"{prefix}.csr.json").read_text())
    assert manifest["conf_weight_scope"] == timing["conf_weight_scope"]
    assert manifest["conf_weight"] == timing["conf_weight"]
    return timing


def _assert_gpu_csr_equal(path, other):
    for suffix in ("qids.u32", "offsets.u64", "tids.u32", "scores.f32", "csr.json"):
        assert Path(f"{path}.csr.{suffix}").read_bytes() == Path(f"{other}.csr.{suffix}").read_bytes()


@needs_mmap
@pytest.mark.parametrize("prec", ["int8", "fp32"])
@pytest.mark.parametrize("stage1_mode", ["diag", "tier0"])
@pytest.mark.parametrize("rev", [False, True])
def test_gpu_stage2_unit_confidence_bit_identity(tmp_path, diag_gpu, prec, stage1_mode, rev):
    db = createdb([_entry("q", 51, 1, np.full(51, 255)),
                   _entry("t", 34, 2, np.full(34, 255))], tmp_path / "db")
    opts = ("--prec", prec, "--stage1-mode", stage1_mode, "--comp-bias")
    if rev:
        opts += ("--rev",)
    off, unit, missing = (tmp_path / arm for arm in ("off", "unit", "missing"))
    baseline = _gpu_sw(diag_gpu, db, db, off, *opts)
    assert baseline["total_pairs"] > 0
    for path in (unit, missing):
        if path == missing:
            Path(f"{db}.conf_u8").unlink()
        timing = _gpu_sw(diag_gpu, db, db, path, *opts, "--conf-weight")
        assert not timing["conf_weight"]
        assert timing["kernel_version"] == baseline["kernel_version"]
        assert path.read_bytes() == off.read_bytes()
        _assert_gpu_csr_equal(path, off)


def _mixed_sw_dbs(tmp_path, length):
    qconf = np.resize(np.array([0, 223, 248, 255, 207, 239, 251], dtype=np.uint8), length)
    tconf = np.resize(np.array([246, 255, 233, 200, 242, 255, 251], dtype=np.uint8), length)
    query = _entry("q", length, 71, qconf)
    match = replace(query, name="match", conf=tconf)
    reverse = replace(match, name="reverse", seq=query.seq[::-1],
                      feat=query.feat[::-1].copy(), conf=tconf[::-1].copy())
    # A short insertion tests affine gaps and shifts both confidence streams.
    insertion = _entry("insert", 6, 19, np.full(6, 117))
    k = length // 2
    gapped = _entry("gapped", length + 6, 97, np.insert(tconf, k, insertion.conf))
    gapped = replace(gapped, seq=query.seq[:k] + insertion.seq + query.seq[k:],
                     feat=np.concatenate([query.feat[:k], insertion.feat, query.feat[k:]]))
    return (createdb([query], tmp_path / "query"),
            createdb([match, reverse, gapped], tmp_path / "targets"))


@needs_mmap
@pytest.mark.parametrize(("prec", "mode", "length"), [
    ("int8", "tier0", 73), ("fp32", "tier0", 73),
    ("int8", "diag", 73), ("fp32", "diag", 73),
    ("int8", "dense", 384),
])
def test_gpu_stage2_mixed_confidence_cpu_parity(tmp_path, diag_gpu, prec, mode, length):
    query, target = _mixed_sw_dbs(tmp_path, length)
    opts = ("--prec", prec, "--conf-weight", "--comp-bias")
    if mode == "dense":
        admission = ("--dense",)
    else:
        admission = ("--stage1-mode", mode, "--topk", "3")
    for rev in (False, True):
        gpu, cpu = (tmp_path / f"{device}_{rev}.tsv" for device in ("gpu", "cpu"))
        flags = opts + (("--rev",) if rev else ())
        timing = _gpu_sw(diag_gpu, query, target, gpu, *flags, admission=admission)
        assert timing["conf_weight"]
        assert (timing["fp32_fallbacks"] > 0) == (length == 384)
        _run_mmap(target, query, cpu, "--isa", "avx2", *flags)
        for name in ("match", "reverse", "gapped"):
            actual = _hit_fields(gpu, "q", name)[0]
            expected = _hit_fields(cpu, "q", name)[0]
            assert actual == pytest.approx(expected, rel=4e-6, abs=5e-4)
            if rev and name != "gapped":
                assert actual > 0 if name == "match" else actual < 0


@needs_mmap
@pytest.mark.parametrize("prec", ["int8", "fp32"])
@pytest.mark.parametrize("zero_side", ["query", "target"])
def test_gpu_stage2_zero_confidence_recovers_pure_blosum(tmp_path, diag_gpu, prec, zero_side):
    length = 71
    query = _entry("q", length, 14, np.full(length, 0 if zero_side == "query" else 255))
    conf = np.full(length, 0 if zero_side == "target" else 255)
    target = replace(query, name="t", conf=conf)
    reverse = replace(target, name="reverse", seq=query.seq[::-1])
    qdb = createdb([query], tmp_path / "query")
    tdb = createdb([target, reverse], tmp_path / "targets")
    for rev in (False, True):
        weighted, pure_aa = (tmp_path / f"{tag}_{rev}.tsv" for tag in ("weighted", "pure"))
        opts = ("--prec", prec, "--comp-bias", "--kernel", "v1") + (("--rev",) if rev else ())
        _gpu_sw(diag_gpu, qdb, tdb, weighted, *opts, "--conf-weight", admission=("--dense",))
        _gpu_sw(diag_gpu, qdb, tdb, pure_aa, *opts, "--cos-scale", "0", "--cos-shift", "0",
                admission=("--dense",))
        assert weighted.read_bytes() == pure_aa.read_bytes()
        assert Path(f"{weighted}.csr.scores.f32").read_bytes() == Path(f"{pure_aa}.csr.scores.f32").read_bytes()
        if rev:
            assert _hit_fields(weighted, "q", "t")[0] > 0
            assert _hit_fields(weighted, "q", "reverse")[0] < 0


@needs_mmap
@pytest.mark.parametrize("mode", [
    *DIAG_CONFIDENCE_MODES,
    pytest.param(("--diag-bits", "4", "--diag-d", "256"), id="native-4bit"),
])
def test_gpu_diagidx2_weighted_round_trip(tmp_path, diag_gpu, mode):
    entries = [_entry(f"t{i}", n, i, np.resize([0, 150, 255, 200, 255], n))
               for i, n in enumerate((5, 41, 87, 249))]
    entries[1] = replace(entries[1], conf=np.zeros(41, np.uint8))
    tdb = createdb(entries, tmp_path / "targets")
    qdb = createdb([replace(e, name=f"q{i}", conf=np.resize([255, 0, 214, 192], len(e.seq)))
                   for i, e in enumerate(entries) if i != 1], tmp_path / "queries")
    index = tmp_path / "weighted.diagidx"
    opts = (*mode, "--conf-weight", "--diag-tau", "1")
    raw, scores = _gpu_diag_dump(diag_gpu, qdb, tdb, tmp_path / "memory", *opts)
    assert np.max(scores) > 0
    np.testing.assert_array_equal(scores[:, 1], 0)
    assert _gpu_diag_dump(diag_gpu, qdb, tdb, tmp_path / "save",
                         *opts, "--diag-save-index", str(index))[0] == raw
    assert index.read_bytes()[:8] == b"DIAGIDX2"
    for label, flags in [("load", ()), ("tiled", ("--max-block-bytes", "16000", "--low-host-ram"))]:
        assert _gpu_diag_dump(diag_gpu, qdb, tdb, tmp_path / label,
                             *opts, "--diag-load-index", str(index), *flags)[0] == raw
        _assert_gpu_csr_equal(tmp_path / label, tmp_path / "memory")
    _assert_gpu_csr_equal(tmp_path / "save", tmp_path / "memory")
    if not mode:
        sw_memory, sw_load = (tmp_path / f"sw_{label}.tsv" for label in ("memory", "load"))
        sw_opts = (*opts, "--stage1-mode", "diag", "--rev")
        _gpu_sw(diag_gpu, qdb, tdb, sw_memory, *sw_opts)
        _gpu_sw(diag_gpu, qdb, tdb, sw_load, *sw_opts, "--diag-load-index", str(index))
        assert sw_load.read_bytes() == sw_memory.read_bytes()
        _assert_gpu_csr_equal(sw_load, sw_memory)
    if "--diag-null" in mode:
        counts = [json.loads((tmp_path / f"{label}.timing.json").read_text())["diag_null_n_windows"]
                  for label in ("memory", "save", "load", "tiled")]
        assert len(set(counts)) == 1


def _gpu_diag_index_command(binary, query, target, out, *args):
    return subprocess.run([str(binary), "search", str(query), str(target), str(out),
                           "--stage1-mode", "diag", *map(str, args)],
                          text=True, capture_output=True)


@needs_mmap
def test_gpu_diagidx2_checksums_and_flag_mismatch(tmp_path, diag_gpu):
    qdb, tdb = _mixed_sw_dbs(tmp_path, 67)
    v1, v2 = (tmp_path / f"v{version}.diagidx" for version in (1, 2))
    for index, flags in ((v1, ()), (v2, ("--conf-weight",))):
        result = subprocess.run([str(diag_gpu), "build-diag-index", str(tdb), str(index), *flags],
                                text=True, capture_output=True)
        assert result.returncode == 0, result.stderr
        assert index.read_bytes()[:8] == (b"DIAGIDX1" if index == v1 else b"DIAGIDX2")

    def reject(index, error, *flags):
        result = _gpu_diag_index_command(diag_gpu, qdb, tdb, tmp_path / "unused.tsv",
                                         "--diag-load-index", index, *flags)
        assert result.returncode == 1 and error in result.stderr, result.stderr

    reject(v1, "DIAGIDX1 cannot be loaded with --conf-weight", "--conf-weight")
    reject(v2, "DIAGIDX2 requires --conf-weight")
    reject(v2, "build flags mismatch", "--conf-weight", "--diag-seed", "999")
    raw = bytearray(v2.read_bytes())
    version, header_bytes = np.frombuffer(raw, dtype="<u4", count=2, offset=8)
    assert version == 2 and header_bytes == 528
    conf_words = int.from_bytes(raw[440:444], "little")
    conf_offset = int.from_bytes(raw[448:456], "little")
    checksum_offset = int.from_bytes(raw[160:168], "little")
    windows = int.from_bytes(raw[64:72], "little")
    assert conf_words == 2 and checksum_offset - conf_offset == windows * 8
    bad = tmp_path / "bad.diagidx"
    raw[conf_offset] ^= 1
    bad.write_bytes(raw)
    reject(bad, "payload checksum mismatch", "--conf-weight")
    raw[conf_offset] ^= 1
    raw[456] ^= 1
    bad.write_bytes(raw)
    reject(bad, "confidence header checksum", "--conf-weight")
    sidecar = Path(f"{tdb}.conf_u8")
    p = bytearray(sidecar.read_bytes())
    p[0] ^= 1
    sidecar.write_bytes(p)
    reject(v2, "target DB fingerprint mismatch (.conf_u8)", "--conf-weight")


@needs_mmap
def test_gpu_diagidx1_unit_target_stays_byte_identical(tmp_path, diag_gpu):
    entries = [_entry("short", 5, 1, np.full(5, 255)),
               _entry("long", 61, 2, np.full(61, 255))]
    tdb = createdb(entries, tmp_path / "targets")
    qdb = createdb([replace(e, name=f"q{i}", conf=np.full(len(e.seq), 217))
                   for i, e in enumerate(entries)], tmp_path / "queries")
    off, unit = (tmp_path / f"{tag}.diagidx" for tag in ("off", "unit"))
    for index, flags in ((off, ()), (unit, ("--conf-weight",))):
        result = subprocess.run([str(diag_gpu), "build-diag-index", str(tdb), str(index), *flags],
                                text=True, capture_output=True)
        assert result.returncode == 0, result.stderr
    assert off.read_bytes() == unit.read_bytes()
    assert off.read_bytes()[:8] == b"DIAGIDX1"
    opts = ("--conf-weight", "--diag-tau", "1")
    raw, _ = _gpu_diag_dump(diag_gpu, qdb, tdb, tmp_path / "memory", *opts)
    assert _gpu_diag_dump(diag_gpu, qdb, tdb, tmp_path / "loaded",
                         *opts, "--diag-load-index", str(unit))[0] == raw
    _assert_gpu_csr_equal(tmp_path / "memory", tmp_path / "loaded")


@needs_mmap
@pytest.mark.skipif(not GPU_BIN.is_file(), reason="sw_fast_0p_gpu not built")
def test_gpu_rescore3d_rejects_weighted_stage2(tmp_path):
    qdb, tdb = _mixed_sw_dbs(tmp_path, 67)
    result = subprocess.run(
        [str(GPU_BIN), "search", str(qdb), str(tdb), str(tmp_path / "out.tsv"),
         "--conf-weight", "--rev", "--rescore3d"],
        text=True, capture_output=True,
    )
    assert result.returncode == 1 and "does not support non-unit --conf-weight" in result.stderr
    prefix = tmp_path / "weighted"
    Path(f"{prefix}.csr.json").write_text(json.dumps({
        "format": "0p_csr_f32_v1", "complete": True, "endian": "little", "rev": True,
        "conf_weight": True, "conf_weight_scope": "stage1+stage2",
    }))
    result = subprocess.run(
        [str(GPU_BIN), "rescore3d", str(qdb), str(tdb), str(prefix), str(tmp_path / "rescored")],
        text=True, capture_output=True,
    )
    assert result.returncode == 1 and "does not support confidence-weighted Stage-2" in result.stderr


@needs_mmap
def test_weighted_scalar_avx2_vnni_unary_selftest():
    r = subprocess.run([str(BIN), "--self-test"], text=True, capture_output=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "UNARY_SELF_TEST_OK" in r.stdout


@needs_mmap
@pytest.mark.parametrize("prec", ["int8", "fp32"])
def test_all_zero_confidence_recovers_pure_blosum_forward_and_reverse(tmp_path, prec):
    conf = [np.zeros(19, np.uint8), np.zeros(23, np.uint8)]
    db, _ = _make_db(tmp_path, conf)
    qlist = tmp_path / "q.txt"
    qlist.write_text("q0\n")
    for rev in (False, True):
        weighted = tmp_path / f"w_{prec}_{rev}.tsv"
        seqonly = tmp_path / f"s_{prec}_{rev}.tsv"
        extra = ["--prec", prec] + (["--rev"] if rev else [])
        _run_mmap(db, qlist, weighted, "--isa", "avx2", "--conf-weight", *extra)
        _run_mmap(db, qlist, seqonly, "--isa", "avx2", "--cos-scale", "0", "--cos-shift", "0", *extra)
        assert weighted.read_bytes() == seqonly.read_bytes()


@needs_mmap
@pytest.mark.parametrize("prec", ["int8", "fp32"])
def test_all_zero_confidence_sequence_fallback_3d(tmp_path, prec):
    if not kernels.has_rescore3d("sw_fast_0p_mmap"):
        pytest.skip("kernel without --rescore3d")
    q = _entry("q0", 41, 11, np.zeros(41))
    t = _entry("t0", 41, 17, np.full(41, 255))
    t.seq = q.seq
    reverse = _entry("reverse", 41, 19, np.full(41, 255))
    reverse.seq = q.seq[::-1]
    db = createdb([q, t, reverse], tmp_path / "db")
    qlist = tmp_path / "q.txt"
    qlist.write_text("q0\n")
    weighted = tmp_path / "w3.tsv"
    seqonly = tmp_path / "s3.tsv"
    opts = ("--isa", "avx2", "--rev", "--comp-bias", "--prec", prec)
    _run_mmap(db, qlist, seqonly, *opts, "--cos-scale", "0", "--cos-shift", "0")
    expected = _hit_fields(seqonly, "q0", "t0")[0]
    assert expected > 0 and _hit_fields(seqonly, "q0", "reverse")[0] < 0
    for extra in ((), ("--t548-neg-3d",)):
        _run_mmap(db, qlist, weighted, *opts, "--conf-weight", "--rescore3d", *extra)
        score, lddt, tm = _hit_fields(weighted, "q0", "t0")
        assert score == expected
        assert 0 < math.sqrt(lddt * tm) < 0.9
        assert _hit_fields(weighted, "q0", "reverse")[0] == 0.0


def _hit_fields(path, query, target):
    for line in path.read_text().splitlines():
        q, t, *numbers = line.split("\t")
        if (q, t) == (query, target):
            return list(map(float, numbers))
    pytest.fail(f"missing hit for {query} and {target} in {path}")


@needs_mmap
@pytest.mark.parametrize(("prec", "multiple"), [("int8", False), ("int8", True),
                                                ("fp32", False), ("fp32", True)])
def test_confidence_3d_floor_suppresses_legacy_structural_boost(tmp_path, prec, multiple):
    if not kernels.has_rescore3d("sw_fast_0p_mmap"):
        pytest.skip("kernel without --rescore3d")
    q = _entry("q0", 52, 5, np.full(52, 140))
    t = _entry("t0", 52, 17, np.full(52, 140))
    t.feat = q.feat.copy()
    t.ca = q.ca * 1.35
    db = createdb([q, t], tmp_path / "db")
    qlist = tmp_path / "q.txt"
    qlist.write_text("q0\nt0\n" if multiple else "q0\n")
    opts = ("--isa", "avx2", "--rev", "--comp-bias", "--prec", prec)
    pre, floor, blend, aa = [tmp_path / f"{tag}.tsv" for tag in ("pre", "floor", "blend", "aa")]
    _run_mmap(db, qlist, pre, *opts, "--conf-weight")
    _run_mmap(db, qlist, floor, *opts, "--conf-weight", "--rescore3d")
    _run_mmap(db, qlist, blend, *opts, "--conf-weight", "--rescore3d", "--conf-3d-blend")
    _run_mmap(db, qlist, aa, *opts, "--prec", "fp32", "--cos-scale", "0", "--cos-shift", "0")
    s_1d = _hit_fields(pre, "q0", "t0")[0]
    s_aa = _hit_fields(aa, "q0", "t0")[0]
    score, lddt, tm = _hit_fields(floor, "q0", "t0")
    legacy, legacy_lddt, legacy_tm = _hit_fields(blend, "q0", "t0")
    g = math.sqrt(lddt * tm)
    rho = (140 / 255)**2
    assert s_aa < s_1d * g and 0.0 < g < 0.9
    assert score == pytest.approx(s_1d * g, rel=3e-5)
    assert legacy == pytest.approx(s_1d * (rho * g + 1 - rho), rel=3e-5)
    assert score < legacy and (lddt, tm) == (legacy_lddt, legacy_tm)

    timing = tmp_path / "timing.json"
    with_bnb = tmp_path / "bnb.tsv"
    _run_mmap(db, qlist, with_bnb, *opts, "--conf-weight", "--rescore3d",
              "--bnb-exact", "--timing-json", timing)
    assert with_bnb.read_bytes() == floor.read_bytes()
    stats = json.loads(timing.read_text())
    assert stats["bnb_mode"] == "none" and stats["bnb_3d_skips"] == 0


@needs_mmap
@pytest.mark.parametrize("prec", ["int8", "fp32"])
def test_confidence_3d_floor_recovers_pair_without_positive_structural_score(tmp_path, prec):
    if not kernels.has_rescore3d("sw_fast_0p_mmap"):
        pytest.skip("kernel without --rescore3d")
    q = _entry("q0", 45, 12, np.full(45, 140))
    t = _entry("t0", 45, 14, np.full(45, 140))
    t.seq = q.seq[:23] + "DEFR" + q.seq[23:-4]
    db = createdb([q, t], tmp_path / "db")
    qlist = tmp_path / "q.txt"
    qlist.write_text("q0\n")
    opts = ("--isa", "avx2", "--rev", "--comp-bias", "--cos-scale", "0")
    aa, out, blend = [tmp_path / f"{tag}.tsv" for tag in ("aa", "out", "blend")]
    _run_mmap(db, qlist, aa, *opts, "--cos-shift", "0", "--prec", "fp32")
    weighted = (*opts, "--cos-shift", "-100", "--prec", prec, "--conf-weight", "--rescore3d")
    _run_mmap(db, qlist, out, *weighted)
    _run_mmap(db, qlist, blend, *weighted, "--conf-3d-blend")
    s_aa = _hit_fields(aa, "q0", "t0")[0]
    assert s_aa > 0
    assert _hit_fields(blend, "q0", "t0") == [0.0, 0.0, 0.0]
    assert _hit_fields(out, "q0", "t0") == [s_aa, 0.0, 0.0]


@needs_mmap
def test_zero_rho_trace_in_mixed_matrix_still_gets_exact_aa_floor(tmp_path):
    if not kernels.has_rescore3d("sw_fast_0p_mmap"):
        pytest.skip("kernel without --rescore3d")
    q = _entry("q0", 45, 12, np.r_[np.zeros(25), np.full(20, 255)])
    t = _entry("t0", 45, 14, np.full(45, 255))
    t.seq = q.seq
    db = createdb([q, t], tmp_path / "db")
    qlist = tmp_path / "q.txt"
    qlist.write_text("q0\n")
    opts = ("--isa", "avx2", "--rev", "--comp-bias", "--prec", "fp32", "--cos-scale", "0")
    aa, pre, floor, blend = [tmp_path / f"{tag}.tsv" for tag in ("aa", "pre", "floor", "blend")]
    _run_mmap(db, qlist, aa, *opts, "--cos-shift", "0")
    weighted = (*opts, "--cos-shift", "-100", "--conf-weight")
    _run_mmap(db, qlist, pre, *weighted)
    _run_mmap(db, qlist, floor, *weighted, "--rescore3d")
    _run_mmap(db, qlist, blend, *weighted, "--rescore3d", "--conf-3d-blend")
    s_1d, s_aa = _hit_fields(pre, "q0", "t0")[0], _hit_fields(aa, "q0", "t0")[0]
    legacy, lddt, tm = _hit_fields(blend, "q0", "t0")
    assert 0.0 < s_1d < s_aa and 0.0 < math.sqrt(lddt * tm) < 0.9
    assert legacy == s_1d  # With g < 1 the legacy factor is exactly one only at rho = 0.
    assert _hit_fields(floor, "q0", "t0")[0] == s_aa


@needs_mmap
@pytest.mark.parametrize("prec", ["int8", "fp32"])
def test_all255_confidence_3d_is_byte_identical(tmp_path, prec):
    if not kernels.has_rescore3d("sw_fast_0p_mmap"):
        pytest.skip("kernel without --rescore3d")
    db, _ = _make_db(tmp_path, [np.full(19, 255), np.full(23, 255)])
    qlist = tmp_path / "q.txt"
    qlist.write_text("q0\nt0\n")
    stock, weighted = tmp_path / "stock.tsv", tmp_path / "weighted.tsv"
    opts = ("--isa", "avx2", "--rev", "--comp-bias", "--prec", prec, "--rescore3d")
    _run_mmap(db, qlist, stock, *opts)
    _run_mmap(db, qlist, weighted, *opts, "--conf-weight")
    assert _hit_fields(stock, "q0", "q0")[1] > 0
    assert stock.read_bytes() == weighted.read_bytes()


def _dequantized_rows(db, ents):
    D = DIM
    u8 = np.fromfile(str(db) + ".feat_u8", np.uint8).reshape(-1, D)
    rs = np.fromfile(str(db) + ".rscale_f32", np.float32)
    rows = (u8.astype(np.float32) - 90.0) * rs[:, None]
    out, o = [], 0
    for e in ents:
        out.append(rows[o:o + len(e.ca)])
        o += len(e.ca)
    return out


def _gotoh(u, gap_open=GAP_OPEN, gap_extend=GAP_EXTEND, reverse_rows=False):
    n, m = u.shape
    Hp = np.zeros(m + 1, dtype=np.float32)
    Hc = np.zeros(m + 1, dtype=np.float32)
    F = np.full(m + 1, -1e30, dtype=np.float32)
    best = np.float32(0.0)
    for ii in range(1, n + 1):
        Hc[0] = 0.0
        E = np.float32(-1e30)
        src = n - ii if reverse_rows else ii - 1
        for j in range(1, m + 1):
            E = max(E - gap_extend, Hc[j - 1] - gap_open)
            F[j] = max(F[j] - gap_extend, Hp[j] - gap_open)
            h = max(np.float32(0.0), Hp[j - 1] + u[src, j - 1], E, F[j])
            Hc[j] = h
            best = max(best, h)
        Hp, Hc = Hc, Hp
    return float(best)


@needs_mmap
def test_mixed_confidence_reverse_pass_matches_explicit_python_reference(tmp_path):
    qconf = np.array([0, 32, 64, 96] + [255] * 15, dtype=np.uint8)  # disordered N-terminal tail
    tconf = np.array([255, 200, 128, 64, 0] + [180] * 18, dtype=np.uint8)
    db, ents = _make_db(tmp_path, [qconf, tconf])
    qlist = tmp_path / "q.txt"
    qlist.write_text("q0\n")
    pre = tmp_path / "pre.tsv"
    _run_mmap(db, qlist, tmp_path / "out.tsv", "--isa", "avx2", "--conf-weight", "--prec", "fp32",
              "--rev", "--dump-pre3d", pre)
    rows = [ln.split("\t") for ln in pre.read_text().splitlines() if ln.startswith("q0\tt0\t")]
    assert rows
    fwd_kernel = float(rows[0][4])
    s1d = float(rows[0][5])
    rev_kernel = fwd_kernel - s1d

    qrows, trows = _dequantized_rows(db, ents)
    qp = qconf.astype(np.float32) / 255.0
    tp = tconf.astype(np.float32) / 255.0
    aa_q = [B62_ORDER.index(c) for c in ents[0].seq]
    aa_t = [B62_ORDER.index(c) for c in ents[1].seq]
    u = np.empty((len(qrows), len(trows)), dtype=np.float32)
    for i in range(len(qrows)):
        for j in range(len(trows)):
            dot = float(np.sum(qrows[i] * trows[j], dtype=np.float32))
            aa = AA_WEIGHT * B62[B62_ORDER[aa_q[i]]][aa_t[j]]
            u[i, j] = qp[i] * tp[j] * (COS_SCALE * dot + COS_SHIFT) + aa
    assert fwd_kernel == pytest.approx(_gotoh(u), rel=2e-4, abs=2e-3)
    assert rev_kernel == pytest.approx(_gotoh(u, reverse_rows=True), rel=2e-4, abs=2e-3)

    # Explicit reversal reverses confidence with the query rows and gives the same reverse score.
    ur = u[::-1].copy()
    assert rev_kernel == pytest.approx(_gotoh(ur), rel=2e-4, abs=2e-3)


@needs_mmap
def test_conf_weight_warm_latency_smoke(tmp_path):
    mixed_q = np.linspace(0, 255, 19).round().astype(np.uint8)
    mixed_t = np.linspace(32, 255, 23).round().astype(np.uint8)
    db, _ = _make_db(tmp_path, [mixed_q, mixed_t], "mixed")
    db1, _ = _make_db(tmp_path, [np.full(19, 255, np.uint8), np.full(23, 255, np.uint8)], "one")
    qlist = tmp_path / "q.txt"
    qlist.write_text("q0\n")
    times = {}
    for label, use_db, extra in [
        ("off", db, ()), ("all255_on", db1, ("--conf-weight",)), ("mixed_on", db, ("--conf-weight",)),
    ]:
        # warm-up plus three measured runs of this small DB; this is a smoke benchmark, not a strict regression gate.
        _run_mmap(use_db, qlist, tmp_path / "warm.tsv", "--isa", "avx2", *extra)
        vals = []
        for k in range(3):
            t0 = time.perf_counter()
            _run_mmap(use_db, qlist, tmp_path / f"lat{k}.tsv", "--isa", "avx2", *extra)
            vals.append(time.perf_counter() - t0)
        times[label] = min(vals)
    print("conf-weight warm latency seconds:", json.dumps(times, sort_keys=True))
    assert times["all255_on"] < times["mixed_on"] * 2.0
