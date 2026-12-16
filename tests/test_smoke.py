"""Minimal end-to-end smoke test. Needs the kernels built into ./bin (or $ZEROP_BIN)."""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import zerop
from zerop import constants as K
from zerop import kernels
from zerop.calibrate import SVA_TABLES, SVALookup, fnr_crc_threshold, ltt_fdr_threshold, venn_abers, venn_abers_point
from zerop.features import featurize, polymer_null_moments, virtual_centers
from zerop.io import write_coords_bin, write_feat_bin
from zerop.pool import domain_vector
from zerop.search import align_pairs, createdb, featurize_files, search
from zerop.structure import is_cif_path, is_gzip_path, read_structure, structure_stem

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).resolve().parent / "data"
PDBS = sorted(DATA.glob("*.ent"))
FAMILY = {"d1abaa_": "c.47.1.1", "d1egra_": "c.47.1.1", "d1fo5a_": "c.47.1.1",
          "d1afia_": "d.58.17.1", "d1cpza_": "d.58.17.1"}


def _have_kernels():
    try:
        for k in kernels.KERNELS:
            kernels.find_kernel(k)
        return True
    except kernels.KernelNotFound:
        return False


needs_kernels = pytest.mark.skipif(not _have_kernels(), reason="C++ kernels not built")


# ---------------------------------------------------------------------------
def test_constants_match_paper():
    assert (K.COS_SCALE, K.COS_SHIFT, K.GAP_OPEN, K.GAP_EXTEND, K.CSLS, K.AA_WEIGHT) == (55.0, -20.0, 21.0, 2.1, 0.0, 1.4)
    assert (K.DIM, K.TIER0_DIM, K.TIER0_SEED) == (55, 512, 77)
    f = K.PRIMARY_SEARCH_FLAGS
    for flag in ("--rev", "--comp-bias", "--rescore3d"):
        assert flag in f
    assert f[f.index("--csls") + 1] == "0.0"
    assert "--rescore3d" not in K.SEQ_ONLY_SEARCH_FLAGS


def test_polymer_null_moments_closed_form():
    mu, sd = polymer_null_moments(100)
    assert mu[0] == pytest.approx(1 / 3) and sd[0] == pytest.approx(0.5 / np.sqrt(3))
    assert sd[8] == pytest.approx(np.sqrt(2) / 3)
    assert 3.8 < mu[4] < 20.0
    # independent of anything but L
    assert np.array_equal(polymer_null_moments(100)[1], sd)


def test_features_reproduce_paper_rows():
    ref = np.load(DATA / "paper_reference_rows.npz")
    for p in PDBS:
        b = read_structure(p)
        X = featurize(b.bb, b.seg)
        assert X.shape == (len(b), 55) and X.dtype == np.float32
        nrm = np.linalg.norm(X, axis=1)          # chain termini / breaks have no frame -> zero rows
        assert np.all((np.abs(nrm - 1) < 1e-5) | (nrm == 0)) and (nrm > 0).mean() > 0.9
        assert np.max(np.abs(X - ref[f"feat_{b.name}"])) < 1e-6
        v = domain_vector(X, b.seg)
        np.testing.assert_allclose(v, ref[f"vec_{b.name}"], atol=1e-5)


@pytest.mark.parametrize("src", PDBS, ids=lambda path: path.stem)
def test_ca_only_matches_full_backbone(tmp_path, src):
    b_full = read_structure(src)
    # Write a CA-only copy of the same PDB and parse it through read_structure
    ca_pdb = tmp_path / "ca_only.pdb"
    with open(src) as fi, open(ca_pdb, "w") as fo:
        for ln in fi:
            if ln.startswith("ATOM  ") and ln[12:16].strip() == "CA":
                fo.write(ln)
        fo.write("END\n")
    b_ca = read_structure(ca_pdb)
    assert b_ca.bb.shape == b_full.bb.shape == (len(b_full), 3, 3)
    assert np.isnan(b_ca.bb[:, (0, 2)]).all()
    np.testing.assert_array_equal(b_ca.ca, b_full.ca)
    np.testing.assert_array_equal(b_ca.seg, b_full.seg)
    X_full = featurize(b_full.bb, b_full.seg)
    X_ca = featurize(b_ca.bb, b_ca.seg)
    assert np.max(np.abs(X_full - X_ca)) == 0.0
    np.testing.assert_array_equal(X_full.view(np.uint32), X_ca.view(np.uint32))

    # Collinear N/CA/C also leave both the descriptor and its valid rows intact.
    bb_collinear = b_full.bb.copy()
    bb_collinear[:, 0] = b_full.ca - [1, 0, 0]
    bb_collinear[:, 2] = b_full.ca + [1, 0, 0]
    np.testing.assert_array_equal(featurize(bb_collinear, b_full.seg).view(np.uint32), X_ca.view(np.uint32))


def test_virtual_centers_reflect_only_inside_segments():
    ca = np.array([[0, 0, 0], [3, 1, 0], [6, 0, 0], [20, 0, 0], [23, 0, 0], [np.nan, 0, 0]])
    bb = np.full((len(ca), 3, 3), np.nan)
    bb[:, 1] = ca
    expected = ca.copy()
    expected[1] = [3, 2, 0]
    np.testing.assert_array_equal(virtual_centers(bb, [1, 1, 1, 2, 2, 2]), expected)


@pytest.mark.parametrize("suffix", ["pdb", "cif"])
def test_ca_only_parser_segments(tmp_path, suffix):
    pdb = tmp_path / "trace.pdb"
    pdb.write_text("".join(
        f"ATOM  {i:5d}  CA  ALA {chain}{i:4d}    {x:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00  0.00           C\n"
        for i, (chain, x) in enumerate([("A", 0), ("A", 4), ("A", 9), ("A", 13), ("B", 17)], 1)
    ) + "END\n")
    path = pdb
    if suffix == "cif":
        gemmi = pytest.importorskip("gemmi")
        path = pdb.with_suffix(".cif")
        gemmi.read_structure(str(pdb)).make_mmcif_document().write_file(str(path))
    b = read_structure(path)
    assert b.bb.shape == (5, 3, 3)
    assert np.isnan(b.bb[:, (0, 2)]).all()
    np.testing.assert_array_equal(b.seg, [1, 1, 2, 2, 3])


def test_venn_abers_grid_matches_exact():
    rng = np.random.default_rng(0)
    x = rng.normal(size=400)
    y = (x + rng.normal(scale=1.0, size=400) > 0).astype(float)
    xt = np.quantile(x, [0.1, 0.5, 0.9])
    lo, hi, p = venn_abers(x, y, xt, n_grid=len(x))
    for i, x0 in enumerate(xt):
        p0, p1 = venn_abers_point(x, y, float(x0))
        assert p0 <= p1 + 1e-12
        assert lo[i] == pytest.approx(p0, abs=1e-9) and hi[i] == pytest.approx(p1, abs=1e-9)
    assert np.all(np.diff(p) >= -1e-12)


def test_ltt_fdr_and_crc_edge_cases():
    rng = np.random.default_rng(7)
    # Infeasible all-FP calibration must return lhat=+inf, certified=False (never sims.min())
    sims = rng.uniform(0.0, 10.0, size=(50, 20))
    labels = np.zeros((50, 20), dtype=bool)
    r = ltt_fdr_threshold(sims, labels, alpha=0.001, delta=0.1)
    assert not r["certified"] and r["lhat"] == float("inf") and r["cal_risk"] == 0.0
    # +inf score in sims must not inflate discoveries
    sims_inf = sims.copy()
    sims_inf[:, 0] = np.inf
    r_inf = ltt_fdr_threshold(sims_inf, labels, alpha=0.001, delta=0.1)
    assert not r_inf["certified"] and r_inf["lhat"] == float("inf")
    # Feasible easy case
    sims_ok = rng.normal(size=(80, 20))
    sims_ok[:, :3] += 8.0
    labels_ok = np.zeros((80, 20), dtype=bool)
    labels_ok[:, :3] = True
    r_ok = ltt_fdr_threshold(sims_ok, labels_ok, alpha=0.1, delta=0.5)
    assert r_ok["certified"] and np.isfinite(r_ok["lhat"]) and r_ok["cal_risk"] <= 0.1
    # CRC must count -inf positives as unavoidable misses (clipped_mask drops non-finite scores)
    S_crc = np.full((10, 5), -np.inf)
    S_crc[:, 1:] = 1.0
    pos_crc = [np.array([0])] * 10
    rc = fnr_crc_threshold(S_crc, pos_crc, 0.2, k_min=2, k_max=5)
    assert not rc["certified"] and rc["calibration_fnr"] == pytest.approx(1.0)


def test_structure_suffix_handling():
    assert structure_stem("1abc.v1.pdb") == "1abc.v1"
    assert structure_stem("1abc.v2.PDB.GZ") == "1abc.v2"
    assert structure_stem("sample.cif.v1.pdb") == "sample.cif.v1"
    assert structure_stem("x.mmcif.gz") == "x"
    assert not is_cif_path("sample.cif.v1.pdb")
    assert is_cif_path("x.MMCIF.GZ")
    assert is_gzip_path("1abc.PDB.GZ")


def test_crc_threshold_toy():
    rng = np.random.default_rng(1)
    S = rng.normal(size=(50, 300))
    pos = [np.array([0, 1, 2])] * 50
    S[:, :3] += 3.0
    r = fnr_crc_threshold(S, pos, 0.2, k_min=2, k_max=200)
    assert r["certified"] and r["crc_upper"] <= 0.2


@pytest.mark.parametrize("table", SVA_TABLES)
def test_sva_lookup_monotone(table):
    lut = SVALookup(table)
    assert np.all(np.diff(lut.grid) > 0)
    out = lut.predict(lut.grid)
    for k in ("fam_p", "sfam_p", "fold_p"):
        assert np.all(np.diff(out[k]) >= -1e-12)
    assert np.all(out["fold_p"] >= out["sfam_p"]) and np.all(out["sfam_p"] >= out["fam_p"])


# ---------------------------------------------------------------------------
@needs_kernels
@pytest.mark.parametrize("name", ["sw_fast_0p_mmap", "sw_fast_0p"])
def test_kernel_self_test(name):
    r = kernels.run(name, ["--self-test"])
    assert "SELF_TEST_OK" in (r.stdout + r.stderr)


@needs_kernels
def test_end_to_end_search(tmp_path):
    import copy
    ents = featurize_files(PDBS, workers=1)
    db = createdb(ents, tmp_path / "db")

    # 1) same names in query and target: the engine skips the self entry (benchmark convention),
    #    so the top hit must be a same-family homolog.
    hits = search(db, db, tmp_path / "hits.tsv", topk=5, threads=2)
    by_q = {}
    for h in hits:
        by_q.setdefault(h.query, []).append(h)
    assert set(by_q) == set(FAMILY)
    for q, hs in by_q.items():
        hs.sort(key=lambda h: -h.score)
        assert all(h.target != q for h in hs)
        assert FAMILY[hs[0].target] == FAMILY[q], f"top hit of {q}: {[(h.target, h.score) for h in hs]}"
        assert hs[0].score > 0

    # 2) renamed queries: each structure must find itself first.
    qents = [copy.copy(e) for e in ents]
    for e in qents:
        e.name = "q_" + e.name
    qdb = createdb(qents, tmp_path / "qdb")
    best = {}
    for h in search(qdb, db, None, topk=5, threads=2):
        if h.query not in best or h.score > best[h.query].score:
            best[h.query] = h
    assert {q: h.target for q, h in best.items()} == {"q_" + n: n for n in FAMILY}


@needs_kernels
def test_pairwise_kernels(tmp_path):
    ents = featurize_files(PDBS, workers=1)
    cb, fb = tmp_path / "c.bin", tmp_path / "f.bin"
    write_coords_bin(cb, ents)
    write_feat_bin(fb, ents)
    pairs = [("d1abaa_", "d1egra_"), ("d1abaa_", "d1afia_")]
    h = {(x.query, x.target): x.score for x in align_pairs(cb, fb, pairs, rescore3d=False)}
    assert h[pairs[0]] > h[pairs[1]]
    from zerop.complexes import multidomain_pairs
    h2 = multidomain_pairs(cb, fb, pairs, rescore3d=False)
    assert len(h2) == 2


@needs_kernels
def test_multimer(tmp_path):
    pytest.importorskip("scipy")
    from zerop.complexes import chain_entries, multimer_scores
    # synthetic 2-chain complexes: (glutaredoxin, HMA) vs (glutaredoxin homolog, HMA homolog)
    def make(path, a, b):
        lines = []
        for ch, src in (("A", a), ("B", b)):
            for ln in open(DATA / f"{src}.ent"):
                if ln.startswith("ATOM  "):
                    lines.append(ln[:21] + ch + ln[22:])
            lines.append("TER\n")
        path.write_text("".join(lines) + "END\n")
    make(tmp_path / "cx1.pdb", "d1abaa_", "d1afia_")
    make(tmp_path / "cx2.pdb", "d1cpza_", "d1egra_")     # chains swapped on purpose
    make(tmp_path / "cx3.pdb", "d1cpza_", "d1cpza_")    # HMA homodimer: only one chain can match well
    cx = {p.stem: chain_entries(p) for p in sorted(tmp_path.glob("cx*.pdb"))}
    res = multimer_scores(cx, [("cx1", "cx2"), ("cx1", "cx3")], rescore3d=False)
    m = {(a, b) for a, b, _ in res[("cx1", "cx2")]["matches"]}
    assert m == {("cx1_A", "cx2_B"), ("cx1_B", "cx2_A")}
    assert res[("cx1", "cx2")]["score"] > res[("cx1", "cx3")]["score"]


def test_faiss_index():
    pytest.importorskip("faiss")
    from zerop.index import build_index, query
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(600, 512)).astype(np.float32)
    for kind in ("flat", "ivf"):
        idx = build_index(Z, kind, nlist=16, nprobe=16)
        D, I = query(idx, Z[:10], k=3)
        assert list(I[:, 0]) == list(range(10))


@needs_kernels
def test_has_tmalign_and_kernel_validation(tmp_path):
    # All 5 SW kernels must report consistent TM-align status; cplx_lddt_rescore is always False and creates no files
    before = set(tmp_path.iterdir())
    sw_vals = {k: kernels.has_tmalign(k) for k in ("sw_fast_0p_mmap", "sw_fast_0p", "sw_gotoh_t548_aln",
                                                   "sw_gotoh_mm_aln", "sw_gotoh_iter2")}
    assert len(set(sw_vals.values())) == 1, sw_vals
    assert kernels.has_tmalign("cplx_lddt_rescore") is False
    assert set(tmp_path.iterdir()) == before
    # Missing input files must exit non-zero (not silent 0)
    for k in ("sw_gotoh_t548_aln", "sw_gotoh_mm_aln", "sw_gotoh_iter2"):
        r = kernels.run(k, ["/nonexistent", "/nonexistent", "/nonexistent", "55"], check=False)
        assert r.returncode != 0
    r_cplx = kernels.run("cplx_lddt_rescore",
                         ["/nonexistent", "/nonexistent", "/nonexistent", "/nonexistent", tmp_path / "out.tsv"],
                         check=False)
    assert r_cplx.returncode != 0 and not (tmp_path / "out.tsv").exists()
    # D > 64 must be rejected cleanly by sw_fast_0p_mmap createdb
    r_dim = kernels.run("sw_fast_0p_mmap",
                        ["createdb", "/nonexistent", "/nonexistent", "/nonexistent", tmp_path / "db", "--dim", "80"],
                        check=False)
    assert r_dim.returncode != 0


@needs_kernels
def test_cli_workflows(tmp_path):
    # Dotted filenames must keep distinct stems across featurize, createdb (no .src.* leftovers), search, multimer
    p1 = tmp_path / "prot.v1.pdb"
    p2 = tmp_path / "prot.v2.pdb"
    p1.write_text((DATA / "d1abaa_.ent").read_text())
    p2.write_text((DATA / "d1egra_.ent").read_text())
    r_f = subprocess.run([sys.executable, "-m", "zerop.cli", "featurize", str(p1), str(p2), "-o", str(tmp_path / "f")],
                         capture_output=True, text=True, check=True)
    assert '"n": 2' in r_f.stdout
    subprocess.run([sys.executable, "-m", "zerop.cli", "createdb", str(tmp_path / "f"), "-o", str(tmp_path / "db")],
                   capture_output=True, text=True, check=True)
    assert not list(tmp_path.glob("db.src.*"))
    out_tsv = tmp_path / "hits.tsv"
    subprocess.run([sys.executable, "-m", "zerop.cli", "search", str(tmp_path / "db"), str(tmp_path / "db"),
                    "-o", str(out_tsv), "--topk", "5", "--threads", "2"],
                   capture_output=True, text=True, check=True)
    lines = [ln for ln in out_tsv.read_text().splitlines() if ln.strip()]
    assert len(lines) == 2 and lines[0].startswith("prot.v1\tprot.v2\t")
    # Calibrate accepts header row with --force (or native 5-col output) and rejects malformed rows
    hdr_tsv = tmp_path / "hdr.tsv"
    hdr_tsv.write_text("query\ttarget\tscore\tlddt\ttm\nprot.v1\tprot.v2\t500.0\t0.5\t0.6\n")
    cal_tsv = tmp_path / "cal.tsv"
    subprocess.run([sys.executable, "-m", "zerop.cli", "calibrate", str(hdr_tsv), "-o", str(cal_tsv)],
                   capture_output=True, text=True, check=True)
    assert len(cal_tsv.read_text().splitlines()) == 2
    # Multimer handles dotted filenames and same-stem paths in different dirs without silent drop
    import importlib.util
    if importlib.util.find_spec("scipy") is not None:
        r_mm = subprocess.run([sys.executable, "-m", "zerop.cli", "multimer", str(p1), str(p2), "--rescore3d", "off"],
                              capture_output=True, text=True, check=True)
        assert r_mm.stdout.strip().startswith("prot.v1\tprot.v2\t")
    # Calibrate rejects NaN scores and non-numeric LDDT/TM fields unless --force
    bad_nan = tmp_path / "nan.tsv"
    bad_nan.write_text("prot.v1\tprot.v2\tnan\t0.5\t0.6\n")
    assert subprocess.run([sys.executable, "-m", "zerop.cli", "calibrate", str(bad_nan), "-o", str(tmp_path / "c1.tsv")],
                          capture_output=True, text=True).returncode != 0
    bad_3d = tmp_path / "bad3d.tsv"
    bad_3d.write_text("prot.v1\tprot.v2\t500.0\t\tnotnum\n")
    assert subprocess.run([sys.executable, "-m", "zerop.cli", "calibrate", str(bad_3d), "-o", str(tmp_path / "c2.tsv")],
                          capture_output=True, text=True).returncode != 0
    # Search -o /dev/stdout streams hits to stdout
    r_out = subprocess.run([sys.executable, "-m", "zerop.cli", "search", str(tmp_path / "db"), str(tmp_path / "db"),
                            "-o", "/dev/stdout", "--topk", "5", "--threads", "2"],
                           capture_output=True, text=True, check=True)
    assert r_out.stdout.splitlines()[0].startswith("prot.v1\tprot.v2\t")
    # Search parser no longer exposes unused --workers
    r_sh = subprocess.run([sys.executable, "-m", "zerop.cli", "search", "--help"], capture_output=True, text=True, check=True)
    assert "--workers" not in r_sh.stdout


def test_cli_info():
    r = subprocess.run([sys.executable, "-m", "zerop.cli", "info"], capture_output=True, text=True, check=True)
    assert '"COS_SCALE": 55.0' in r.stdout


@pytest.mark.parametrize("table", ["cath_aa14", "cath_aa00"])
def test_cli_calibrate_cath_headers(tmp_path, table):
    hits = tmp_path / "hits.tsv"
    hits.write_text("q1\tt1\t500.0\t0.6\t0.7\n")
    out = tmp_path / "cal_cath.tsv"
    subprocess.run([sys.executable, "-m", "zerop.cli", "calibrate", str(hits), "-o", str(out), "--table", table],
                   capture_output=True, text=True, check=True)
    hdr = out.read_text().splitlines()[0].split("\t")
    assert hdr[:6] == ["query", "target", "score", "s35_p", "hom_p", "top_p"], hdr
    assert hdr[6:] == ["s35_p_low", "s35_p_high", "hom_p_low", "hom_p_high", "top_p_low", "top_p_high"], hdr


def test_webapp_helpers(tmp_path, monkeypatch):
    import importlib.util
    if importlib.util.find_spec("fastapi") is None or importlib.util.find_spec("httpx") is None:
        return
    import gzip
    import hashlib
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from fastapi.testclient import TestClient
    from webapp.server import _decode_upload, create_app
    from webapp.engine import FastZeroPEngine, MmapGallery

    ent_files = sorted(DATA.glob("*.ent"))[:2]
    raw_pdb = ent_files[0].read_bytes()
    gz_pdb = gzip.compress(raw_pdb)
    txt, fname = _decode_upload(gz_pdb, "test_dom.pdb.gz")
    assert fname == "test_dom.pdb"
    assert "ATOM  " in txt

    # Build a tiny 2-domain mmap DB using the real sw_fast_0p_mmap binary
    ents = zerop.search.featurize_files(ent_files)
    db_prefix = zerop.search.createdb(ents, tmp_path / "mini_db")
    db_spec = [{"id": "mini", "label": "Mini", "kind": "scope", "prefix": str(db_prefix), "sva_table": "scope_aa14", "default": True}]
    real_bin = zerop.kernels.find_kernel("sw_fast_0p_mmap")

    # Wrapper scripts simulating both MIT (--has-tmalign -> 0) and TM-align (--has-tmalign -> 1) builds
    wrap0 = tmp_path / "wrap_notm.sh"
    wrap0.write_text(f"#!/bin/sh\nif [ \"$1\" = \"--has-tmalign\" ]; then echo 0; exit 0; fi\nexec {real_bin} \"$@\"\n")
    wrap0.chmod(0o755)

    wrap1 = tmp_path / "wrap_tm.sh"
    wrap1.write_text(f"#!/bin/sh\nif [ \"$1\" = \"--has-tmalign\" ]; then echo 1; exit 0; fi\nexec {real_bin} \"$@\"\n")
    wrap1.chmod(0o755)

    # 1. Real FastZeroPEngine + FastAPI TestClient on MIT (has_tmalign=0) build:
    #    /api/info reports has_tmalign=False; POST /api/search with mode=3d runs the pure-MIT
    #    --rescore3d score (TM_ms x lrLDDT) and serves the MIT SVA probabilities.
    eng0 = FastZeroPEngine(db_spec, wrap0, threads=2, vec3d=False, tm_fast1=False)
    assert eng0.has_tmalign is False
    assert eng0.has_rescore3d is True
    assert eng0.rescore3d_flag == "--rescore3d"
    app0 = create_app(eng0, ROOT / "webapp" / "static")
    client0 = TestClient(app0)
    info0 = client0.get("/api/info").json()
    assert info0["has_tmalign"] is False
    assert info0["has_rescore3d"] is True
    assert info0["databases"][0]["has_sva"] is True
    assert eng0.sva_for(eng0.get_gallery("mini")) is eng0.get_gallery("mini").sva
    assert eng0.get_gallery("mini").sva.table == "scope_aa14"
    resp0 = client0.post(
        "/api/search",
        files={"file": ("q.pdb.gz", gz_pdb, "application/gzip")},
        data={"db": "mini", "mode": "3d", "top": "2", "exclude_self": "false"},
    )
    assert resp0.status_code == 200, resp0.text
    body0 = resp0.json()
    assert body0["mode"] == "3d"
    assert body0["scoring_profile"]["sva_applied"] is True
    assert body0["hits"] and all(0.0 <= h["p_fam"] <= h["p_sfam"] <= h["p_fold"] <= 1.0 for h in body0["hits"])
    # The served probability is the MIT table applied to the MIT score.
    mit_lut = SVALookup("scope_aa14")
    for h in body0["hits"]:
        assert abs(h["p_fold"] - float(mit_lut.predict([h["score"]])["fold_p"][0])) <= 2e-3  # score shown to 0.01
    # 1D mode never carries probabilities.
    resp0_1d = client0.post(
        "/api/search",
        files={"file": ("q.pdb.gz", gz_pdb, "application/gzip")},
        data={"db": "mini", "mode": "1d", "top": "2", "exclude_self": "false"},
    )
    assert resp0_1d.status_code == 200 and resp0_1d.json()["scoring_profile"]["sva_applied"] is False
    # MIT --vec3d stays calibrated (max |dp| < 0.005 vs scalar); --tm-fast1 does not change the MIT score.
    eng0v = FastZeroPEngine(db_spec, wrap0, threads=2, vec3d=True, tm_fast1=True)
    assert eng0v.sva_for(eng0v.get_gallery("mini")) is eng0v.get_gallery("mini").sva

    # 2. Real FastZeroPEngine on TM-enabled (has_tmalign=1) wrapper + CORS preflight with token auth
    eng1 = FastZeroPEngine(db_spec, wrap1, threads=2, vec3d=False, tm_fast1=False)
    assert eng1.has_tmalign is True
    assert eng1.rescore3d_flag == "--rescore3d-legacy"
    # Legacy TM-align builds use the legacy tables, and only for the paper scalar 2-pass profile.
    g1 = eng1.get_gallery("mini")
    assert eng1.sva_for(g1) is g1.sva_legacy and g1.sva_legacy.table == "scope_aa14_legacy"
    for vec3d, tm_fast1 in ((True, False), (False, True)):
        assert FastZeroPEngine(db_spec, wrap1, threads=2, vec3d=vec3d, tm_fast1=tm_fast1).sva_for(g1) is None
    secret = "test-secret-token"
    monkeypatch.setenv("ZEROP_TOKEN_SHA256", hashlib.sha256(secret.encode()).hexdigest())
    monkeypatch.setenv("ZEROP_CORS_ORIGINS", "https://example.github.io")
    app1 = create_app(eng1, ROOT / "webapp" / "static")
    client1 = TestClient(app1)
    assert client1.get("/api/info").json()["has_tmalign"] is True

    # Allowed-origin OPTIONS preflight must succeed without token
    pre = client1.options(
        "/api/search",
        headers={"Origin": "https://example.github.io", "Access-Control-Request-Method": "POST",
                 "Access-Control-Request-Headers": "X-Access-Token"},
    )
    assert pre.status_code == 200, pre.text
    assert pre.headers.get("access-control-allow-origin") == "https://example.github.io"

    # Unauthenticated POST returns 401 WITH CORS header
    unauth = client1.post("/api/search", headers={"Origin": "https://example.github.io"}, data={"db": "mini"})
    assert unauth.status_code == 401
    assert unauth.headers.get("access-control-allow-origin") == "https://example.github.io"

    # Authenticated POST succeeds
    auth_ok = client1.post(
        "/api/chains",
        headers={"Origin": "https://example.github.io", "X-Access-Token": secret},
        files={"file": ("q.pdb.gz", gz_pdb, "application/gzip")},
    )
    assert auth_ok.status_code == 200, auth_ok.text
    assert auth_ok.headers.get("access-control-allow-origin") == "https://example.github.io"

    # Streaming multi-chunk oversized multipart body (separate ASGI receive events, no Content-Length):
    # chunk 1 opens a spooled UploadFile, chunk 2 exceeds MAX_BODY_SINGLE -> spool closes AND HTTP 413 + CORS!
    import asyncio
    import tempfile
    import webapp.server as ws_mod
    import starlette.formparsers as sf_mod
    monkeypatch.setattr(ws_mod, "MAX_BODY_SINGLE", 256)
    opened_spools = []
    real_spool = tempfile.SpooledTemporaryFile
    def _track_spool(*args, **kwargs):
        f = real_spool(*args, **kwargs)
        opened_spools.append(f)
        return f
    monkeypatch.setattr(tempfile, "SpooledTemporaryFile", _track_spool)
    if hasattr(sf_mod, "SpooledTemporaryFile"):
        monkeypatch.setattr(sf_mod, "SpooledTemporaryFile", _track_spool)

    boundary = "----zerop413test"
    part1 = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="big.pdb"\r\n'
        f"Content-Type: text/plain\r\n\r\n"
        + "ATOM  " + "X" * 74 + "\n"
    ).encode()
    part2 = (("ATOM  " + "Y" * 74 + "\n") * 10 + f"\r\n--{boundary}--\r\n").encode()
    assert len(part1) < 256 and len(part1) + len(part2) > 256

    async def _asgi_post(app, path, chunks, headers):
        sent = []
        recv_calls = 0
        idx = 0
        async def receive():
            nonlocal recv_calls, idx
            recv_calls += 1
            if idx < len(chunks):
                body = chunks[idx]
                idx += 1
                return {"type": "http.request", "body": body, "more_body": idx < len(chunks)}
            return {"type": "http.request", "body": b"", "more_body": False}
        async def send(msg):
            sent.append(msg)
        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": path,
            "raw_path": path.encode(),
            "query_string": b"",
            "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()],
            "client": ("127.0.0.1", 12345),
            "server": ("testserver", 80),
        }
        await app(scope, receive, send)
        start = next(m for m in sent if m["type"] == "http.response.start")
        hdrs = {k.decode().lower(): v.decode() for k, v in start.get("headers", [])}
        return start["status"], hdrs, recv_calls

    status_413, hdrs_413, recv_413 = asyncio.run(_asgi_post(
        app1,
        "/api/chains",
        [part1, part2],
        {
            "Origin": "https://example.github.io",
            "X-Access-Token": secret,
            "Content-Type": f"multipart/form-data; boundary={boundary}",
        },
    ))
    assert status_413 == 413, (status_413, hdrs_413)
    assert hdrs_413.get("access-control-allow-origin") == "https://example.github.io"
    assert recv_413 == 2
    assert len(opened_spools) >= 1 and all(f.closed for f in opened_spools)
    monkeypatch.undo()
    monkeypatch.setenv("ZEROP_TOKEN_SHA256", hashlib.sha256(secret.encode()).hexdigest())
    monkeypatch.setenv("ZEROP_CORS_ORIGINS", "https://example.github.io")

    # Saturated engine slots reject with 503 BEFORE any body reads or multipart form parsing
    class _BusySlots:
        def acquire(self, blocking=True, timeout=-1):
            return False
        def release(self):
            pass
    old_slots = eng1.slots
    eng1.slots = _BusySlots()
    try:
        status_503, hdrs_503, recv_503 = asyncio.run(_asgi_post(
            app1,
            "/api/search",
            [part1, part2],
            {
                "Origin": "https://example.github.io",
                "X-Access-Token": secret,
                "Content-Type": f"multipart/form-data; boundary={boundary}",
            },
        ))
        assert status_503 == 503, (status_503, hdrs_503)
        assert hdrs_503.get("access-control-allow-origin") == "https://example.github.io"
        assert recv_503 == 0, f"expected zero body reads on 503, got {recv_503}"
    finally:
        eng1.slots = old_slots

    # Verify SCOPe fallback PDB code extracts sid[1:5]
    g = object.__new__(MmapGallery)
    g.kind = "scope"
    g.meta_by_id = {}
    g.records = {"d1dlwa_": (0, 116)}
    assert g.get_meta("d1dlwa_")["pdb"] == "1dlw"
    g.kind = "cath"
    g.records = {"12asA00": (0, 327)}
    assert g.get_meta("12asA00")["pdb"] == "12as"


def test_no_hardcoded_paths():
    # Author/cluster paths, private repo names, internal host and cluster names, tilde shebangs.
    # Terms are split so this file never matches a plain-text grep for them.
    terms = [r"/(data|home)/r" + r"on\b", "/groups/dou" + "dna", "/global/scr" + "atch",
             "zerop" + "-dev", r"\be" + r"m1\b", r"\bsa" + r"vio\b", r"\blawren" + r"cium\b",
             r"\bbio" + r"tite\b", "ro" + "nb@", r"^#!\s*~", r"\." + r"lr[0-9]"]
    pat = re.compile("|".join(terms), re.M | re.I)
    bad = []
    # Scan all git-tracked files when in a git repo (catches .html, .js, .yml, etc. and skips ignored dirs)
    r = subprocess.run(["git", "-C", str(ROOT), "ls-files"], capture_output=True, text=True)
    if r.returncode == 0:
        files = [ROOT / line for line in r.stdout.splitlines() if line]
    else:
        files = [p for p in ROOT.rglob("*") if p.is_file()
                 and not any(part in {"build", "bin", ".git", ".venv"} or part.startswith("build_") for part in p.parts)]
    text_exts = {".py", ".cpp", ".h", ".cu", ".cuh", ".inc", ".txt", ".md", ".toml", ".cfg", ".sh", ".sbatch",
                 ".html", ".js", ".css", ".yml", ".yaml", ".json", ".csv", ""}
    for p in files:
        if p.is_file() and (p.suffix.lower() in text_exts or p.name in {"Dockerfile", "Caddyfile", "LICENSE"}):
            if pat.search(p.read_text(errors="replace")):
                bad.append(str(p.relative_to(ROOT)))
    assert not bad, bad


def test_version():
    assert zerop.__version__
    pyproject = (ROOT / "pyproject.toml").read_text()
    assert re.search(r'^version = "([^"]+)"', pyproject, re.M).group(1) == zerop.__version__
