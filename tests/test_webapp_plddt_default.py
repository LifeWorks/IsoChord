"""Tests for default pLDDT confidence weighting on predicted DBs and predicted queries."""
from __future__ import annotations

import base64
import subprocess
from pathlib import Path

import numpy as np
import pytest

from zerop import io as zio
from zerop.search import featurize_files
from webapp.engine import (
    FastZeroPEngine,
    RemoteDatabase,
    parse_chain_text,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).resolve().parent / "data"
PDBS = sorted(DATA.glob("*.ent"))
BINARY = ROOT / "bin" / "sw_fast_0p_mmap"
requires_binary = pytest.mark.skipif(not BINARY.is_file(), reason="sw_fast_0p_mmap not built")


def _rewrite_bfactors(pdb_text: str, values: list[float], *, header: str = "") -> str:
    """Replace per-residue B-factors in PDB text (one value per residue in order)."""
    out = [header] if header else []
    res_idx = -1
    last_key = None
    for line in pdb_text.splitlines():
        if line.startswith("ATOM  ") and len(line) >= 66:
            key = (line[21], line[22:27])
            if key != last_key:
                last_key = key
                res_idx += 1
            val = values[min(res_idx, len(values) - 1)]
            line = f"{line[:60]}{val:6.2f}{line[66:]}"
        out.append(line)
    return "\n".join(out) + "\n"


def test_parse_chain_text_plddt_detection_and_safety():
    raw = PDBS[0].read_text()
    base = parse_chain_text(raw, PDBS[0].name, None, "q", bfactor_is_plddt=False)
    L = len(base.seq)
    vals = [92.0 if i < L // 2 else 30.0 for i in range(L)]

    # 1. Experimental PDB must never interpret B-factors as pLDDT
    exp_text = _rewrite_bfactors(raw, vals, header="REMARK   2 RESOLUTION.    1.80 ANGSTROMS.")
    ch_exp = parse_chain_text(exp_text, "1abc.pdb", None, "q", bfactor_is_plddt=False)
    assert ch_exp.conf is None
    ch_exp_auto = parse_chain_text(exp_text, "1abc.pdb", None, "q")
    assert ch_exp_auto.conf is None

    # 2. Unknown header PDB stays unweighted when auto-detected
    unk_text = _rewrite_bfactors(raw, vals)
    ch_unk = parse_chain_text(unk_text, "upload.pdb", None, "q")
    assert ch_unk.conf is None

    # 3. AlphaFold DB fetch (bfactor_is_plddt=True) extracts exact 50..80 ramp bytes
    ch_af = parse_chain_text(unk_text, "AF-P12345.pdb", None, "q", bfactor_is_plddt=True)
    assert ch_af.conf is not None and ch_af.conf.shape == (L,) and ch_af.conf.dtype == np.uint8
    assert int(ch_af.conf[0]) == 255
    assert int(ch_af.conf[-1]) == 0

    # 4. Auto-detected predicted upload (HEADER ALPHAFOLD) extracts pLDDT
    pred_text = _rewrite_bfactors(raw, vals, header="HEADER    ALPHAFOLD MONOMER V2.0 PREDICTION")
    ch_pred = parse_chain_text(pred_text, "upload.pdb", None, "q")
    assert ch_pred.conf is not None
    np.testing.assert_array_equal(ch_pred.conf, ch_af.conf)

    # 5. [0, 1] ESMFold-style pLDDT auto-scales to [0, 100]
    vals01 = [v / 100.0 for v in vals]
    pred01_text = _rewrite_bfactors(raw, vals01, header="HEADER    ALPHAFOLD MONOMER")
    ch_pred01 = parse_chain_text(pred01_text, "esm.pdb", None, "q")
    assert ch_pred01.conf is not None
    np.testing.assert_array_equal(ch_pred01.conf, ch_af.conf)

    # 6. Zeroed CA-only PDB (e.g. ca_to_pdb fallback) never zeros out the chain
    zero_text = _rewrite_bfactors(raw, [0.0] * L)
    ch_zero = parse_chain_text(zero_text, "ca.pdb", None, "q", bfactor_is_plddt=True)
    assert ch_zero.conf is None


def test_cache_keys_distinguish_plddt_conf():
    raw = PDBS[0].read_text()
    ch_unw = parse_chain_text(raw, PDBS[0].name, None, "q", bfactor_is_plddt=False)
    L = len(ch_unw.seq)
    vals = [95.0 if i < L // 2 else 25.0 for i in range(L)]
    ch_w = parse_chain_text(_rewrite_bfactors(raw, vals), "af.pdb", None, "q", bfactor_is_plddt=True)
    assert ch_unw.conf is None and ch_w.conf is not None
    assert FastZeroPEngine.query_sha256(ch_unw) != FastZeroPEngine.query_sha256(ch_w)

    rdb = RemoteDatabase(dict(id="afdb", label="AFDB", kind="afdb", remote_url="https://example.test"))
    assert rdb.search_cache_key(ch_unw, 1000, None, "3d") != rdb.search_cache_key(ch_w, 1000, None, "3d")


@requires_binary
def test_local_engine_applies_conf_weight_only_for_predicted_queries(tmp_path):
    entries = featurize_files(PDBS[:4])
    raw = tmp_path / "mini_raw"
    db = tmp_path / "mini_db"
    paths = zio.write_set(raw, entries, require_tier0=True)
    r = subprocess.run(
        [str(BINARY), "createdb", str(paths["coords"]), str(paths["feat"]), str(paths["tier0"]), str(db)],
        capture_output=True, text=True, check=True,
    )
    assert r.returncode == 0

    eng = FastZeroPEngine(
        [dict(id="mini", label="Mini", kind="scope", prefix=str(db), default=True)],
        str(BINARY), threads=2,
    )
    raw_pdb = PDBS[0].read_text()
    ch_exp = parse_chain_text(raw_pdb, PDBS[0].name, None, "q", bfactor_is_plddt=False)
    L = len(ch_exp.seq)
    vals = [95.0 if i < L // 2 else 20.0 for i in range(L)]
    ch_pred = parse_chain_text(_rewrite_bfactors(raw_pdb, vals), "af.pdb", None, "q", bfactor_is_plddt=True)

    res_exp = eng.search(ch_exp, "mini", mode="3d", cache=False)
    res_pred = eng.search(ch_pred, "mini", mode="3d", cache=False)
    assert res_exp["scoring_profile"]["conf_weight"] is False
    assert res_pred["scoring_profile"]["conf_weight"] is True
    assert res_pred["hits"][0]["score"] < res_exp["hits"][0]["score"]

    aln_exp = eng.align(ch_exp, ch_exp, mode="3d")
    aln_pred = eng.align(ch_pred, ch_exp, mode="3d")
    assert aln_exp["scoring_profile"]["conf_weight"] is False
    assert aln_pred["scoring_profile"]["conf_weight"] is True
    assert aln_pred["score"] < aln_exp["score"]


@requires_binary
def test_cands_tsv_external_qdb_with_conf_weight_and_rescore3d(tmp_path):
    entries = featurize_files(PDBS[:4])
    # Give targets non-unit confidence (half folded, half disordered)
    t_entries = []
    for e in entries:
        L = len(e.ca)
        c = np.array([255 if i < L // 2 else 0 for i in range(L)], dtype=np.uint8)
        t_entries.append(zio.Entry(name=e.name, ca=e.ca, seq=e.seq, feat=e.feat, seg=e.seg, vec=None, conf=c))
    t_paths = zio.write_set(tmp_path / "t_raw", t_entries, require_tier0=False)
    tdb = tmp_path / "t_db"
    subprocess.run(
        [str(BINARY), "createdb", str(t_paths["coords"]), str(t_paths["feat"]), "none", str(tdb),
         "--no-tier0", "--conf-u8", str(t_paths["conf"])],
        check=True, capture_output=True, text=True,
    )
    # Remove .feat_u8/.rscale_f32 to force compact on-the-fly 55D featurization from .ca
    (tmp_path / "t_db.feat_u8").unlink()
    (tmp_path / "t_db.rscale_f32").unlink()

    q_entry = zio.Entry(
        name="__query0__", ca=entries[0].ca, seq=entries[0].seq, feat=entries[0].feat, seg=entries[0].seg, vec=None,
    )
    q_paths = zio.write_set(tmp_path / "q_raw", [q_entry], require_tier0=False)
    qdb = tmp_path / "q_db"
    subprocess.run(
        [str(BINARY), "createdb", str(q_paths["coords"]), str(q_paths["feat"]), "none", str(qdb), "--no-tier0"],
        check=True, capture_output=True, text=True,
    )

    pairs = tmp_path / "pairs.tsv"
    pairs.write_text("".join(f"__query0__\t{e.name}\n" for e in t_entries))
    hits_cands = tmp_path / "hits_cands.tsv"
    aln_cands = tmp_path / "aln_cands.tsv"
    subprocess.run(
        [str(BINARY), "search", str(qdb), str(tdb), str(hits_cands),
         "--prec", "int8", "--aa-weight", "1.4", "--rev", "--comp-bias",
         "--conf-weight", "--rescore3d",
         "--cands-tsv", str(pairs), "--topk", "4", "--max-out", "4",
         "--dump-aln", str(aln_cands), "--dump-top", "4", "--no-exclude-self", "--threads", "2"],
        check=True, capture_output=True, text=True,
    )

    hits_full = tmp_path / "hits_full.tsv"
    aln_full = tmp_path / "aln_full.tsv"
    subprocess.run(
        [str(BINARY), "search", str(qdb), str(tdb), str(hits_full),
         "--prec", "int8", "--aa-weight", "1.4", "--rev", "--comp-bias",
         "--conf-weight", "--rescore3d",
         "--topk", "4", "--max-out", "4",
         "--dump-aln", str(aln_full), "--dump-top", "4", "--no-exclude-self", "--threads", "2"],
        check=True, capture_output=True, text=True,
    )

    assert hits_cands.read_text() == hits_full.read_text()
    assert aln_cands.read_text() == aln_full.read_text()
    assert len(hits_cands.read_text().splitlines()) == 4


# --------------------------------------------------------------------------- regression tests (audit)
def _atoms_only(pdb_text: str) -> str:
    """Strip every header record, as many tools do when they rewrite a model."""
    keep = ("ATOM  ", "HETATM", "TER", "END", "MODEL", "ENDMDL")
    return "\n".join(ln for ln in pdb_text.splitlines() if ln.startswith(keep)) + "\n"


def _plddt_vals(L: int) -> list[float]:
    return [93.0 if i < L // 2 else 41.0 for i in range(L)]


def test_upload_filename_plddt_detection():
    """Uploads keep their filename for detection; experimental/unknown files never read B as pLDDT."""
    from webapp.engine import _structure_temp_name

    raw = PDBS[0].read_text()
    L = len(parse_chain_text(raw, PDBS[0].name, None, "q", bfactor_is_plddt=False).seq)
    headerless = _atoms_only(_rewrite_bfactors(raw, _plddt_vals(L)))
    ref = parse_chain_text(headerless, "x.pdb", None, "q", bfactor_is_plddt=True).conf
    assert ref is not None

    # AlphaFold DB filename (headers stripped) and ColabFold / ESMFold output names are detected
    for fname in ("AF-P12345-F1-model_v4.pdb", "af-p12345-f1-model_v4.pdb", "AF-P12345-F1-model_v4.pdb.gz",
                  "../../etc/AF-P12345-F1-model_v4.pdb", "AF-Q8 WZ42 (copy).pdb",
                  "job_unrelaxed_rank_001_alphafold2_ptm_model_1_seed_000.pdb", "esmfold_prediction.pdb",
                  "AF-P12345-F1-model_v4"):
        ch = parse_chain_text(headerless, fname, None, "q")
        assert ch.conf is not None, fname
        np.testing.assert_array_equal(ch.conf, ref)

    # Same text under a neutral name stays unweighted (no prediction metadata)
    for fname in ("upload.pdb", "query.pdb", "", "model.ent", "my_structure.txt"):
        assert parse_chain_text(headerless, fname, None, "q").conf is None, fname

    # Experimental metadata always wins over an AlphaFold-style filename
    for header in ("REMARK   2 RESOLUTION.    1.80 ANGSTROMS.", "EXPDTA    X-RAY DIFFRACTION",
                   "EXPDTA    SOLUTION NMR", "EXPDTA    ELECTRON MICROSCOPY"):
        exp_text = header + "\n" + headerless
        assert parse_chain_text(exp_text, "AF-P12345-F1-model_v4.pdb", None, "q").conf is None, header
        assert parse_chain_text(exp_text, "x_unrelaxed_rank_001_alphafold2.pdb", None, "q").conf is None, header

    # Crystallographic B-factors above 100 can never be pLDDT, even with an AF- name
    hot = _atoms_only(_rewrite_bfactors(raw, [35.0 if i % 3 else 140.0 for i in range(L)]))
    assert parse_chain_text(hot, "AF-P12345-F1-model_v4.pdb", None, "q").conf is None
    assert parse_chain_text(hot, "x.pdb", None, "q", bfactor_is_plddt=True).conf is None
    neg = _atoms_only(_rewrite_bfactors(raw, [-5.0 if i == 0 else 90.0 for i in range(L)]))
    assert parse_chain_text(neg, "x.pdb", None, "q", bfactor_is_plddt=True).conf is None

    # Explicit flags override the filename in both directions
    assert parse_chain_text(headerless, "AF-P12345-F1-model_v4.pdb", None, "q", bfactor_is_plddt=False).conf is None
    assert parse_chain_text(headerless, "upload.pdb", None, "q", bfactor_is_plddt=True).conf is not None

    # The temp name is a sanitized basename: no directories, gzip suffix dropped, parser suffix kept
    assert _structure_temp_name("../../etc/AF-P1-F1-model_v4.pdb.gz") == "AF-P1-F1-model_v4.pdb"
    assert _structure_temp_name("") == "upload.pdb"
    assert _structure_temp_name("x.cif") == "x.cif"
    assert _structure_temp_name("C:\\Users\\me\\AF-P1.pdb") == "AF-P1.pdb"
    assert "/" not in _structure_temp_name("a/b/../../c d.pdb")


def test_ca_trace_placeholder_never_reads_as_zero_plddt():
    """A CA trace without confidence must not decode to all-zero pLDDT (it used to write 50.00)."""
    from webapp.engine import ca_to_pdb

    raw = PDBS[1].read_text()
    ch = parse_chain_text(raw, PDBS[1].name, None, "q", bfactor_is_plddt=False)
    trace = ca_to_pdb(ch.bb[:, 1], ch.seq)
    got = parse_chain_text(trace, "AF-X.pdb", None, "q", bfactor_is_plddt=True)
    assert got.conf is None
    assert got.seq == ch.seq

    # A B-factor column encoding 50 + 30 * byte / 255 round-trips every byte exactly
    L = len(ch.seq)
    want = (np.arange(L) * 37 % 256).astype(np.uint8)
    want[:3] = (0, 255, 1)
    coded = ca_to_pdb(ch.bb[:, 1], ch.seq, bfactors=50.0 + 30.0 * want / 255.0)
    dec = parse_chain_text(coded, "x.pdb", None, "q", bfactor_is_plddt=True)
    np.testing.assert_array_equal(dec.conf, want)
    for b in range(256):
        line = ca_to_pdb(ch.bb[:5, 1], ch.seq[:5], bfactors=np.full(5, 50.0 + 30.0 * b / 255.0))
        bf = float(line.splitlines()[0][60:66])
        from zerop import confidence as conf_mod
        assert int(conf_mod.conf_to_u8(conf_mod.plddt_to_conf(np.float32(bf)))) == b

    with pytest.raises(ValueError):
        ca_to_pdb(ch.bb[:, 1], ch.seq, bfactors=np.zeros(L + 1))


def test_query_pdb_text_matches_featurized_residues():
    """ChainInput.pdb is re-parsed upstream against query.conf_u8, so residue counts must match."""
    from zerop import structure as S

    raw = PDBS[0].read_text()
    L = len(parse_chain_text(raw, PDBS[0].name, None, "q", bfactor_is_plddt=False).seq)
    text = _atoms_only(_rewrite_bfactors(raw, _plddt_vals(L)))
    # Corrupt one CA coordinate: read_structure drops that residue, the text extractor did not
    lines = text.splitlines()
    k = next(i for i, ln in enumerate(lines) if ln.startswith("ATOM") and ln[12:16].strip() == "CA" and i > 40)
    lines[k] = lines[k][:30] + "    nan?" + lines[k][38:]
    bad = "\n".join(lines) + "\n"
    ch = parse_chain_text(bad, "AF-P1-F1-model_v4.pdb", None, "q")
    assert ch.conf is not None and len(ch.conf) == len(ch.seq)
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "q.pdb"
        p.write_text(ch.pdb)
        assert len(S.read_structure(p)) == len(ch.seq)
    # Round trip through the remote wire format: same residues
    again = parse_chain_text(ch.pdb, "query.pdb", None, "q", bfactor_is_plddt=True)
    assert again.seq == ch.seq and again.conf is not None and len(again.conf) == len(ch.conf)
    # Normal (uncorrupted) inputs keep the full-atom text and the exact confidence bytes
    ok = parse_chain_text(text, "AF-P1-F1-model_v4.pdb", None, "q")
    assert any(ln[12:16].strip() == "N" for ln in ok.pdb.splitlines() if ln.startswith("ATOM"))
    np.testing.assert_array_equal(parse_chain_text(ok.pdb, "query.pdb", None, "q", bfactor_is_plddt=True).conf, ok.conf)


def test_cache_keys_cover_conf_on_every_layer():
    raw = PDBS[0].read_text()
    ch_unw = parse_chain_text(raw, PDBS[0].name, None, "q", bfactor_is_plddt=False)
    L = len(ch_unw.seq)
    ch_a = parse_chain_text(_rewrite_bfactors(raw, _plddt_vals(L)), "x.pdb", None, "q", bfactor_is_plddt=True)
    ch_b = parse_chain_text(_rewrite_bfactors(raw, [70.0] * L), "x.pdb", None, "q", bfactor_is_plddt=True)
    assert ch_a.conf is not None and ch_b.conf is not None
    assert not np.array_equal(ch_a.conf, ch_b.conf)
    keys = {FastZeroPEngine.query_sha256(c) for c in (ch_unw, ch_a, ch_b)}
    assert len(keys) == 3
    rdb = RemoteDatabase(dict(id="bfvd", label="BFVD", kind="bfvd", remote_url="https://example.test"))
    rkeys = {rdb.search_cache_key(c, 1000, None, "3d") for c in (ch_unw, ch_a, ch_b)}
    assert len(rkeys) == 3
    # Public-ID aliases point at the conf-aware key, never at a key shared with another conf
    rdb.bind_public_id(("afdb", "P1", "", "3d", True, 1000), rdb.search_cache_key(ch_a, 1000, None, "3d"))
    alias, _ = rdb._public_aliases.get(("afdb", "P1", "", "3d", True, 1000))
    assert alias == rdb.search_cache_key(ch_a, 1000, None, "3d")
    assert alias != rdb.search_cache_key(ch_unw, 1000, None, "3d")


def _mini_target_db(tmp_path: Path, stem: str, entries, conf_fn=None, *, tier0: bool = True,
                    compact: bool | str = False) -> Path:
    t_entries = []
    for e in entries:
        c = None if conf_fn is None else conf_fn(len(e.ca))
        t_entries.append(zio.Entry(name=e.name, ca=e.ca, seq=e.seq, feat=e.feat, seg=e.seg,
                                   vec=e.vec if tier0 else None, conf=c))
    paths = zio.write_set(tmp_path / f"{stem}_raw", t_entries, require_tier0=tier0)
    db = tmp_path / stem
    cmd = [str(BINARY), "createdb", str(paths["coords"]), str(paths["feat"]),
           str(paths["tier0"]) if tier0 else "none", str(db)]
    if not tier0:
        cmd.append("--no-tier0")
    if "conf" in paths:
        cmd += ["--conf-u8", str(paths["conf"])]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    if compact:
        (tmp_path / f"{stem}.feat_u8").unlink()
        (tmp_path / f"{stem}.rscale_f32").unlink()
    if compact == "d16":   # lossless delta-int16 coordinates only (.meta/.aa/.ca_d16/.conf_u8)
        subprocess.run([str(BINARY), "compressca", str(db), "--verify"], check=True, capture_output=True, text=True)
        (tmp_path / f"{stem}.ca").unlink()
    return db


@requires_binary
@pytest.mark.parametrize("compact", [False, True, "d16"])
def test_cands_tsv_two_query_mixed_conf_batch_matches_single_queries(tmp_path, compact):
    """External query DB with 2 queries (one pLDDT-weighted, one unit) through --cands-tsv
    gives exactly the per-query results of separate single-query runs and of the full search."""
    entries = featurize_files(PDBS)
    tdb = _mini_target_db(tmp_path, "t", entries,
                          lambda L: np.array([255 if i < 2 * L // 3 else 40 for i in range(L)], np.uint8),
                          tier0=False, compact=compact)
    e0, e1 = entries[0], entries[1]
    L0, L1 = len(e0.ca), len(e1.ca)
    qa = zio.Entry(name="__query0__", ca=e0.ca, seq=e0.seq, feat=e0.feat, seg=e0.seg,
                   conf=np.array([255 if i < L0 // 2 else 10 for i in range(L0)], np.uint8))
    qb = zio.Entry(name="__query1__", ca=e1.ca, seq=e1.seq, feat=e1.feat, seg=e1.seg)
    qb_fill = zio.Entry(name="__query1__", ca=e1.ca, seq=e1.seq, feat=e1.feat, seg=e1.seg,
                        conf=np.full(L1, 255, np.uint8))   # how FastZeroPEngine._build_temp_db pads a unit query

    def qdb(stem, ents):
        paths = zio.write_set(tmp_path / f"{stem}_raw", ents, require_tier0=False)
        db = tmp_path / stem
        cmd = [str(BINARY), "createdb", str(paths["coords"]), str(paths["feat"]), "none", str(db), "--no-tier0"]
        if "conf" in paths:
            cmd += ["--conf-u8", str(paths["conf"])]
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        return db

    q_mix, q_a, q_b = qdb("qmix", [qa, qb_fill]), qdb("qa", [qa]), qdb("qb", [qb])
    names = [e.name for e in entries]

    def run(q, tag, pairs=None):
        hits, aln = tmp_path / f"h_{tag}.tsv", tmp_path / f"a_{tag}.tsv"
        cmd = [str(BINARY), "search", str(q), str(tdb), str(hits),
               "--prec", "int8", "--aa-weight", "1.4", "--rev", "--comp-bias", "--conf-weight", "--rescore3d",
               "--topk", "8", "--max-out", "8", "--dump-aln", str(aln), "--dump-top", "8",
               "--no-exclude-self", "--threads", "3"]
        if pairs is not None:
            p = tmp_path / f"p_{tag}.tsv"
            p.write_text("".join(f"{a}\t{b}\n" for a, b in pairs))
            cmd += ["--cands-tsv", str(p)]
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        return sorted(hits.read_text().splitlines()), sorted(aln.read_text().splitlines())

    pairs = [("__query0__", t) for t in names] + [("__query1__", t) for t in names[::-1]]
    h_mix, a_mix = run(q_mix, "mix", pairs)
    h_a, a_a = run(q_a, "a", [("__query0__", t) for t in names])
    h_b, a_b = run(q_b, "b", [("__query1__", t) for t in names])
    h_full, a_full = run(q_mix, "full")
    assert len(h_mix) == 2 * len(names)
    assert h_mix == sorted(h_a + h_b) and a_mix == sorted(a_a + a_b)
    assert h_mix == h_full and a_mix == a_full
    # The weighted query really is weighted: it differs from its unit-confidence twin
    q_a_unit = qdb("qa_unit", [zio.Entry(name="__query0__", ca=e0.ca, seq=e0.seq, feat=e0.feat, seg=e0.seg)])
    h_a_unit, _ = run(q_a_unit, "a_unit", [("__query0__", t) for t in names])
    assert h_a_unit != h_a

    # Unequal candidate lists per query (and an unknown name) are handled per query
    pairs_sub = [("__query0__", names[0]), ("__query0__", "no_such_target"), ("__query0__", names[2])] + \
                [("__query1__", t) for t in names]
    h_sub, a_sub = run(q_mix, "sub", pairs_sub)
    assert sum(ln.startswith("__query0__\t") for ln in h_sub) == 2
    assert sum(ln.startswith("__query1__\t") for ln in h_sub) == len(names)
    assert {ln.split("\t")[1] for ln in h_sub if ln.startswith("__query0__\t")} == {names[0], names[2]}
    assert set(h_sub) <= set(h_mix)


@requires_binary
def test_local_predicted_gallery_is_conf_weighted_by_default(tmp_path):
    entries = featurize_files(PDBS)
    db = _mini_target_db(tmp_path, "pred", entries,
                         lambda L: np.array([255 if i < L // 2 else 0 for i in range(L)], np.uint8))
    db_exp = _mini_target_db(tmp_path, "exp", entries)
    eng = FastZeroPEngine(
        [dict(id="pred", label="Pred", kind="afdb", prefix=str(db), default=True),
         dict(id="exp", label="Exp", kind="scope", prefix=str(db_exp))],
        str(BINARY), threads=2,
    )
    ch = parse_chain_text(PDBS[0].read_text(), PDBS[0].name, None, "q")
    assert ch.conf is None
    assert eng.get_gallery("pred").has_conf and not eng.get_gallery("exp").has_conf
    r_pred = eng.search(ch, "pred", mode="3d", cache=False)
    r_exp = eng.search(ch, "exp", mode="3d", cache=False)
    assert r_pred["scoring_profile"]["conf_weight"] is True
    assert r_exp["scoring_profile"]["conf_weight"] is False
    top_pred = {h["sid"]: h["score"] for h in r_pred["hits"]}
    top_exp = {h["sid"]: h["score"] for h in r_exp["hits"]}
    assert top_pred[PDBS[0].stem] < top_exp[PDBS[0].stem]


@requires_binary
def test_server_upload_filename_controls_query_conf(tmp_path, monkeypatch):
    """End to end through /api/search: the uploaded filename reaches pLDDT detection."""
    fastapi = pytest.importorskip("fastapi")  # noqa: F841
    from fastapi.testclient import TestClient
    from webapp.server import create_app

    entries = featurize_files(PDBS[:3])
    db = _mini_target_db(tmp_path, "mini", entries)
    eng = FastZeroPEngine(
        [dict(id="mini", label="Mini", kind="scope", prefix=str(db), default=True),
         dict(id="bfvd", label="BFVD30", kind="bfvd", remote_url="https://example.test", n_domains=10)],
        str(BINARY), threads=2,
    )
    monkeypatch.setenv("ZEROP_RATE_LIMIT_RPM", "0")
    sent: list[dict] = []
    rdb = eng.get_remote("bfvd")

    def fake_request(method, path, *, body=None, timeout, want_json=True):
        if method == "GET":
            return trace_text["v"]
        sent.append(body)
        return dict(hits=[], searched=10, mode=body["mode"], query={},
                    scoring_profile=dict(conf_weight=True), timing_ms={})

    trace_text = {"v": ""}
    monkeypatch.setattr(rdb, "_request", fake_request)
    c = TestClient(create_app(eng, ROOT / "webapp" / "static"))
    raw = PDBS[0].read_text()
    L = len(parse_chain_text(raw, PDBS[0].name, None, "q", bfactor_is_plddt=False).seq)
    headerless = _atoms_only(_rewrite_bfactors(raw, _plddt_vals(L)))

    def search(fname, text, db="mini"):
        r = c.post("/api/search", data=dict(db=db, mode="3d"),
                   files={"file": (fname, text.encode(), "chemical/x-pdb")})
        assert r.status_code == 200, r.text
        return r.json()

    assert search("AF-P12345-F1-model_v4.pdb", headerless)["scoring_profile"]["conf_weight"] is True
    assert search("upload.pdb", headerless)["scoring_profile"]["conf_weight"] is False
    assert search("AF-P12345-F1-model_v4.pdb", "REMARK   2 RESOLUTION.    2.10 ANGSTROMS.\n" + headerless)[
        "scoring_profile"]["conf_weight"] is False

    # Remote predicted DB: conf_u8 is sent only for predicted uploads
    search("AF-P12345-F1-model_v4.pdb", headerless, db="bfvd")
    search("upload.pdb", headerless, db="bfvd")
    assert "conf_u8" in sent[0]["query"] and "conf_u8" not in sent[1]["query"]

    # Gallery-ID query on a CA-only predicted remote DB: confidence comes from the trace's
    # B-factors; a trace without confidence (0.00 placeholder) must stay unit, never all-zero
    from webapp.engine import ca_to_pdb
    ch = parse_chain_text(raw, PDBS[0].name, None, "q", bfactor_is_plddt=False)
    want = np.array([255 if i < L // 3 else 77 for i in range(L)], np.uint8)
    trace_text["v"] = ca_to_pdb(ch.bb[:, 1], ch.seq, bfactors=50.0 + 30.0 * want / 255.0)
    r = c.post("/api/search", data=dict(db="bfvd", sid="BFVD_x1", mode="3d", exclude_self="true"))
    assert r.status_code == 200, r.text
    body = sent[-1]
    assert body["exclude"] == "BFVD_x1"
    np.testing.assert_array_equal(np.frombuffer(base64.b64decode(body["query"]["conf_u8"]), np.uint8), want)
    rdb._struct_cache.clear()
    trace_text["v"] = ca_to_pdb(ch.bb[:, 1], ch.seq)
    r = c.post("/api/search", data=dict(db="bfvd", sid="BFVD_x2", mode="3d"))
    assert r.status_code == 200, r.text
    assert "conf_u8" not in sent[-1]["query"]
