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
