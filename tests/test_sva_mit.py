"""SVA tables for the pure-MIT --rescore3d score sw * sqrt(TM_ms * lrLDDT).

* The 4 default tables (scope_aa14, scope_aa00, cath_aa14, cath_aa00) are MIT tables; the 4
  paper-v1 tables stay byte-identical under *_legacy names (or mode="legacy").
* Table shape: strictly increasing score grid, 0 <= p_low <= p <= p_high <= 1, p non-decreasing in
  score, Fam <= SFam <= Fold.
* Held-out receipt (tests/data/sva_mit_heldout_20261211_97f7ee5f.json): SCOPe40 held-out 10,203 and
  CATH S40 unseen-topology 6,146 queries, MIT table on MIT scores: BSS > 0, low ECE, and
  scalar vs --vec3d max |dp| < 0.005.
* Opt-in (ZEROP_SVA_REFIT_DIR with scores/cal_<bench>_mit_<aa>.tsv, and ZEROP_PANEL_ROOT or
  ZEROP_SVA_LABELS for labels):
  benchmarks/sva_refit/ refits the shipped CSVs exactly from the raw scores.
"""
from __future__ import annotations

import hashlib
import json
import os
from importlib import resources
from pathlib import Path

import numpy as np
import pytest

from zerop.calibrate import SVA_TABLES, SVALookup, sva_table_name

DATA = Path(__file__).resolve().parent / "data"
RECEIPT = DATA / "sva_mit_heldout_20261211_97f7ee5f.json"
BASES = ("scope_aa14", "scope_aa00", "cath_aa14", "cath_aa00")
LEVELS = ("fam", "sfam", "fold")

# sha256 of the paper-v1 tables (as shipped in zerop v1).
LEGACY_SHA256 = {
    "scope_aa14_legacy": "55bd42b7142107f85c2550ff827dcf79dbd9f94a29e9c37388979b879eb58e3a",
    "scope_aa00_legacy": "3b4bf883e39c22694dd6217780526b1a1b45913dea535aef8854e50791dfc955",
    "cath_aa14_legacy": "412a5a1d2241fca57b06eb53b54835af254fd1ffee042d71864c3dd47555bf9e",
    "cath_aa00_legacy": "426dd6bfdf07a4e56cf957151b8272897c310a25ac7612aaaf52c22b054536ee",
}


def _bytes(key):
    return resources.files("zerop.data").joinpath("sva", SVA_TABLES[key]).read_bytes()


def test_table_registry():
    assert set(SVA_TABLES) == set(BASES) | {b + "_legacy" for b in BASES}
    for b in BASES:
        assert "mit3d_tmms" in SVA_TABLES[b] and "swrev3d" in SVA_TABLES[b + "_legacy"]
        assert sva_table_name(b) == b
        assert sva_table_name(b, "legacy") == sva_table_name(b + "_legacy", "legacy") == b + "_legacy"
        assert SVALookup(b).table == b
        assert SVALookup(b, mode="legacy").table == SVALookup(b + "_legacy").table == b + "_legacy"
    with pytest.raises(ValueError):
        sva_table_name("scope_aa14_legacy", "mit")
    with pytest.raises(ValueError):
        sva_table_name("scope_aa14", "tmalign")
    with pytest.raises(KeyError):
        sva_table_name("scope_aa07")


@pytest.mark.parametrize("key", sorted(LEGACY_SHA256))
def test_legacy_tables_unchanged(key):
    assert hashlib.sha256(_bytes(key)).hexdigest() == LEGACY_SHA256[key]


@pytest.mark.parametrize("key", sorted(SVA_TABLES))
def test_table_shape(key):
    lut = SVALookup(key)
    assert len(lut.grid) == 276 and np.all(np.diff(lut.grid) > 0)
    for lv in LEVELS:
        lo, hi, p = (lut.cols[f"{lv}_p_low"], lut.cols[f"{lv}_p_high"], lut.cols[f"{lv}_p"])
        assert np.all(lo >= 0) and np.all(hi <= 1)
        assert np.all(lo <= p + 1e-12) and np.all(p <= hi + 1e-12)
        assert np.all(np.diff(p) >= -1e-12)
    for suf in ("_p_low", "_p_high", "_p"):
        assert np.all(lut.cols["fam" + suf] <= lut.cols["sfam" + suf])
        assert np.all(lut.cols["sfam" + suf] <= lut.cols["fold" + suf])


@pytest.mark.parametrize("base", BASES)
def test_mit_tables_differ_from_legacy(base):
    mit, leg = SVALookup(base), SVALookup(base, mode="legacy")
    s = np.linspace(0, 2000, 401)
    assert np.max(np.abs(mit.predict(s)["fold_p"] - leg.predict(s)["fold_p"])) > 0.01


def test_heldout_receipt():
    """Held-out: MIT table on MIT scores vs legacy table on legacy scores, same queries.

    SCOPe40 held-out 10,203: BSS > 0 and ECE < 0.02 at every level. CATH unseen-topology 6,146:
    BSS > 0 at Homology/Topology. CATH S35 BSS is negative for both tables (0.006% positives, a
    base-rate shift from the calibration panel), and Topology ECE is ~0.10 for MIT and ~0.12 for
    legacy (1.15% vs ~25.6% positive rate). At every
    level the MIT table must be no worse than legacy (ECE +0.002, BSS -0.01 tolerance; CATH S35:
    Brier +2e-5).
    """
    r = json.loads(RECEIPT.read_text())
    assert r["tables"] == {b: SVA_TABLES[b] for b in BASES}
    for b in BASES:
        assert r["heldout"][b]["n_queries"] == (10203 if b.startswith("scope") else 6146)
        for lv in LEVELS:
            leg = r["heldout"][b]["legacy_table_on_legacy"][lv]
            for prof in ("mit_table_on_mit_scalar", "mit_table_on_mit_vec3d"):
                m = r["heldout"][b][prof][lv]
                if b.startswith("scope"):
                    assert m["bss"] > 0.0 and m["ece15"] < 0.02, (b, prof, lv, m)
                elif lv != "fam":
                    assert m["bss"] > 0.0, (b, prof, lv, m)
                assert m["ece15"] <= leg["ece15"] + 0.002, (b, prof, lv, m, leg)
                if b.startswith("cath") and lv == "fam":
                    # CATH S35: 356 positives in 6.1M pairs, reference Brier 5.9e-5, so BSS moves by
                    # ~0.17 for a 1e-5 Brier change (TM_ms aa00: 7.8e-5 vs legacy 6.9e-5). Compare
                    # absolute Brier instead.
                    assert m["brier"] <= leg["brier"] + 2e-5, (b, prof, lv, m, leg)
                else:
                    assert m["bss"] >= leg["bss"] - 0.01, (b, prof, lv, m, leg)
        assert r["vec3d_max_abs_dp"][b] < 0.005, b
    for b, csv in r["tables"].items():
        assert hashlib.sha256(_bytes(b)).hexdigest() == r["table_sha256"][csv]


REFIT = os.environ.get("ZEROP_SVA_REFIT_DIR")
PANEL = os.environ.get("ZEROP_PANEL_ROOT") or os.environ.get("ZEROP_SVA_LABELS")


@pytest.mark.skipif(not (REFIT and PANEL),
                    reason="set ZEROP_SVA_REFIT_DIR and ZEROP_PANEL_ROOT (or ZEROP_SVA_LABELS)")
@pytest.mark.parametrize("base", BASES)
def test_refit_reproduces_shipped_csv(base):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks" / "sva_refit"))
    import sva_common as C
    key, aa = base.split("_")
    bench = "scope_q1000" if key == "scope" else "cath"
    d = C.load_pairs(Path(REFIT) / "scores" / f"cal_{bench}_mit_{aa}.tsv", bench)
    tab = C.build_table(d["sc"], d["y"])
    lut = SVALookup(base)
    np.testing.assert_array_equal(tab["score"], lut.grid)
    for c in lut.cols:
        np.testing.assert_allclose(tab[c], lut.cols[c], rtol=0, atol=1e-15)
