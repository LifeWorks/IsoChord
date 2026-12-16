"""Shipped Mondrian CQR models (--bnb-cqr) for the MIT --rescore3d score sw * sqrt(TM_ms * lrLDDT).

* ``CQR_MODELS``: ``scope_a005`` (fit on SCOPe40) and ``cath_a005`` (fit on CATH S40), alpha = 0.05,
  refit with benchmarks/cqr_refit/.
* Receipt tests/data/cqr_tmms_20261211_97f7ee5f.json: model sha256, offline cross-database replay
  (SCOPe -> CATH, CATH -> SCOPe; 1,000 target queries x 1,000 Stage-1 candidates) and the live C++
  check (SCOPe40 / CATH S40 probe250, scalar and --vec3d, K = 10/50/100): --bnb-exact is
  byte-identical to unpruned search in all 12 runs, --bnb-cqr top-10 miss rate <= 0.05 and faster
  than unpruned TM_ms.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from zerop import kernels
from zerop.calibrate import CQR_MODELS, CQR_STAGE1_FEATURES, cqr_model_path
from zerop.search import createdb, featurize_files

DATA = Path(__file__).resolve().parent / "data"
RECEIPT = DATA / "cqr_tmms_20261211_97f7ee5f.json"


def test_cqr_registry_and_schema():
    assert set(CQR_MODELS) == {"scope_a005", "cath_a005"}
    for name in CQR_MODELS:
        m = json.loads(Path(cqr_model_path(name)).read_text())
        assert m["schema"] == "zerop_cqr_quad_mondrian_v1"
        assert tuple(m["features"]) == CQR_STAGE1_FEATURES
        assert m["alpha"] == 0.05
        assert m["min_len_bin_edges"] == [70.0, 110.0, 170.0, 260.0]
        assert len(m["bin_eta"]) == 5
        assert len(m["center"]) == len(m["scale"]) == len(m["w1"]) == len(m["w2"]) == 8
    with pytest.raises(KeyError):
        cqr_model_path("scope_a001")


def test_cqr_receipt():
    r = json.loads(RECEIPT.read_text())
    assert r["models"] == {k: CQR_MODELS[k] for k in CQR_MODELS}
    for name, fname in CQR_MODELS.items():
        assert hashlib.sha256(Path(cqr_model_path(name)).read_bytes()).hexdigest() == r["model_sha256"][fname]
    for run in ("scope_to_cath", "cath_to_scope"):
        top10 = r["offline_transfer"][run]["quad_mondrian_a005"]["topk"]["10"]
        assert top10["topk_miss_rate"] <= 0.05 and top10["speedup_3d_calls"] > 1.0, (run, top10)
        exact = r["offline_transfer"][run]["exact_bnb"]
        assert exact["miscoverage_rate"] == 0.0 and all(v["topk_miss_rate"] == 0.0 for v in exact["topk"].values())
    rows = r["live"]["rows"]
    assert len(rows) == 12 and {row["rescore3d_mode"] for row in rows} == {"mit_tm_ms_lrlddt"}
    for row in rows:
        assert row["exact_bit_identical"] and row["exact_topk_identical"], row
        if row["K"] == 10:
            assert row["cqr_topk_miss_rate"] <= 0.05, row
            assert row["cqr_speedup_wall"] > 1.0 and row["cqr_3d_calls_q"] < row["base_3d_calls_q"], row


def _have_mmap():
    try:
        kernels.find_kernel("sw_fast_0p_mmap")
        return True
    except kernels.KernelNotFound:
        return False


@pytest.mark.skipif(not _have_mmap(), reason="sw_fast_0p_mmap not built")
@pytest.mark.parametrize("name", sorted(CQR_MODELS))
def test_shipped_cqr_model_runs_in_kernel(tmp_path, name):
    if not kernels.has_rescore3d("sw_fast_0p_mmap"):
        pytest.skip("kernel without --rescore3d")
    db = createdb(featurize_files(sorted(DATA.glob("*.ent")), workers=1), tmp_path / "db")
    exe = kernels.find_kernel("sw_fast_0p_mmap")
    out, timing = tmp_path / "cqr.tsv", tmp_path / "cqr.json"
    subprocess.run([str(exe), "search", str(db), str(db), str(out), "--threads", "2", "--topk", "8",
                    "--max-out", "3", "--rev", "--comp-bias", "--rescore3d", "--bnb-cqr", cqr_model_path(name),
                    "--timing-json", str(timing)], check=True, capture_output=True, text=True)
    assert json.loads(timing.read_text())["bnb_mode"] == "cqr"
    assert out.stat().st_size > 0
