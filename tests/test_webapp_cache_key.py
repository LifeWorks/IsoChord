"""Regression tests: 1D and 3D web searches must never share a result-cache entry.

The local-search cache key once used ``has_tmalign`` while the search itself used
``has_rescore3d``. On pure-MIT builds (no TM-align, MIT ``--rescore3d``) both modes then
mapped to the same key, so whichever mode ran first decided the scores served for both.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("fastapi")

from webapp.engine import ChainInput, FastZeroPEngine, parse_chain_text  # noqa: E402
from zerop import io as zio  # noqa: E402
from zerop.search import featurize_files  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).resolve().parent / "data"
PDBS = sorted(DATA.glob("*.ent"))


def _bare_engine(*, has_tmalign: bool, has_rescore3d: bool) -> FastZeroPEngine:
    eng = object.__new__(FastZeroPEngine)
    eng.galleries = {"mini": SimpleNamespace(id="mini")}
    eng.default_db = "mini"
    eng.has_tmalign = has_tmalign
    eng.has_rescore3d = has_rescore3d
    return eng


def _chain() -> ChainInput:
    L = 8
    bb = np.arange(L * 9, dtype=np.float32).reshape(L, 3, 3)
    return ChainInput(name="q", bb=bb, seq="A" * L, seg=np.zeros(L, dtype=np.int32), pdb="", labels=[])


@pytest.mark.parametrize("has_tmalign", [False, True])
def test_cache_key_follows_the_3d_scoring_decision(has_tmalign):
    eng = _bare_engine(has_tmalign=has_tmalign, has_rescore3d=True)
    q = _chain()
    k1 = eng.search_cache_key(q, "mini", 50, None, "1d")
    k3 = eng.search_cache_key(q, "mini", 50, None, "3d")
    assert k1 != k3
    assert k1[2] is eng.use_3d("1d") is False
    assert k3[2] is eng.use_3d("3d") is True


def test_cache_key_mit_only_build_regression():
    # The exact configuration of the original bug: MIT --rescore3d available, no TM-align.
    eng = _bare_engine(has_tmalign=False, has_rescore3d=True)
    q = _chain()
    assert eng.search_cache_key(q, None, 50, None, "1d") != eng.search_cache_key(q, None, 50, None, "3d")


def test_cache_key_without_3d_shares_the_1d_entry():
    # Without any 3D rescoring both modes run the same 1D search, so sharing is correct.
    eng = _bare_engine(has_tmalign=False, has_rescore3d=False)
    q = _chain()
    assert eng.search_cache_key(q, None, 50, None, "1d") == eng.search_cache_key(q, None, 50, None, "3d")


def _find_binary() -> Path | None:
    for cand in (os.environ.get("ZEROP_BINARY"), ROOT / "bin" / "sw_fast_0p_mmap"):
        if cand and Path(cand).is_file():
            return Path(cand)
    return None


@pytest.fixture(scope="module")
def mit_engine(tmp_path_factory):
    binary = _find_binary()
    if binary is None:
        pytest.skip("sw_fast_0p_mmap not built")
    td = tmp_path_factory.mktemp("cachekey")
    raw = zio.write_set(td / "src", featurize_files(PDBS, workers=1), require_tier0=True)
    prefix = td / "mini"
    subprocess.run([str(binary), "createdb", str(raw["coords"]), str(raw["feat"]), str(raw["tier0"]),
                    str(prefix)], check=True, capture_output=True)
    spec = dict(id="mini", label="Mini (5)", kind="scope", default=True, prefix=str(prefix), default_topk=5)
    eng = FastZeroPEngine([spec], binary, threads=2, max_parallel=1)
    if not eng.has_rescore3d:
        pytest.skip("kernel lacks --rescore3d")
    return eng


@pytest.mark.parametrize("order", [("3d", "1d"), ("1d", "3d")])
def test_live_search_modes_do_not_share_cached_results(mit_engine, order):
    mit_engine._search_cache.clear()
    q = parse_chain_text(PDBS[0].read_text(), PDBS[0].name, None, PDBS[0].stem)
    first = mit_engine.search(q, "mini", mode=order[0])
    second = mit_engine.search(q, "mini", mode=order[1])
    assert first["cached"] is False
    assert second["cached"] is False, "second mode was served the first mode's cached result"
    again = mit_engine.search(q, "mini", mode=order[1])
    assert again["cached"] is True
    by_mode = {order[0]: first, order[1]: second}
    s1 = {h["sid"]: h["score"] for h in by_mode["1d"]["hits"]}
    s3 = {h["sid"]: h["score"] for h in by_mode["3d"]["hits"]}
    shared = sorted(set(s1) & set(s3))
    assert shared
    assert any(s1[sid] != s3[sid] for sid in shared), "1D and 3D searches returned identical scores"
