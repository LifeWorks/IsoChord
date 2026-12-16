"""pool.domain_vectors (batched, used when a DB has no .tier0_fp16) must match pool.domain_vector."""
import numpy as np

from zerop import pool


def test_domain_vectors_matches_domain_vector():
    rng = np.random.default_rng(0)
    lengths = [1, 4, 5, 6, 9, 30, 120, 333, 700, 2700] + list(rng.integers(5, 400, 40))
    Xs = [rng.standard_normal((int(L), 55)).astype(np.float32) for L in lengths]
    segs = [np.zeros(len(X), np.int32) for X in Xs]
    segs[7] = np.repeat([0, 1, 2], 111)[: len(Xs[7])]          # multi-segment domain
    Xs[8] = Xs[8].copy()
    Xs[8][3, 2] = np.nan                                        # non-finite -> zero vector
    ref = np.stack([pool.domain_vector(X, s) for X, s in zip(Xs, segs)])
    for workers in (1, 4):
        got = pool.domain_vectors(Xs, segs, chunk=8, workers=workers)
        assert got.shape == (len(Xs), 512) and got.dtype == np.float32
        assert np.abs(got - ref).max() < 1e-5
    assert not got[0].any() and not got[1].any() and not got[8].any()
    assert pool.domain_vectors([], []).shape == (0, 512)
