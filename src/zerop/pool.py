"""512D Stage-1 domain vector ("Tier-0").

A fixed, untrained pooling of the (L, 55) per-residue descriptors into one unit vector per
domain: within-chain centred lag covariances (lags 1, 2, 4, 8), low-frequency Fourier
position moments, antisymmetric lag terms and a quadratic kernel, combined with fixed
random projections drawn from ``numpy.random.default_rng(77)``. No PCA, no codebook,
no learned weights. Cosine similarity between these vectors is the Stage-1 prefilter.

The 88 x 48 QR projector is shipped as ``data/tier0_p48_seed77.npy`` so the result does not
depend on the local LAPACK build. The other projections are regenerated from the same RNG
stream (draw order preserved).
"""
from __future__ import annotations

import math
from functools import lru_cache
from importlib import resources

import numpy as np

from .constants import TIER0_DIM, TIER0_SEED

_IN_DIM = 88   # the paper pads 55D rows with zeros to the 88D layout of the pooling code


def _l2n(X):
    X = np.asarray(X, np.float32)
    return X / np.maximum(np.linalg.norm(X, axis=-1, keepdims=True), 1e-8)


def _ssqrt(X):
    return np.sign(X) * np.sqrt(np.abs(X))


@lru_cache(maxsize=1)
def projectors():
    rng = np.random.default_rng(TIER0_SEED)
    _ = rng.standard_normal((_IN_DIM, 48))             # consumed by the frozen P48 QR
    with resources.files("zerop.data").joinpath("tier0_p48_seed77.npy").open("rb") as fh:
        P48 = np.load(fh).astype(np.float32)
    iu48 = np.triu_indices(48, k=1)
    iu88 = np.triu_indices(_IN_DIM, k=1)
    P_q512 = (rng.standard_normal((_IN_DIM + len(iu88[0]), 512)) / math.sqrt(512.0)).astype(np.float32)
    _ = rng.standard_normal((_IN_DIM * 2, 128))         # unused block, kept for stream order
    d_lag = 48 + len(iu48[0]) + 4 * 48 * 48 + 6 * 48 + 2 * len(iu48[0])
    P_lag512 = (rng.standard_normal((d_lag, 512)) / math.sqrt(512.0)).astype(np.float32)
    P_f1 = (rng.standard_normal((1024, 512)) / math.sqrt(512.0)).astype(np.float32)
    return dict(P48=P48, iu48=iu48, iu88=iu88, P_q512=P_q512, P_lag512=P_lag512, P_f1=P_f1)


def _pooled_inputs(X, seg):
    """Pre-projection pooled features of one domain: (quadratic input, lag input), or None.

    None means the zero vector (L < 5 or non-finite rows).
    """
    X = np.asarray(X, np.float32)
    seg = np.asarray(seg)
    L = len(X)
    if L < 5 or not np.isfinite(X).all():
        return None
    if X.shape[1] != _IN_DIM:
        X88 = np.zeros((L, _IN_DIM), np.float32)
        X88[:, :X.shape[1]] = X
        X = X88
    X = _l2n(X)
    P = projectors()

    X1 = _l2n(X - X.mean(0, keepdims=True))
    C88 = (X1.T @ X1) / float(L)
    q_in = np.concatenate([0.65 * _l2n(X.mean(0)), _l2n(_ssqrt(C88[P["iu88"]]))])

    Xr = _l2n(X @ P["P48"])
    mu = Xr.mean(0, keepdims=True)
    Xc = Xr - mu

    tp = (np.arange(L, dtype=np.float32) + 0.5) / float(L)
    fm = np.stack([np.cos(math.pi * tp), np.sin(math.pi * tp),
                   np.cos(2.0 * math.pi * tp), np.sin(2.0 * math.pi * tp),
                   np.cos(3.0 * math.pi * tp), np.sin(3.0 * math.pi * tp)])

    iu48 = P["iu48"]
    parts = [0.65 * _l2n(mu.ravel()), _l2n(_ssqrt(((Xc.T @ Xc) / float(L))[iu48]))]
    Cl = {}
    for lg in (1, 2, 4, 8):
        if L > lg:
            v = (seg[:-lg] == seg[lg:])[:, None]
            Ccl = ((Xc[:-lg] * v).T @ Xc[lg:]) / max(float(v.sum()), 1.0)
        else:
            Ccl = np.zeros((48, 48), np.float32)
        Cl[lg] = Ccl
        parts.append(0.55 * _l2n(_ssqrt(Ccl.ravel())))
    pm = _l2n(_ssqrt(((fm @ Xc) / math.sqrt(float(L))).ravel()))
    a1 = 0.7 * _l2n(_ssqrt((Cl[1] - Cl[1].T)[iu48]))
    a4 = 0.7 * _l2n(_ssqrt((Cl[4] - Cl[4].T)[iu48]))
    return q_in, np.concatenate(parts + [0.55 * pm, 0.55 * a1, 0.55 * a4])


def domain_vector(X, seg) -> np.ndarray:
    """(512,) float32 unit vector from (L, 55) descriptors and (L,) segment ids.

    Domains with L < 5 or non-finite rows get the zero vector.
    """
    pin = _pooled_inputs(X, seg)
    if pin is None:
        return np.zeros(TIER0_DIM, np.float32)
    P = projectors()
    z_quad = _l2n(pin[0] @ P["P_q512"])
    z_lp = _l2n(pin[1] @ P["P_lag512"])
    return _l2n(np.concatenate([z_lp, 0.70 * z_quad]) @ P["P_f1"])


def _pooled_inputs_batch(Xs, segs):
    """_pooled_inputs for a list of valid domains (L >= 5, finite), vectorized over the batch.

    Domains are zero-padded to the longest L. Padded rows stay exactly zero through every step
    (row norms floor at 1e-8, centred rows are re-masked), so each domain's sums, covariances
    and lag terms equal the unbatched ones. Only the first X.shape[1] of the 88 input columns are
    non-zero, so the 88 x 88 covariance and the 88 -> 48 projection use that block alone.
    """
    P = projectors()
    n = len(Xs)
    D = Xs[0].shape[1]
    Ls = np.array([len(X) for X in Xs], dtype=np.int64)
    Lm = int(Ls.max())
    Lf = Ls.astype(np.float32)[:, None, None]
    M = (np.arange(Lm)[None, :] < Ls[:, None])                      # (n, Lm) valid rows
    Mf = M[:, :, None].astype(np.float32)
    X = np.zeros((n, Lm, D), np.float32)
    S = np.full((n, Lm), -1, dtype=np.int64)
    for i, (x, sg) in enumerate(zip(Xs, segs)):
        X[i, :len(x)] = x
        S[i, :len(x)] = sg
    X = _l2n(X)
    mean = X.sum(1, keepdims=True) / Lf                              # (n, 1, D)
    X1 = _l2n((X - mean) * Mf)
    C = np.matmul(X1.transpose(0, 2, 1), X1) / Lf                    # (n, D, D)
    C88 = np.zeros((n, _IN_DIM, _IN_DIM), np.float32)
    C88[:, :D, :D] = C
    m88 = np.zeros((n, _IN_DIM), np.float32)
    m88[:, :D] = mean[:, 0]
    q_in = np.concatenate([0.65 * _l2n(m88), _l2n(_ssqrt(C88[:, P["iu88"][0], P["iu88"][1]]))], axis=1)

    Xr = _l2n(X @ P["P48"][:D])
    mu = Xr.sum(1, keepdims=True) / Lf                               # (n, 1, 48)
    Xc = (Xr - mu) * Mf
    iu48 = P["iu48"]
    cov = np.matmul(Xc.transpose(0, 2, 1), Xc) / Lf
    parts = [0.65 * _l2n(mu[:, 0]), _l2n(_ssqrt(cov[:, iu48[0], iu48[1]]))]
    Cl = {}
    for lg in (1, 2, 4, 8):
        if Lm > lg:
            v = (S[:, :-lg] == S[:, lg:]) & M[:, :-lg] & M[:, lg:]
            cnt = np.maximum(v.sum(1).astype(np.float32), 1.0)[:, None, None]
            Ccl = np.matmul((Xc[:, :-lg] * v[:, :, None]).transpose(0, 2, 1), Xc[:, lg:]) / cnt
        else:
            Ccl = np.zeros((n, 48, 48), np.float32)
        Cl[lg] = Ccl
        parts.append(0.55 * _l2n(_ssqrt(Ccl.reshape(n, -1))))
    tp = ((np.arange(Lm, dtype=np.float32)[None, :] + 0.5) / Ls.astype(np.float32)[:, None])
    fm = np.stack([np.cos(math.pi * tp), np.sin(math.pi * tp),
                   np.cos(2.0 * math.pi * tp), np.sin(2.0 * math.pi * tp),
                   np.cos(3.0 * math.pi * tp), np.sin(3.0 * math.pi * tp)], axis=1).astype(np.float32)
    pm = _l2n(_ssqrt((np.matmul(fm, Xc) / np.sqrt(Lf)).reshape(n, -1)))
    a1 = 0.7 * _l2n(_ssqrt((Cl[1] - Cl[1].transpose(0, 2, 1))[:, iu48[0], iu48[1]]))
    a4 = 0.7 * _l2n(_ssqrt((Cl[4] - Cl[4].transpose(0, 2, 1))[:, iu48[0], iu48[1]]))
    return q_in, np.concatenate(parts + [0.55 * pm, 0.55 * a1, 0.55 * a4], axis=1)


def domain_vectors(Xs, segs, chunk: int = 16, workers: int = 1) -> np.ndarray:
    """(n, 512) float32: domain_vector for many domains, vectorized.

    Same math as domain_vector, batched over length-sorted chunks (little padding), with the
    three fixed random projections (~33 MB of float32) applied once per call instead of once
    per domain. Values match domain_vector to float32 rounding (~1e-6). ``workers`` > 1 pools
    the chunks on that many threads (the chunk work is large numpy ops, which release the GIL).
    """
    out = np.zeros((len(Xs), TIER0_DIM), np.float32)
    Xs = [np.asarray(X, np.float32) for X in Xs]
    ok = [i for i, X in enumerate(Xs) if len(X) >= 5 and np.isfinite(X).all()]
    if not ok:
        return out
    ok.sort(key=lambda i: len(Xs[i]))
    chunks = [ok[c:c + chunk] for c in range(0, len(ok), chunk)]

    def run(idx):
        return _pooled_inputs_batch([Xs[i] for i in idx], [np.asarray(segs[i]) for i in idx])

    P = projectors()
    if workers > 1 and len(chunks) > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=min(workers, len(chunks))) as ex:
            res = list(ex.map(run, chunks))
    else:
        res = [run(idx) for idx in chunks]
    q_rows = [q for q, _ in res]
    lag_rows = [lag for _, lag in res]
    z_quad = _l2n(np.concatenate(q_rows) @ P["P_q512"])
    z_lp = _l2n(np.concatenate(lag_rows) @ P["P_lag512"])
    out[ok] = _l2n(np.concatenate([z_lp, 0.70 * z_quad], axis=1) @ P["P_f1"])
    return out
