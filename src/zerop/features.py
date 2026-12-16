"""The 55D per-residue 0p descriptor (``ca_reflect`` with polymer-null standardization).

For each residue i, the K = 4 nearest non-adjacent residues j_a are found using C-alpha
midpoint reflection and weighted with a Gaussian w_a ~ exp(-d_a^2 / (2 * 4^2)).
For each partner, 10 invariants are computed:

  0 u3.u4                  partner's own backbone bend
  1 u1.u4, 2 u2.u3, 3 u1.u3 cross-strand direction cosines
  4 |CA_j - CA_i|          partner distance (Angstrom)
  5 sign(s)*min(|s|, 4)    clipped sequence separation s = j - i
  6 sign(s)*log(1 + |s|)
  7 |s| / L
  8 (u1 x u3).u5           chirality
  9 unit(u1 x u2).u5       chirality

with u1 = CA_i - CA_{i-1}, u2 = CA_{i+1} - CA_i (unit), u3/u4 the same at j, u5 = unit(CA_j - CA_i).
The descriptor is the Gaussian-weighted mean of the 10 invariants and of their 45 pairwise
products, each standardised with closed-form moments of a 3D Gaussian-polymer null
(Jacobson-Stockmayer loop closure, Delta^-3/2), then L2-normalised. No moment is estimated
from any protein dataset.

This module computes the descriptor directly from coordinates. The paper's feature files were
produced by an algebraically equivalent route; ``tests/test_parity.py`` checks agreement.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from .constants import DIM

_IU = [(r, c) for r in range(10) for c in range(10) if c > r]
OFF_LP = np.array([r for r, _ in _IU], dtype=np.int64)   # (45,)
OFF_CP = np.array([c for _, c in _IU], dtype=np.int64)   # (45,)


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-10)


def virtual_centers(bb, seg=None):
    """Reflect the neighbors' midpoint through each CA_i: 2*CA_i - 0.5*(CA_{i-1} + CA_{i+1}).

    Use CA_i at termini, segment breaks, or when the reflection is non-finite.
    Only CA coordinates contribute, so full-backbone and CA-only inputs are bit-identical.
    """
    ca = np.asarray(bb, dtype=np.float64)[:, 1]
    L = len(ca)
    vc = ca.copy()
    if L >= 3:
        if seg is None:
            inside = np.ones(L - 2, dtype=bool)
        else:
            seg = np.asarray(seg)
            inside = (seg[:-2] == seg[1:-1]) & (seg[1:-1] == seg[2:])
        out = 2.0 * ca[1:-1] - 0.5 * (ca[:-2] + ca[2:])
        ok = inside & np.isfinite(out).all(-1)
        vc[1:-1] = np.where(ok[:, None], out, ca[1:-1])
    return vc


def partner_invariants(bb, seg, excl: int = 1, *, pae=None, pae_max: float = 10.0,
                       partner_conf=None, min_partner_conf: float = 0.0):
    """Per-partner invariants.

    Returns (raw (L, K, 10) float64, w (L, K) float64, valid (L,) bool).
    """
    bb = np.asarray(bb, dtype=np.float64)
    seg = np.asarray(seg)
    L = len(bb)
    K = min(4, max(L - 1, 1))
    if L < 3:
        return np.zeros((L, K, 10)), np.zeros((L, K)), np.zeros(L, bool)
    ca = bb[:, 1]
    frame_ok = np.isfinite(ca).all(-1)

    idx = np.arange(L)
    same = seg[:, None] == seg[None, :]
    inside = np.zeros(L, dtype=bool)
    inside[1:-1] = (seg[:-2] == seg[1:-1]) & (seg[1:-1] == seg[2:])

    vc = virtual_centers(bb, seg)
    vd = np.linalg.norm(vc[None] - vc[:, None], axis=-1)
    adj = same & (np.abs(idx[:, None] - idx[None, :]) <= excl)
    good = np.broadcast_to(inside[None], (L, L)).copy() & (~adj)
    no_good = ~good.any(1)
    if no_good.any():
        fallback = np.broadcast_to(inside[None], (L, L)).copy()
        np.fill_diagonal(fallback, False)
        good[no_good] = fallback[no_good]
    if pae is not None or (partner_conf is not None and min_partner_conf > 0.0):
        eligible = good.copy()
        if pae is not None:
            pae = np.asarray(pae, dtype=np.float32)
            if pae.shape != (L, L):
                raise ValueError(f"pae shape {pae.shape} does not match backbone length {L}")
            sym_pae = 0.5 * (pae.astype(np.float64) + pae.astype(np.float64).T)
            eligible &= np.isfinite(sym_pae) & (sym_pae <= float(pae_max))
        if partner_conf is not None and min_partner_conf > 0.0:
            pc = np.asarray(partner_conf, dtype=np.float32)
            if pc.shape != (L,):
                raise ValueError(f"partner_conf shape {pc.shape} does not match backbone length {L}")
            eligible &= (pc >= float(min_partner_conf))[None, :]
        no_eligible = ~eligible.any(1)
        if no_eligible.any():
            eligible[no_eligible] = good[no_eligible]
        good = eligible
    vd[~good] = np.inf
    # Distance ties resolve in residue order, including ties at the K cutoff.
    j = np.argsort(vd, axis=1, kind="stable")[:, :K]
    jd = np.take_along_axis(vd, j, 1)

    safej = np.clip(j, 1, L - 2)
    prev = np.maximum(idx - 1, 0)
    nxt = np.minimum(idx + 1, L - 1)
    u1 = _unit(ca - ca[prev])
    u2 = _unit(ca[nxt] - ca)
    u3 = u1[safej]
    u4 = u2[safej]
    u5 = _unit(ca[safej] - ca[:, None])
    sep = (safej - idx[:, None]).astype(np.float64)
    dot = lambda a, b: (a * b).sum(-1)  # noqa: E731
    u1b = np.broadcast_to(u1[:, None, :], u3.shape)
    raw = np.stack([
        dot(u3, u4),
        dot(u1[:, None], u4),
        dot(u2[:, None], u3),
        dot(u1[:, None], u3),
        np.linalg.norm(ca[safej] - ca[:, None], axis=-1),
        np.sign(sep) * np.minimum(np.abs(sep), 4),
        np.sign(sep) * np.log1p(np.abs(sep)),
        np.abs(sep) / float(L),
        dot(np.cross(u1b, u3), u5),
        dot(_unit(np.cross(u1, u2))[:, None, :], u5),
    ], axis=-1)
    w = np.exp(-jd ** 2 / (2 * 4 ** 2))
    w /= np.maximum(w.sum(1, keepdims=True), 1e-30)
    valid = frame_ok & inside & np.isfinite(jd).any(1)
    return raw, w, valid


@lru_cache(maxsize=8192)
def polymer_null_moments(L: int):
    """Closed-form single-partner mean and sd of the 10 invariants under a 3D Gaussian-chain null.

    * sp3 bend u3.u4: mu = 1/3, sd = 1/(2 sqrt 3); other unit cosines: mu = 0, sd = 1/sqrt 3;
      (u1 x u3).u5: mu = 0, sd = sqrt(2)/3.
    * distance: chi_3 with sigma = 4 A truncated to [3.8, 20] A (steric CA-CA = 3.8 A).
    * separation Delta in {2..L-1}: P(Delta) ~ (L - Delta) * Delta^(-3/2) (loop closure).
    """
    s_cos = 1.0 / math.sqrt(3.0)
    s_chir1 = math.sqrt(2.0) / 3.0
    rg = np.linspace(3.8, 20.0, 2049)
    wr = (rg ** 2) * np.exp(-(rg ** 2) / (2.0 * 16.0))
    wr = wr / wr.sum()
    mu_r = float(np.sum(wr * rg))
    sd_r = float(math.sqrt(np.sum(wr * ((rg - mu_r) ** 2))))
    if L >= 4:
        d = np.arange(2, L, dtype=np.float64)
        wt = (L - d) * (d ** -1.5)
        wt = wt / wt.sum()
        sd_sep4 = float(math.sqrt(np.sum(wt * (np.minimum(d, 4.0) ** 2))))
        sd_log = float(math.sqrt(np.sum(wt * (np.log1p(d) ** 2))))
        f = d / float(L)
        mu_f = float(np.sum(wt * f))
        sd_f = float(math.sqrt(max(np.sum(wt * (f ** 2)) - mu_f * mu_f, 1e-6)))
    else:
        sd_sep4, sd_log, mu_f, sd_f = 3.0, math.log1p(max(L, 2)), 0.1, 0.15
    mu0 = np.array([1.0 / 3.0, 0.0, 0.0, 0.0, mu_r, 0.0, 0.0, mu_f, 0.0, 0.0])
    sd0 = np.array([0.5 * s_cos, s_cos, s_cos, s_cos, sd_r, sd_sep4, sd_log, sd_f, s_chir1, s_cos])
    mu0.setflags(write=False)
    sd0.setflags(write=False)
    return mu0, sd0


def _l2n(X):
    X = np.asarray(X, np.float32)
    return X / np.maximum(np.linalg.norm(X, axis=-1, keepdims=True), 1e-8)


def featurize(bb, seg, *, pae=None, pae_max: float = 10.0, partner_conf=None, min_partner_conf: float = 0.0) -> np.ndarray:
    """Compute (L, 55) float32 unit descriptors using the CA slot of an (L, 3, 3) backbone."""
    bb = np.asarray(bb, dtype=np.float32).astype(np.float64)   # gallery coordinates were float32
    seg = np.asarray(seg, dtype=np.int32)
    L = len(bb)
    raw, w, valid = partner_invariants(bb, seg, pae=pae, pae_max=pae_max,
                                       partner_conf=partner_conf, min_partner_conf=min_partner_conf)
    p_bar = (w[:, :, None] * raw).sum(1)
    p_rc = (w[:, :, None] * (raw[:, :, OFF_LP] * raw[:, :, OFF_CP])).sum(1)
    mu, sd = polymer_null_moments(L)
    mur, muc = mu[OFF_LP], mu[OFF_CP]
    sdr, sdc = sd[OFF_LP], sd[OFF_CP]
    pr, pc = p_bar[:, OFF_LP], p_bar[:, OFF_CP]
    vmask = valid[:, None]
    lin = np.where(vmask, ((p_bar - mu) / sd) / math.sqrt(10.0), 0.0)
    quad = np.where(vmask, ((p_rc - mur * pc - muc * pr + mur * muc) / (sdr * sdc)) / math.sqrt(45.0), 0.0)
    out = _l2n(np.nan_to_num(np.concatenate([lin, quad], axis=1)).astype(np.float32))
    assert out.shape == (L, DIM)
    return out


def featurize_backbone(b, *, pae=None, pae_max: float = 10.0, partner_conf=None,
                       min_partner_conf: float = 0.0) -> np.ndarray:
    """Convenience wrapper for :class:`zerop.structure.Backbone`."""
    return featurize(b.bb, b.seg, pae=pae, pae_max=pae_max,
                     partner_conf=partner_conf, min_partner_conf=min_partner_conf)
