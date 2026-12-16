"""Per-residue confidence conversion and AFDB PAE loading for Design-2 search."""
from __future__ import annotations

import json
import math
import re
import warnings
from pathlib import Path

import numpy as np

from .features import featurize
from .pool import domain_vector
from .structure import bfactor_source

try:  # scipy is optional; use it when available, otherwise fall back to math.erf.
    from scipy.special import erf as _erf
except Exception:  # pragma: no cover - depends on optional environment
    _erf = np.vectorize(math.erf, otypes=[float])


def _lddt_of_sigma(sig):
    sig = np.asarray(sig, dtype=np.float64)
    s2 = sig * math.sqrt(2.0)
    with np.errstate(divide="ignore"):
        return (_erf(0.5 / s2) + _erf(1.0 / s2) + _erf(2.0 / s2) + _erf(4.0 / s2)) / 4.0


def _sigma_from_lddt(lddt):
    """Invert the four-threshold lDDT error-function curve by bisection."""
    x = np.clip(np.asarray(lddt, dtype=np.float64), 0.0, 1.0)
    lo = np.full_like(x, 1e-5)
    hi = np.full_like(x, 30.0)
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        too_high = _lddt_of_sigma(mid) > x
        lo = np.where(too_high, mid, lo)
        hi = np.where(too_high, hi, mid)
    return 0.5 * (lo + hi)


def plddt_to_conf(plddt, mode: str = "ramp") -> np.ndarray:
    """Convert AlphaFold pLDDT (0..100) to structural fidelity confidence in [0, 1].

    Modes: ``ramp`` (default; 0 at <=50, 1 at >=80), ``linear``, ``gaussian``
    (Gaussian fidelity from lDDT-inverted pair-distance error), and ``mask50``.
    """
    x = np.asarray(plddt, dtype=np.float32)
    if mode == "ramp":
        out = np.clip((x - 50.0) / 30.0, 0.0, 1.0)
    elif mode == "linear":
        out = np.clip(x / 100.0, 0.0, 1.0)
    elif mode == "gaussian":
        sig = _sigma_from_lddt(np.clip(x / 100.0, 0.0, 1.0))
        # Independent per-residue errors contribute half the pair-distance variance.
        out = np.clip(np.exp(-4.5 * sig * sig / 64.0), 0.0, 1.0)
    elif mode == "mask50":
        out = (x >= 50.0).astype(np.float32)
    else:
        raise ValueError(f"unknown confidence mode {mode!r} (expected ramp|linear|gaussian|mask50)")
    return np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=0.0).astype(np.float32)


def use_plddt_from_file(path, *, assume_model: bool = False) -> bool:
    source = bfactor_source(path)
    if source == "predicted" or (source == "unknown" and assume_model):
        return True
    reason = ("experimental structure" if source == "experimental"
              else "no AFDB or ModelCIF prediction metadata")
    warnings.warn(f"{path}: ignoring B-factors as pLDDT ({reason}). Using C-alpha occupancy for confidence.",
                  stacklevel=2)
    return False


def confidence_from_backbone(backbone, mode: str = "ramp", *, bfactor_is_plddt: bool = False) -> np.ndarray:
    """Return per-residue confidence for a parsed :class:`zerop.structure.Backbone`.

    Experimental structures default to confidence one. Occupancy zero (and partial
    occupancy, when recorded) reduces that fallback confidence. Raw crystallographic
    Pass ``bfactor_is_plddt`` when the backbone's B-factor values encode pLDDT.
    """
    L = len(backbone)
    if bfactor_is_plddt:
        if backbone.bfactor is None:
            raise ValueError(f"{backbone.name}: no C-alpha B-factor values available")
        conf = plddt_to_conf(backbone.bfactor, mode)
    else:
        conf = np.ones(L, dtype=np.float32)
    if backbone.occ is not None:
        occ = np.nan_to_num(np.asarray(backbone.occ, dtype=np.float32), nan=1.0)
        conf = conf * np.clip(occ, 0.0, 1.0)
        conf[occ == 0.0] = 0.0
    return np.clip(conf, 0.0, 1.0).astype(np.float32)


def conf_to_u8(conf) -> np.ndarray:
    """Quantize confidence to the .conf_u8 byte representation (255 -> exactly 1.0)."""
    return np.rint(np.clip(np.asarray(conf, dtype=np.float32), 0.0, 1.0) * 255.0).astype(np.uint8)


def load_pae_json(path, *, symmetric: bool = True) -> np.ndarray:
    """Read an AFDB-style PAE JSON file as (L, L) float32, symmetrized by default."""
    with open(path) as fh:
        obj = json.load(fh)
    if isinstance(obj, list):
        if len(obj) != 1 or not isinstance(obj[0], dict):
            raise ValueError(f"{path}: expected a one-item AFDB PAE JSON list")
        obj = obj[0]
    key = "predicted_aligned_error" if "predicted_aligned_error" in obj else "pae"
    if key not in obj:
        raise ValueError(f"{path}: missing predicted_aligned_error")
    pae = np.asarray(obj[key], dtype=np.float32)
    if pae.ndim != 2 or pae.shape[0] != pae.shape[1]:
        raise ValueError(f"{path}: PAE matrix shape {pae.shape} is not square")
    return 0.5 * (pae + pae.T) if symmetric else pae


def chop_pae_blocks(plddt, pae, *, pae_max: float = 10.0, min_plddt: float = 50.0,
                    min_len: int = 35) -> list[np.ndarray]:
    """Return disjoint greedy PAE cliques, each in ascending residue order."""
    plddt = np.asarray(plddt)
    pae = np.asarray(pae, dtype=np.float32)
    if plddt.ndim != 1 or pae.shape != (len(plddt), len(plddt)):
        raise ValueError("expected one pLDDT per residue and an (L, L) PAE matrix")
    if min_len < 1:
        raise ValueError("min_len must be positive")
    kept = np.flatnonzero(plddt >= min_plddt)
    if len(kept) < min_len:
        return []
    kept_pae = pae[np.ix_(kept, kept)]
    adj = 0.5 * (kept_pae + kept_pae.T) <= pae_max
    remaining = np.ones(len(kept), dtype=bool)
    remaining_count = len(kept)
    order = np.argsort(-adj.sum(axis=1), kind="stable")
    blocks = []
    for seed in order:
        if remaining_count < min_len:
            break
        if not remaining[seed]:
            continue
        candidates = remaining & adj[seed]
        candidates[seed] = False
        block = [seed]
        for node in order[candidates[order]]:
            if candidates[node]:
                block.append(node)
                candidates &= adj[node]
                candidates[node] = False
        if len(block) >= min_len:
            remaining[block] = False
            remaining_count -= len(block)
            blocks.append(kept[np.sort(block)])
        else:
            remaining[seed] = False
            remaining_count -= 1
    return blocks


def pae_block_vectors(bb, seg, plddt, pae, *, pae_max: float = 10.0, min_plddt: float = 50.0,
                      min_len: int = 35, pae_gate: float | None = None) -> tuple[np.ndarray, list[np.ndarray]]:
    """Pool one vector per PAE block, or one whole-chain vector with an empty block list."""
    blocks = chop_pae_blocks(plddt, pae, pae_max=pae_max, min_plddt=min_plddt, min_len=min_len)
    bb, seg, pae = np.asarray(bb), np.asarray(seg), np.asarray(pae, dtype=np.float32)
    if len(bb) != len(pae) or seg.shape != (len(bb),):
        raise ValueError("backbone, segments and PAE must have matching residue counts")
    if not blocks:
        features = featurize(bb, seg) if pae_gate is None else featurize(bb, seg, pae=pae, pae_max=pae_gate)
        return domain_vector(features, seg)[None, :], blocks
    vectors = []
    for idx in blocks:
        breaks = (np.diff(idx) != 1) | (np.diff(seg[idx]) != 0)
        block_seg = np.cumsum(np.r_[False, breaks], dtype=np.int32)
        if pae_gate is None:
            features = featurize(bb[idx], block_seg)
        else:
            features = featurize(bb[idx], block_seg, pae=pae[np.ix_(idx, idx)], pae_max=pae_gate)
        vectors.append(domain_vector(features, block_seg))
    return np.stack(vectors), blocks


_AFDB_RE = re.compile(r"^AF-([A-Za-z0-9_]+)-F\d+-model(?:_v\d+)?$")


def pae_path_for_structure(structure_path, pae_dir) -> Path:
    """Resolve the PAE JSON corresponding to a structure path or AFDB model stem."""
    pae_dir = Path(pae_dir)
    stem = Path(structure_path).name
    low = stem.lower()
    for suf in (".pdb.gz", ".ent.gz", ".pdb", ".ent", ".cif.gz", ".mmcif.gz", ".cif", ".mmcif"):
        if low.endswith(suf):
            stem = stem[:-len(suf)]
            break
    else:
        stem = Path(stem).stem
    candidates = [stem]
    m = _AFDB_RE.match(stem)
    if m:
        candidates.insert(0, m.group(1))
    for st in candidates:
        p = pae_dir / f"{st}.json"
        if p.is_file():
            return p
    if m:
        acc = m.group(1)
        for version in (6, 4):
            p = pae_dir / f"AF-{acc}-F1-predicted_aligned_error_v{version}.json"
            if p.is_file():
                return p
        matches = sorted(pae_dir.glob(f"AF-{acc}-F1-predicted_aligned_error*.json"))
        if matches:
            return matches[0]
    raise FileNotFoundError(f"no PAE JSON for structure stem {stem!r} in {pae_dir}")
