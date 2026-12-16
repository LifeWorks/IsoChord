"""Binary formats shared by the Python package and the C++ kernels.

coords bin (little endian):
    int32 n
    repeated n times:
        int32 name_len, name bytes (ASCII)
        int32 L
        float32 x[L], y[L], z[L]      (C-alpha, structure-of-arrays)
        char aa[L]                    (BLOSUM62 letters ARNDCQEGHILKMFPSTWYV; others -> 'A')
        char slot[L]                  (unused by 0p; written as 'A')

feat bin:   float32 rows (sum L, dim) in coords order, rows L2-normalised.
tier0 bin:  float32 (n, 512) in coords order.
blocks.tier0.bin / blocks.map.u32: optional float32 (M, 512) rows and uint32 (M,) parent IDs.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .constants import B62_ORDER, DIM, TIER0_DIM

_B62 = set(B62_ORDER)
BLOCK_SUFFIXES = {"block_vecs": ".blocks.tier0.bin", "block_map": ".blocks.map.u32"}


@dataclass
class Entry:
    name: str
    ca: np.ndarray        # (L, 3) float32
    seq: str
    feat: np.ndarray      # (L, 55) float32
    seg: np.ndarray       # (L,) int32
    vec: np.ndarray | None = None   # (512,) float32
    conf: np.ndarray | None = None  # (L,) uint8 confidence bytes (optional)
    block_vecs: np.ndarray | None = None  # (n_blocks, 512) float32 (optional)


def write_coords_bin(path, entries):
    with open(path, "wb") as f:
        f.write(struct.pack("<i", len(entries)))
        for e in entries:
            nm = e.name.encode("ascii")
            if b"\t" in nm or b" " in nm or b"\n" in nm:
                raise ValueError(f"names must not contain whitespace: {e.name!r}")
            L = len(e.ca)
            if len(e.seq) != L:
                raise ValueError(f"{e.name}: seq length {len(e.seq)} != {L}")
            f.write(struct.pack("<i", len(nm)))
            f.write(nm)
            f.write(struct.pack("<i", L))
            ca = np.ascontiguousarray(e.ca, dtype=np.float32)
            for k in range(3):
                f.write(np.ascontiguousarray(ca[:, k]).tobytes())
            f.write("".join(c if c in _B62 else "A" for c in e.seq).encode("ascii"))
            f.write(b"A" * L)


def read_coords_bin(path):
    """List of (name, L, ca (L,3) float32, seq)."""
    out = []
    with open(path, "rb") as f:
        n, = struct.unpack("<i", f.read(4))
        for _ in range(n):
            k, = struct.unpack("<i", f.read(4))
            name = f.read(k).decode()
            L, = struct.unpack("<i", f.read(4))
            xyz = np.frombuffer(f.read(12 * L), np.float32).reshape(3, L).T.copy()
            seq = f.read(L).decode()
            f.read(L)
            out.append((name, L, xyz, seq))
    return out


def write_feat_bin(path, entries):
    with open(path, "wb") as f:
        for e in entries:
            X = np.ascontiguousarray(e.feat, dtype=np.float32)
            if X.ndim != 2 or X.shape[1] != DIM or X.shape[0] != len(e.ca):
                raise ValueError(f"{e.name}: feature shape {X.shape} (expected ({len(e.ca)}, {DIM}))")
            f.write(X.tobytes())


def read_feat_bin(path, lengths, dim: int = DIM):
    raw = np.fromfile(path, np.float32).reshape(-1, dim)
    out, o = [], 0
    for L in lengths:
        out.append(raw[o:o + L])
        o += L
    if o != len(raw):
        raise ValueError(f"{path}: {len(raw)} rows but lengths sum to {o}")
    return out


def write_conf_bin(path, entries):
    with open(path, "wb") as f:
        for e in entries:
            if e.conf is None:
                raise ValueError(f"{e.name}: missing confidence bytes")
            c = np.ascontiguousarray(e.conf, dtype=np.uint8)
            if c.ndim != 1 or c.shape[0] != len(e.ca):
                raise ValueError(f"{e.name}: confidence shape {c.shape} (expected ({len(e.ca)},))")
            f.write(c.tobytes())


def read_conf_bin(path, lengths):
    raw = np.fromfile(path, np.uint8)
    out, o = [], 0
    for L in lengths:
        out.append(raw[o:o + L].copy())
        o += L
    if o != len(raw):
        raise ValueError(f"{path}: {len(raw)} confidence bytes but lengths sum to {o}")
    return out


def write_tier0_bin(path, entries):
    Z = np.stack([np.asarray(e.vec, np.float32) for e in entries])
    if Z.shape[1] != TIER0_DIM:
        raise ValueError(f"tier0 width {Z.shape[1]}")
    np.ascontiguousarray(Z).tofile(path)


def block_sidecars(prefix):
    """Return the two sidecar paths if present, or an empty dict."""
    paths = {key: Path(f"{prefix}{suffix}") for key, suffix in BLOCK_SUFFIXES.items()}
    present = {key: path for key, path in paths.items() if path.is_file()}
    if present and len(present) != len(paths):
        raise ValueError(f"{prefix}: both block vectors and the parent map are required")
    return present


def _write_blocks(prefix, entries):
    paths = {key: Path(f"{prefix}{suffix}") for key, suffix in BLOCK_SUFFIXES.items()}
    if not any(e.block_vecs is not None for e in entries):
        for path in paths.values():
            path.unlink(missing_ok=True)
        return {}
    vectors = []
    for e in entries:
        # A chain without its own blocks participates via its whole-chain vector.
        z = e.block_vecs
        if z is None and e.vec is not None:
            z = np.asarray(e.vec, dtype=np.float32)[None, :]
        z = np.asarray(z, dtype=np.float32)
        if z.ndim != 2 or z.shape[1] != TIER0_DIM or not len(z):
            raise ValueError(f"{e.name}: expected one or more {TIER0_DIM}D block vectors")
        vectors.append(z)
    with paths["block_vecs"].open("wb") as vec_file, paths["block_map"].open("wb") as map_file:
        for i, z in enumerate(vectors):
            z.astype("<f4", copy=False).tofile(vec_file)
            np.full(len(z), i, dtype="<u4").tofile(map_file)
    return paths


def read_blocks(prefix, n_entries):
    """Read block vectors and their parent IDs in storage order."""
    paths = block_sidecars(prefix)
    if not paths:
        return None
    vecs = np.fromfile(paths["block_vecs"], dtype="<f4").reshape(-1, TIER0_DIM)
    parents = np.fromfile(paths["block_map"], dtype="<u4")
    if len(vecs) != len(parents) or np.any(parents >= n_entries):
        raise ValueError(f"{prefix}: invalid block parent map")
    return vecs, parents


def write_pairs_tsv(path, pairs):
    with open(path, "w") as f:
        for q, t in pairs:
            f.write(f"{q}\t{t}\n")


def write_set(prefix, entries, *, require_tier0: bool = False):
    """Write coordinates, features, names and any tier0, confidence or block arrays."""
    prefix = Path(prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    has_t0 = bool(entries) and all(e.vec is not None for e in entries)
    if require_tier0 and not has_t0:
        raise ValueError("all entries must have 512D tier0 vectors")
    paths = dict(coords=Path(f"{prefix}.coords.bin"), feat=Path(f"{prefix}.feat.bin"),
                 names=Path(f"{prefix}.names.txt"))
    write_coords_bin(paths["coords"], entries)
    write_feat_bin(paths["feat"], entries)
    t0p = Path(f"{prefix}.tier0.bin")
    if has_t0:
        write_tier0_bin(t0p, entries)
        paths["tier0"] = t0p
    elif t0p.exists():
        t0p.unlink()
    confp = Path(f"{prefix}.conf.bin")
    has_conf = bool(entries) and all(e.conf is not None for e in entries)
    if bool(entries) and any(e.conf is not None for e in entries) and not has_conf:
        raise ValueError("confidence bytes must either be present for every entry or none")
    if has_conf:
        write_conf_bin(confp, entries)
        paths["conf"] = confp
    elif confp.exists():
        confp.unlink()
    paths.update(_write_blocks(prefix, entries))
    paths["names"].write_text("".join(e.name + "\n" for e in entries))
    return paths


def load_set(prefix):
    """Read back a set written by :func:`write_set`, including optional sidecars."""
    prefix = Path(prefix)
    recs = read_coords_bin(f"{prefix}.coords.bin")
    feats = read_feat_bin(f"{prefix}.feat.bin", [r[1] for r in recs])
    t0p = Path(f"{prefix}.tier0.bin")
    Z = np.fromfile(t0p, np.float32).reshape(-1, TIER0_DIM) if t0p.exists() else None
    confp = Path(f"{prefix}.conf.bin")
    C = read_conf_bin(confp, [r[1] for r in recs]) if confp.exists() else None
    blocks = read_blocks(prefix, len(recs))
    block_vecs = [None] * len(recs)
    if blocks is not None:
        vecs, parents = blocks
        order = np.argsort(parents, kind="stable")
        offsets = np.searchsorted(parents[order], np.arange(len(recs) + 1))
        for i in range(len(recs)):
            if offsets[i] != offsets[i + 1]:
                block_vecs[i] = vecs[order[offsets[i]:offsets[i + 1]]]
    out = []
    for i, ((nm, L, ca, seq), X) in enumerate(zip(recs, feats)):
        out.append(Entry(nm, ca, seq, X, np.zeros(L, np.int32), None if Z is None else Z[i],
                         None if C is None else C[i], block_vecs[i]))
    return out
