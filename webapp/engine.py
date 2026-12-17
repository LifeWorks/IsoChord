"""Fast multi-database 0p search and pairwise alignment engine backed by sw_fast_0p_mmap.

Zero learned neural weights, zero corpus descriptor statistics, zero RAM preload of gallery
coordinates: each gallery is opened via OS mmap (.meta, .aa, .ca) so SCOPe40 (152 MB),
CATH S40 (374 MB), and larger AFDB galleries share one identical code path.
"""
from __future__ import annotations

import base64
import bisect
import collections
import functools
import gzip
import hashlib
import http.client
import io
import json
import math
import mmap
import os
import re
import ssl
import struct
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
import zlib
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from zerop import calibrate as cal
from zerop import confidence as conf_mod
from zerop import features as F
from zerop import io as zio
from zerop import pool
from zerop import structure as S
from zerop.constants import B62_ORDER

QUERY = "__query__"
TARGET = "__target__"
ONE_TO_THREE = {v: k for k, v in S.THREE_TO_ONE.items()}
_B62_ARR = list(B62_ORDER)

_DB_HDR_FMT = "<8sIIIIQIIQ16s"
_DB_HDR_SIZE = struct.calcsize(_DB_HDR_FMT)  # 64 bytes
_DOM_REC_FMT = "<QIHHIIII"
_DOM_REC_SIZE = struct.calcsize(_DOM_REC_FMT)  # 32 bytes
_CA_D16_MAGIC = b"0PCAD16\x00"
_CA_D16_FLAG_META_CRC32 = 1
_CA_D16_HDR_FMT = "<8sIIQdQIIQQ"
_CA_D16_HDR_SIZE = struct.calcsize(_CA_D16_HDR_FMT)  # 64 bytes
_CA_D16_JUMP_FMT = "<QfffI"
_CA_D16_JUMP_SIZE = struct.calcsize(_CA_D16_JUMP_FMT)  # 24 bytes


def _ca_d16_quant_scalar(f: float, scale: float) -> int:
    if not math.isfinite(f):
        return 0
    s = float(f) * scale
    if not math.isfinite(s) or abs(s) >= 4e18:
        return 0
    return int(round(s))


def _ca_d16_quant_anchor(anchor: np.ndarray, scale: float) -> np.ndarray:
    return np.array([_ca_d16_quant_scalar(float(x), scale) for x in anchor], dtype=np.int64)

# --------------------------------------------------------------------------- structure IDs
# One text box accepts either an RCSB PDB ID or an AlphaFold DB / UniProt accession:
#   5XWY, 5xwy, 6E9E:A, 6E9E_A, 6E9E-A, "6E9E A"            -> RCSB PDB (optional chain)
#   A0A7C5SD50, P02185, AF-A0A7C5SD50-F1, AF-P02185-F1-model_v4 -> AlphaFold DB
#   Pasted links also work: https://www.rcsb.org/structure/5XWY, https://alphafold.ebi.ac.uk/entry/P02185
_PDB_ID_RE = re.compile(r"^([0-9][A-Za-z0-9]{3})(?:(?:\s*[:_.\-]\s*|\s+)([A-Za-z0-9]{1,4}))?$")
# Official UniProtKB accession pattern (https://www.uniprot.org/help/accession_numbers)
_UNIPROT = r"(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})"
_AFDB_RE = re.compile(
    rf"^(?:AF-)?({_UNIPROT})(?:-F(\d+))?(?:-model_v\d+)?(?:\.(?:cif|pdb|bcif))?$", re.I
)


MAX_STRUCTURE_ID_LEN = 200


def normalize_structure_id(raw: str) -> str:
    """Reduce a pasted ID or URL to the bare ID token.

    Strips whitespace, any query string or fragment, and for URLs / paths picks the last path
    segment that looks like a PDB or AlphaFold ID (``.../structure/5XWY``, ``.../entry/P02185``,
    ``.../uniprotkb/P02185/entry``). Values without ``/`` are returned stripped and unchanged.
    """
    value = (raw or "").strip()[:MAX_STRUCTURE_ID_LEN]
    if "/" not in value:
        return value
    value = re.split(r"[?#]", value, maxsplit=1)[0].strip()
    segs = [x for x in value.split("/") if x]
    for seg in reversed(segs):
        seg = urllib.parse.unquote(seg).strip()
        seg = re.sub(r"\.(?:cif|mmcif|pdb|ent|bcif)(?:\.gz)?$", "", seg, flags=re.I)
        if _PDB_ID_RE.fullmatch(seg) or _AFDB_RE.fullmatch(seg):
            return seg
    return segs[-1] if segs else ""


def classify_structure_id(raw: str) -> tuple[str, str, str | None]:
    """Classify a unified structure ID as ("pdb", id, chain) or ("afdb", accession, None).

    PDB IDs are returned lower-case; UniProt accessions upper-case. Pasted RCSB / AlphaFold DB
    URLs are accepted (see ``normalize_structure_id``). Raises ValueError for anything that is
    neither, with a message suitable for end users.
    """
    value = normalize_structure_id(raw)
    m = _PDB_ID_RE.fullmatch(value)
    if m:
        return "pdb", m.group(1).lower(), (m.group(2) or None)
    m = _AFDB_RE.fullmatch(value)
    if m:
        return "afdb", m.group(1).upper(), None
    raise ValueError(
        "Enter a 4-character PDB ID (e.g. 5XWY or 6E9E:A), a UniProt / AlphaFold accession "
        "(e.g. A0A7C5SD50, P02185, or AF-P02185-F1), or paste an RCSB / AlphaFold DB link"
    )


def split_afdb_model_id(raw: str) -> tuple[str, int]:
    """Return the canonical UniProt accession and AlphaFold fragment number for an AFDB ID."""
    m = _AFDB_RE.fullmatch(normalize_structure_id(raw))
    if not m:
        raise ValueError("AlphaFold / UniProt accession must look like P02185 or A0A7C5SD50")
    return m.group(1).upper(), int(m.group(2) or 1)


class _TTLCache:
    """Small thread-safe LRU cache with a time-to-live, for downloaded RCSB / AlphaFold DB files.

    Preset clicks fetch the same few entries over and over; caching them keeps repeat requests
    instant and avoids hammering (or being rate-limited by) RCSB and EBI during traffic spikes.
    """

    def __init__(self, maxsize: int = 64, ttl_s: float = 900.0):
        self.maxsize = maxsize
        self.ttl_s = ttl_s
        self._data: "collections.OrderedDict[tuple, tuple[float, object]]" = collections.OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: tuple):
        with self._lock:
            return self._get_locked(key)

    def _get_locked(self, key: tuple):
        hit = self._data.get(key)
        if hit is None:
            return None
        if time.monotonic() - hit[0] >= self.ttl_s:
            del self._data[key]
            return None
        self._data.move_to_end(key)
        return hit[1]

    def put(self, key: tuple, value) -> None:
        with self._lock:
            self._data[key] = (time.monotonic(), value)
            self._data.move_to_end(key)
            while len(self._data) > self.maxsize:
                self._data.popitem(last=False)

    def discard(self, key: tuple) -> None:
        with self._lock:
            self._data.pop(key, None)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()


FETCH_CACHE = _TTLCache(
    maxsize=int(os.environ.get("ZEROP_FETCH_CACHE_SIZE", "128")),
    ttl_s=float(os.environ.get("ZEROP_FETCH_CACHE_TTL_S", "7200")),
)


# --------------------------------------------------------------------------- conformal recall control
# Stage-1 conformal risk control (CRC) cutoffs on the whole-chain 512D cosine C1, copied verbatim
# from the audited paper receipt (Boger & Doudna, bioRxiv 2026, Supplementary Table S4c(i);
# receipt_m20_sva_conformal.json -> conformal.stage1_invariant_carried_over). Each value is the
# mean lambda over 20 fold-disjoint calibration splits (all 20/20 certified) for the primary
# unclipped C1 procedure (fold-cluster loss units, k_min = 0, k_max = gallery size). C1 does not
# depend on the Stage-2 score offset, so these cutoffs hold for every Stage-2 scoring profile.
#
# Keys are the inclusive hierarchy level the miss-rate bound applies to. On CATH S40, "Fold" is
# the Topology (C.A.T) level and "Superfamily" is the Homologous superfamily (C.A.T.H) level.
# The app filters with the Fold/Topology cutoff: it is the lowest (most inclusive) cutoff, so
# the admitted set contains the Superfamily/Homology set and both recall bounds hold.
CONFORMAL_STAGE1_LAMBDA: dict[str, dict[str, dict[float, float]]] = {
    "scope": {
        # SCOPe40, 11,210 candidates/query exhaustive
        "Fold": {0.10: 0.6401634126901626, 0.20: 0.7000319093465805, 0.30: 0.7352056980133057},
        "Superfamily": {0.10: 0.6563163995742798, 0.20: 0.7155617833137512},
    },
    "cath": {
        # CATH S40, 30,743 candidates/query exhaustive
        "Fold": {0.10: 0.6362089455127716, 0.20: 0.6949763745069504, 0.30: 0.7319981962442398},
        "Superfamily": {0.10: 0.6961553782224655, 0.20: 0.7480547726154327},
    },
}
# Mean fold-cluster miss rate (cFNR) observed on held-out clusters at each cutoff (S4c(i)).
CONFORMAL_STAGE1_CFNR = {
    "scope": {0.10: 0.0970, 0.20: 0.1933, 0.30: 0.2938},
    "cath": {0.10: 0.1038, 0.20: 0.2105, 0.30: 0.3092},
}
CONFORMAL_ALPHAS: tuple[float, ...] = (0.10, 0.20)   # operating points offered in the web UI
DEFAULT_ALPHA = 0.10
P_CONFIDENT = 0.50        # calibrated P(Fold) / P(Topology) needed to count as a high-confidence hit
DISPLAY_CAP = 200         # never send more than this many hits to the browser
FALLBACK_SHOW = 50        # rows shown when no hit reaches P_CONFIDENT (or calibration is unavailable)
STAGE1_MIN_K = FALLBACK_SHOW  # always score the nearest Stage-1 neighbours so the table is never blank
# Stage 1 always runs at the widest offered cutoff (alpha = 0.10, 90% recall). Every narrower
# operating point is an exact subset of that run, so the browser can switch 90% <-> 80% without
# another search.
ALPHA_WIDE = min(CONFORMAL_ALPHAS)
SEARCH_CACHE_SIZE = int(os.environ.get("ZEROP_SEARCH_CACHE_SIZE", "128"))
SEARCH_CACHE_TTL_S = float(os.environ.get("ZEROP_SEARCH_CACHE_TTL_S", "3600"))


def alpha_key(alpha: float) -> str:
    return f"{float(alpha):.2f}"


def select_conformal_hits(
    rows: list[tuple[str, dict]],
    stage1: dict[str, float],
    probs: dict[str, tuple[float, float, float]] | None,
    lam: float,
    cap: int,
    min_k: int = STAGE1_MIN_K,
) -> dict:
    """Pick the hits shown at one conformal cutoff from a wider Stage-1 run.

    ``rows`` are all Stage-2 scored candidates of the widest run, best score first. The pool for
    cutoff ``lam`` is what a native run at ``lam`` would have admitted: every candidate whose
    Stage-1 cosine reaches ``lam`` plus the ``min_k`` nearest candidates by cosine. With calibrated
    probabilities (``probs``), all conformal hits with P >= P_CONFIDENT are kept (up to ``cap``).
    If fewer than FALLBACK_SHOW qualify, the best remaining conformal candidates (P < P_CONFIDENT,
    "borderline") fill the list up to FALLBACK_SHOW rows.
    """
    lam32 = float(np.float32(lam))   # float32 kernel cosines: compare at float32 precision
    cos = lambda sid: stage1.get(sid, lam32)   # noqa: E731  (missing cosine: treat as admitted)
    nearest = {sid for sid, _ in sorted(rows, key=lambda r: -cos(r[0]))[: max(0, min_k)]}
    pool_rows = [(sid, row) for sid, row in rows if cos(sid) >= lam32 or sid in nearest]
    passing = [(sid, row) for sid, row in pool_rows if cos(sid) >= lam32]
    if probs is not None:
        confident = [(sid, row) for sid, row in passing if probs[sid][2] >= P_CONFIDENT]
        n_confident = len(confident)
        if confident:
            chosen = confident[:cap]
            room = min(cap, FALLBACK_SHOW) - len(chosen)
            borderline = [(sid, row) for sid, row in passing if probs[sid][2] < P_CONFIDENT][: max(0, room)]
            selection = "confident_borderline" if borderline else "confident"
            chosen = chosen + borderline
        elif passing:
            selection, chosen = "conformal_top", passing[: min(cap, FALLBACK_SHOW)]
        else:
            selection, chosen = "nearest", pool_rows[: min(cap, FALLBACK_SHOW)]
        n_high = sum(1 for sid, _ in chosen if probs[sid][2] >= P_CONFIDENT)
    else:
        n_confident = n_high = None
        if passing:
            selection, chosen = "uncalibrated", passing[: min(cap, FALLBACK_SHOW)]
        else:
            selection, chosen = "nearest", pool_rows[: min(cap, FALLBACK_SHOW)]
    return dict(
        selection=selection,
        sids=[sid for sid, _ in chosen],
        n_stage1=len(pool_rows),
        n_conformal=len(passing),
        n_confident=n_confident,
        n_high_confidence=n_high,
    )


def conformal_operating_point(kind: str, alpha: float) -> dict:
    """Return the Stage-1 cutoff for a gallery kind and risk level (galleries other than
    SCOPe/CATH reuse the SCOPe40 cutoff, which is reported as transferred)."""
    a = min(CONFORMAL_ALPHAS, key=lambda x: abs(x - float(alpha)))
    if abs(a - float(alpha)) > 1e-6:
        raise ValueError(f"alpha must be one of {', '.join(f'{x:.2f}' for x in CONFORMAL_ALPHAS)}")
    table = "cath" if kind == "cath" else "scope"
    return dict(
        alpha=a,
        recall_target=round(1.0 - a, 2),
        stage1_lambda=CONFORMAL_STAGE1_LAMBDA[table]["Fold"][a],
        level="Topology" if table == "cath" else "Fold",
        calibrated_on="CATH S40" if table == "cath" else "SCOPe40",
        transferred=kind not in ("scope", "cath"),
        heldout_cfnr=CONFORMAL_STAGE1_CFNR[table][a],
        reference="Boger & Doudna, bioRxiv 2026, Supplementary Table S4c",
    )


@dataclass
class ChainInput:
    name: str
    bb: np.ndarray        # (L, 3, 3) float32 N, CA, C
    seq: str
    seg: np.ndarray       # (L,) int32
    pdb: str              # PDB text for 3Dmol rendering
    labels: list[str]
    conf: np.ndarray | None = None  # (L,) uint8 non-unit pLDDT confidence, or None for unit confidence


def _kabsch(P: np.ndarray, Q: np.ndarray):
    pc, qc = P.mean(0), Q.mean(0)
    H = (P - pc).T @ (Q - qc)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = (Vt.T * [1.0, 1.0, d]) @ U.T
    return R, qc - R @ pc


def _d0(L: int) -> float:
    return max(0.5, 1.24 * np.cbrt(max(L, 19) - 15) - 1.8)


def superpose(qca: np.ndarray, tca: np.ndarray, path: list[tuple[int, int]]):
    """TM-align-style iterative superposition on the fixed 0p alignment path."""
    n = len(path)
    if n < 3:
        return None
    qi = np.fromiter((p[0] for p in path), dtype=np.int32, count=n)
    ti = np.fromiter((p[1] for p in path), dtype=np.int32, count=n)
    P, Q = tca[ti].astype(np.float64), qca[qi].astype(np.float64)
    d0 = _d0(min(len(qca), len(tca)))
    best = (-1.0, None)
    seeds = [np.arange(n)]
    for frac in (2, 4):
        w = max(4, n // frac)
        for s in range(0, max(1, n - w + 1), max(1, w // 2)):
            seeds.append(np.arange(s, min(n, s + w)))
    for sel in seeds:
        if len(sel) < 3:
            continue
        for _ in range(20):
            R, t = _kabsch(P[sel], Q[sel])
            d = np.linalg.norm(P @ R.T + t - Q, axis=1)
            score = float((1.0 / (1.0 + (d / d0) ** 2)).sum())
            if score > best[0]:
                best = (score, (R, t))
            cut = d0 + 0.5
            new = np.where(d < cut)[0]
            while len(new) < 3 and cut < 50:
                cut += 0.5
                new = np.where(d < cut)[0]
            if len(new) < 3 or np.array_equal(new, sel):
                break
            sel = new
    R, t = best[1]
    d = np.linalg.norm(P @ R.T + t - Q, axis=1)

    def tm(L: int) -> float:
        return float((1.0 / (1.0 + (d / _d0(L)) ** 2)).sum() / L)

    core = d < 5.0
    return dict(
        R=R.tolist(),
        t=t.tolist(),
        tm_query=tm(len(qca)),
        tm_target=tm(len(tca)),
        rmsd=float(np.sqrt((d ** 2).mean())),
        rmsd_core=float(np.sqrt((d[core] ** 2).mean())) if core.any() else None,
        n_core=int(core.sum()),
        dist=[round(float(x), 2) for x in d],
    )


def alignment_strings(qseq: str, tseq: str, path: list[tuple[int, int]]):
    if not path:
        return dict(q="", t="", mid="", q_start=0, t_start=0)
    qa, ta, mid = [], [], []
    pi, pj = path[0]
    for k, (i, j) in enumerate(path):
        if k:
            for x in range(pi + 1, i):
                qa.append(qseq[x]); ta.append("-"); mid.append(" ")
            for y in range(pj + 1, j):
                qa.append("-"); ta.append(tseq[y]); mid.append(" ")
        qa.append(qseq[i]); ta.append(tseq[j])
        mid.append("|" if qseq[i] == tseq[j] else " ")
        pi, pj = i, j
    return dict(q="".join(qa), t="".join(ta), mid="".join(mid), q_start=path[0][0], t_start=path[0][1])


def ca_to_pdb(ca: np.ndarray, seq: str, chain_id: str = "A", bfactors=None) -> str:
    """Synthesize a clean CA-only PDB string directly from mmap'd coordinates.

    ``bfactors`` (one value per residue) fills the B-factor column, e.g. pLDDT for predicted
    chains. Without it the column is 0.00, which never reads as pLDDT (see
    ``_extract_plddt_conf``): a constant placeholder such as 50.00 would decode to zero
    confidence for every residue when the caller treats B-factors as pLDDT.
    """
    if bfactors is None:
        bvals = np.zeros(len(seq), dtype=np.float64)
    else:
        bvals = np.nan_to_num(np.asarray(bfactors, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        if bvals.shape != (len(seq),):
            raise ValueError(f"ca_to_pdb: expected {len(seq)} B-factors, got {bvals.shape}")
        bvals = np.clip(bvals, 0.0, 999.99)
    lines = []
    for idx, (xyz, aa, b) in enumerate(zip(ca, seq, bvals), 1):
        res3 = ONE_TO_THREE.get(aa, "ALA")
        lines.append(
            f"ATOM  {idx:5d}  CA  {res3:3s} {chain_id:1s}{idx:4d}    "
            f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00{b:6.2f}           C  "
        )
    lines.append("END")
    return "\n".join(lines) + "\n"


def _extract_chain_pdb_from_text(text: str, filename: str, chain: str | None) -> str:
    """Return a clean single-chain PDB string for 3Dmol rendering (renumbered 1..L)."""
    if S.is_cif_path(filename):
        import gemmi
        st = gemmi.read_structure_string(text)
        if not len(st):
            return ""
        entity_types = {e.name: e.entity_type for e in st.entities}
        subchain_types = {sub: e.entity_type for e in st.entities for sub in e.subchains}
        model = st[0]
        target_ch = None
        for ch in model:
            if chain is None or ch.name == chain:
                target_ch = ch
                break
        if target_ch is None:
            return ""
        lines = []
        serial = 1
        resi = 0
        for r in target_ch:
            atoms = {a.name for a in r}
            if "CA" not in atoms:
                continue
            if r.het_flag == "H":
                if r.name != "MSE":
                    continue
                entity_type = entity_types.get(r.entity_id, subchain_types.get(r.subchain, r.entity_type))
                if entity_type == gemmi.EntityType.Unknown:
                    if r.label_seq is None and not {"N", "CA", "C"} <= atoms:
                        continue
                elif entity_type != gemmi.EntityType.Polymer:
                    continue
            resname = "MET" if r.name == "MSE" else r.name[:3]
            resi += 1
            seen = {}
            for a in r:
                if a.name not in seen or a.occ > seen[a.name].occ:
                    seen[a.name] = a
            for aname, a in seen.items():
                el = a.element.name if a.element else aname[0]
                an = f" {aname:<3s}" if len(aname) < 4 else aname[:4]
                lines.append(
                    f"ATOM  {serial:5d} {an} {resname:>3s} A{resi:4d}    "
                    f"{a.pos.x:8.3f}{a.pos.y:8.3f}{a.pos.z:8.3f}{a.occ:6.2f}{a.b_iso:6.2f}          {el:>2s}  "
                )
                serial += 1
        lines.append("END")
        return "\n".join(lines) + "\n"

    # PDB text: filter first model + chosen chain, renumber residues 1..L to match path indices
    lines = []
    seen_model = False
    residues: dict[tuple[str, str, str, str], dict[str, tuple[float, str]]] = {}
    for line in text.splitlines():
        rec = line[:6]
        if rec.startswith("MODEL"):
            if seen_model:
                break
            seen_model = True
            continue
        if rec.startswith("ENDMDL"):
            break
        resname = line[17:20]
        if (rec != "ATOM  " and (rec != "HETATM" or resname != "MSE")) or len(line) < 54:
            continue
        ch = line[21]
        if chain is not None and ch != chain:
            continue
        atom = line[12:16].strip()
        try:
            occ = float(line[54:60])
        except ValueError:
            occ = 1.0
        key = (ch, line[22:26], line[26], rec)
        atoms = residues.setdefault(key, {})
        if atom not in atoms or occ > atoms[atom][0]:
            atoms[atom] = (occ, line)
    serial = 1
    resi = 0
    for (ch, *_), atoms in residues.items():
        if "CA" not in atoms:
            continue
        if chain is None:
            chain = ch
        if ch != chain:
            continue
        resi += 1
        for _, line in atoms.values():
            resname = "MET" if line[17:20] == "MSE" else line[17:20]
            lines.append(f"ATOM  {serial:5d}{line[11:16]} {resname} A{resi:4d} {line[27:]}")
            serial += 1
    lines.append("END")
    return "\n".join(lines) + "\n"


_TMP_NAME_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")


def _structure_temp_name(filename: str) -> str:
    """Safe basename for writing decoded structure ``text`` under its original filename.

    The basename is kept because ``zerop.structure.bfactor_source`` reads prediction hints from
    it (for example AlphaFold DB ``AF-...`` files whose header lines were stripped). The text
    is already decompressed, so a trailing ``.gz`` is dropped, and a name without a structure
    suffix gets ``.pdb`` (the parser default).
    """
    base = _TMP_NAME_UNSAFE.sub("_", Path(str(filename or "").replace("\\", "/")).name).lstrip(".")
    if base.lower().endswith(".gz"):
        base = base[:-3]
    base = base[-120:].lstrip(".") or "upload.pdb"
    if not base.lower().endswith(S.STRUCT_SUFFIXES):
        base += ".pdb"
    return base


def _with_structure_tempfile(text: str, filename: str, fn):
    """Write ``text`` to a private temp dir under its sanitized original name and call ``fn(path)``."""
    with tempfile.TemporaryDirectory(prefix="zerop_in_") as td:
        tmp = Path(td) / _structure_temp_name(filename)
        tmp.write_text(text)
        return fn(tmp)


def list_chains_from_text(text: str, filename: str) -> list[tuple[str, int]]:
    bb = _with_structure_tempfile(text, filename, lambda tmp: S.read_structure(tmp, name="query"))
    counts: dict[str, int] = {}
    for c in bb.chains:
        counts[c] = counts.get(c, 0) + 1
    return list(counts.items())


def _extract_plddt_conf(bb: S.Backbone, *, bfactor_is_plddt: bool) -> np.ndarray | None:
    """Return non-unit (L,) uint8 pLDDT confidence bytes, or None when unit/unavailable."""
    if not bfactor_is_plddt or bb.bfactor is None:
        return None
    bf = np.asarray(bb.bfactor, dtype=np.float32)
    finite = bf[np.isfinite(bf)]
    if finite.size == 0 or float(finite.max()) <= 0.0:
        return None
    # pLDDT lives in [0, 100] (or [0, 1]); anything outside is a crystallographic B-factor.
    if float(finite.min()) < 0.0 or float(finite.max()) > 100.0:
        return None
    if float(finite.max()) <= 1.0:
        bf = bf * 100.0
    conf = conf_mod.plddt_to_conf(bf, mode="ramp")
    if bb.occ is not None:
        occ = np.nan_to_num(np.asarray(bb.occ, dtype=np.float32), nan=1.0)
        conf = conf * np.clip(occ, 0.0, 1.0)
        conf[occ == 0.0] = 0.0
    u8 = conf_mod.conf_to_u8(conf)
    return u8 if bool(np.any(u8 != 255)) else None


def parse_chain_text(
    text: str,
    filename: str,
    chain: str | None,
    name: str,
    *,
    bfactor_is_plddt: bool | None = None,
) -> ChainInput:
    """Parse one chain of an uploaded or fetched structure.

    ``bfactor_is_plddt``: True for sources known to carry pLDDT (AlphaFold DB fetches, predicted
    remote databases), False for sources known not to (RCSB, experimental galleries), and None
    to auto-detect from the file itself: only AlphaFold / ModelCIF metadata or an AlphaFold-style
    filename count (``zerop.structure.bfactor_source``); experimental headers always win and
    files without prediction metadata stay unweighted.
    """
    def _read(tmp: Path):
        b = S.read_structure(tmp, name=name)
        return b, (S.bfactor_source(tmp) == "predicted") if bfactor_is_plddt is None else bool(bfactor_is_plddt)

    bb, bfactor_is_plddt = _with_structure_tempfile(text, filename, _read)
    if chain is not None:
        bb = bb.select_chain(chain)
    else:
        chains = S.list_chains(bb)
        if len(chains) > 1:
            chain = chains[0]
            bb = bb.select_chain(chain)
        elif chains:
            chain = chains[0]
    if len(bb) < 5:
        raise ValueError(f"chain has only {len(bb)} CA residues (minimum 5)")
    pdb_text = _extract_chain_pdb_from_text(text, _structure_temp_name(filename), chain)
    # ChainInput.pdb is what a remote backend re-parses (with query.conf_u8 checked against its
    # length), so it must hold exactly the residues featurized here.
    n_ca = len({ln[17:27] for ln in pdb_text.splitlines() if ln.startswith("ATOM") and ln[12:16].strip() == "CA"})
    if n_ca != len(bb):
        pdb_text = ca_to_pdb(bb.ca, bb.seq, bfactors=bb.bfactor)
    labels = [f"{i}" for i in range(1, len(bb) + 1)]
    conf = _extract_plddt_conf(bb, bfactor_is_plddt=bool(bfactor_is_plddt))
    return ChainInput(name=name, bb=bb.bb, seq=bb.seq, seg=bb.seg, pdb=pdb_text, labels=labels, conf=conf)


class MmapGallery:
    """Zero-RAM-preload reader for one 0PDBv4 mmap database (SCOPe40, CATH S40, or AFDB50)."""

    def __init__(self, spec: dict):
        self.id: str = spec["id"]
        self.label: str = spec["label"]
        self.kind: str = spec.get("kind", "generic")  # scope | cath | afdb | generic
        self.description: str = spec.get("description", "")
        self.prefix = Path(spec["prefix"])
        # "sva_table" names the panel/weight (e.g. scope_aa14). The default (MIT --rescore3d)
        # table and its paper-v1 *_legacy twin are both loaded; the engine picks by 3D score.
        self.sva_table: str | None = spec.get("sva_table")
        self.sva = cal.SVALookup(self.sva_table, mode="mit") if self.sva_table else None
        self.sva_legacy = cal.SVALookup(self.sva_table, mode="legacy") if self.sva_table else None
        self.default_topk: int = int(spec.get("default_topk", 1000))
        self.stage1_max_k: int = max(0, int(spec.get("stage1_max_k", 0)))
        # Predicted galleries ship per-residue pLDDT confidence as <prefix>.conf_u8; searches
        # against them are confidence-weighted by default (like the remote predicted DBs).
        self.has_conf: bool = Path(f"{self.prefix}.conf_u8").is_file()

        self._f_meta = self._m_meta = None
        self._f_aa = self._m_aa = None
        self._f_ca = self._m_ca = None
        ca_d16_path = Path(f"{self.prefix}.ca_d16")
        opened_d16_ext = ca_d16_path.exists()
        ca_path = ca_d16_path if opened_d16_ext else Path(f"{self.prefix}.ca")
        self._ca_path = ca_path
        self._open_mmaps()

        hdr = struct.unpack_from(_DB_HDR_FMT, self._m_meta, 0)
        if not hdr[0].startswith(b"0PDBv4"):
            raise ValueError(f"Invalid 0p mmap header in {self.prefix}.meta")
        self.n_doms = int(hdr[1])
        self.n_alignable = int(hdr[2])
        self.dim = int(hdr[3])
        self.tier0_dim = int(hdr[4])
        self.total_res = int(hdr[5])
        self.max_L = int(hdr[6])
        hash_cap = int(hdr[7])

        doms_off = _DB_HDR_SIZE
        names_off = doms_off + self.n_doms * _DOM_REC_SIZE + hash_cap * 8
        self.records: dict[str, tuple[int, int]] = {}  # sid -> (res_off, L)
        self._dom_ids: dict[str, int] = {}
        for i in range(self.n_doms):
            res_off, name_off, name_len, L, flags, _, _, _ = struct.unpack_from(
                _DOM_REC_FMT, self._m_meta, doms_off + i * _DOM_REC_SIZE
            )
            nm = self._m_meta[names_off + name_off : names_off + name_off + name_len].decode("ascii")
            self.records[nm] = (int(res_off), int(L))
            self._dom_ids[nm] = i

        self._ca_is_d16 = False
        self._ca_scale = 1000.0
        self._ca_anchors_off = _CA_D16_HDR_SIZE
        self._ca_deltas_off = 0
        self._ca_jump_idx: list[int] = []
        self._ca_jump_xyz: list[tuple[float, float, float]] = []
        has_d16_magic = len(self._m_ca) >= _CA_D16_HDR_SIZE and self._m_ca[:8] == _CA_D16_MAGIC
        if opened_d16_ext and not has_d16_magic:
            raise ValueError(f"Missing 0PCAD16 magic in {ca_path}")
        if has_d16_magic:
            _, ver, c_ndoms, c_tres, c_scale, c_njumps, c_flags, _, c_rsv0, _ = struct.unpack_from(
                _CA_D16_HDR_FMT, self._m_ca, 0
            )
            if (
                ver not in (1, 2)
                or c_ndoms != self.n_doms
                or c_tres != self.total_res
                or not math.isfinite(c_scale)
                or c_scale <= 0.0
            ):
                raise ValueError(f"Invalid 0PCAD16 header in {ca_path}")
            if (c_flags & _CA_D16_FLAG_META_CRC32) != 0:
                doms_crc = zlib.crc32(
                    memoryview(self._m_meta)[doms_off : doms_off + self.n_doms * _DOM_REC_SIZE]
                ) & 0xFFFFFFFF
                if c_rsv0 != doms_crc:
                    raise ValueError(f"0PCAD16 DomRec CRC32 mismatch in {ca_path}")
            self._ca_is_d16 = True
            self._ca_scale = float(c_scale)
            self._ca_deltas_off = _CA_D16_HDR_SIZE + self.n_doms * 12
            jumps_off = (self._ca_deltas_off + self.total_res * 6 + 7) & ~7
            need = jumps_off + c_njumps * _CA_D16_JUMP_SIZE
            if ver == 2:
                need += (self.total_res + 7) // 8
            if len(self._m_ca) < need:
                raise ValueError(f"Truncated 0PCAD16 file {ca_path}")
            prev_gidx = -1
            for j in range(c_njumps):
                gidx, jx, jy, jz, _ = struct.unpack_from(
                    _CA_D16_JUMP_FMT, self._m_ca, jumps_off + j * _CA_D16_JUMP_SIZE
                )
                gidx_i = int(gidx)
                if gidx_i >= self.total_res or gidx_i <= prev_gidx:
                    raise ValueError(f"Corrupt or non-monotonic jump index table in {ca_path}")
                prev_gidx = gidx_i
                self._ca_jump_idx.append(gidx_i)
                self._ca_jump_xyz.append((float(jx), float(jy), float(jz)))

        self.meta_by_id: dict[str, dict] = {}
        self.meta_list: list[dict] = []
        meta_path = spec.get("meta_json")
        if meta_path and Path(meta_path).exists():
            raw = json.loads(Path(meta_path).read_text())
            if isinstance(raw, list):
                for m in raw:
                    sid = m["sid"]
                    self.meta_by_id[sid] = m
                self.meta_list = raw
            elif isinstance(raw, dict):
                self.meta_by_id = raw
                self.meta_list = list(raw.values())

        zip_path = spec.get("structures_zip")
        self._zip = zipfile.ZipFile(zip_path) if (zip_path and Path(zip_path).exists()) else None
        self._zip_lock = threading.Lock()
        self._fetch_pdb_cached = functools.lru_cache(maxsize=256)(self._fetch_remote_pdb)

    def _open_mmap_pair(self, path: Path, fattr: str, mattr: str) -> None:
        f = getattr(self, fattr)
        if f is None or f.closed:
            f = open(path, "rb")
            setattr(self, fattr, f)
        if getattr(self, mattr) is None:
            setattr(self, mattr, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ))

    def _open_mmaps(self) -> None:
        self._open_mmap_pair(Path(f"{self.prefix}.meta"), "_f_meta", "_m_meta")
        self._open_mmap_pair(Path(f"{self.prefix}.aa"), "_f_aa", "_m_aa")
        self._open_mmap_pair(self._ca_path, "_f_ca", "_m_ca")

    def close_mmaps(self) -> None:
        """Close the DB mmap/file descriptors while keeping the parsed domain catalog in RAM.

        Idempotent. The 0PCAD16 jump tables and offsets are small Python lists/scalars and stay
        in memory; only the OS-backed mappings are released.
        """
        errors = []
        for attr in ("_m_meta", "_m_aa", "_m_ca"):
            m = getattr(self, attr, None)
            if m is not None:
                try:
                    m.close()
                except Exception as e:
                    errors.append(f"{attr}: {e}")
                else:
                    setattr(self, attr, None)
        for attr in ("_f_meta", "_f_aa", "_f_ca"):
            f = getattr(self, attr, None)
            if f is not None:
                try:
                    f.close()
                except Exception as e:
                    errors.append(f"{attr}: {e}")
                else:
                    setattr(self, attr, None)
        if hasattr(self, "_ca_d16"):
            self._ca_d16 = None
        if errors:
            raise RuntimeError("could not close gallery mmaps: " + "; ".join(errors))

    def reopen_mmaps(self) -> None:
        """Reopen the DB mappings without re-parsing the (potentially millions of) domain names."""
        if self._m_meta is not None and self._m_aa is not None and self._m_ca is not None:
            return
        self._open_mmaps()
        if len(self._m_meta) < _DB_HDR_SIZE or not self._m_meta[:8].startswith(b"0PDBv4"):
            raise ValueError(f"Invalid 0p mmap header in {self.prefix}.meta after reopen")
        if self._ca_is_d16 and (len(self._m_ca) < _CA_D16_HDR_SIZE or self._m_ca[:8] != _CA_D16_MAGIC):
            raise ValueError(f"Missing 0PCAD16 magic in {self._ca_path} after reopen")

    def get_seq_ca(self, sid: str) -> tuple[str, np.ndarray]:
        if self._m_aa is None or self._m_ca is None:
            raise RuntimeError("gallery mmaps are closed; call reopen_mmaps() first")
        res_off, L = self.records[sid]
        aa_bytes = self._m_aa[res_off : res_off + L]
        seq = "".join(_B62_ARR[b] if b < 20 else "A" for b in aa_bytes)
        if L == 0:
            return seq, np.zeros((0, 3), dtype=np.float32)
        if not self._ca_is_d16:
            ca_raw = np.frombuffer(self._m_ca, dtype=np.float32, count=3 * L, offset=res_off * 12)
            ca = ca_raw.reshape(3, L).T.copy()
            return seq, ca
        dom_id = self._dom_ids[sid]
        anchor = np.frombuffer(
            self._m_ca, dtype=np.float32, count=3, offset=self._ca_anchors_off + dom_id * 12
        ).copy()
        deltas = np.frombuffer(
            self._m_ca, dtype=np.int16, count=3 * L, offset=self._ca_deltas_off + res_off * 6
        ).reshape(3, L).copy()
        ca = np.empty((L, 3), dtype=np.float32)
        ca[0] = anchor
        if L == 1:
            return seq, ca
        scale = self._ca_scale
        tail = deltas[:, 1:]
        if not np.any(tail == -32768):
            q0 = _ca_d16_quant_anchor(anchor, scale)[:, None]
            q = q0 + np.cumsum(tail.astype(np.int64), axis=1)
            ca[1:] = (q / scale).astype(np.float32).T
            return seq, ca
        qx = _ca_d16_quant_scalar(float(anchor[0]), scale)
        qy = _ca_d16_quant_scalar(float(anchor[1]), scale)
        qz = _ca_d16_quant_scalar(float(anchor[2]), scale)
        dx, dy, dz = deltas[0], deltas[1], deltas[2]
        for i in range(1, L):
            vx, vy, vz = int(dx[i]), int(dy[i]), int(dz[i])
            if vx == -32768 or vy == -32768 or vz == -32768:
                gidx = res_off + i
                pos = bisect.bisect_left(self._ca_jump_idx, gidx)
                if pos >= len(self._ca_jump_idx) or self._ca_jump_idx[pos] != gidx:
                    raise ValueError(f"Missing 0PCAD16 jump entry for global_res_idx={gidx}")
                jx, jy, jz = self._ca_jump_xyz[pos]
                ca[i] = (jx, jy, jz)
                qx = _ca_d16_quant_scalar(jx, scale)
                qy = _ca_d16_quant_scalar(jy, scale)
                qz = _ca_d16_quant_scalar(jz, scale)
                continue
            qx += vx
            qy += vy
            qz += vz
            ca[i, 0] = np.float32(qx / scale)
            ca[i, 1] = np.float32(qy / scale)
            ca[i, 2] = np.float32(qz / scale)
        return seq, ca

    def get_meta(self, sid: str) -> dict:
        m = self.meta_by_id.get(sid)
        if m is not None:
            return m
        _, L = self.records[sid]
        if self.kind == "scope" and len(sid) >= 5 and sid[0] in ("d", "g", "e"):
            pdb_code = sid[1:5].lower()
        else:
            pdb_code = sid[:4].lower() if len(sid) >= 4 else ""
        return dict(
            sid=sid,
            L=L,
            sccs="",
            pdb=pdb_code,
            region="",
            cl="",
            fold="",
            superfamily="",
            family="",
            protein=sid,
            species="",
        )

    def _fetch_remote_pdb(self, sid: str) -> str:
        """Fetch full-atom structure on demand for 3Dmol rendering, falling back to mmap CA trace."""
        urls: list[tuple[str, str]] = []
        if self.kind == "cath":
            urls.append((f"https://www.cathdb.info/version/v4_3_0/api/rest/id/{sid}.pdb", f"{sid}.pdb"))
            urls.append((f"https://www.cathdb.info/version/v4_2_0/api/rest/id/{sid}.pdb", f"{sid}.pdb"))
        elif self.kind == "afdb":
            acc = sid.replace("AF-", "").split("-")[0]
            try:
                api_url = f"https://alphafold.ebi.ac.uk/api/prediction/{acc}"
                req = urllib.request.Request(api_url, headers={"User-Agent": "zerop-web/2"})
                with urllib.request.urlopen(req, timeout=8) as r:
                    items = json.loads(r.read().decode("utf-8", "replace"))
                if isinstance(items, list) and items:
                    for key in ("pdbUrl", "cifUrl"):
                        u = items[0].get(key)
                        if u:
                            urls.append((u, f"{acc}.{'pdb' if u.endswith('.pdb') else 'cif'}"))
            except Exception:
                pass
            urls.append((f"https://alphafold.ebi.ac.uk/files/AF-{acc}-F1-model_v6.cif", f"{acc}.cif"))
            urls.append((f"https://alphafold.ebi.ac.uk/files/AF-{acc}-F1-model_v4.pdb", f"{acc}.pdb"))
        elif self.kind == "scope":
            urls.append((f"https://scop.berkeley.edu/astral/pdbstyle/ver=2.01&id={sid}&output=txt", f"{sid}.pdb"))
        elif self.kind == "pdb":
            m = self.meta_by_id.get(sid) or {}
            pdb_code = (m.get("pdb") or "").strip().upper()
            chain = (m.get("chain") or "").strip() or None
            if not pdb_code:
                mt = re.match(r"^([0-9][A-Za-z0-9]{3})", sid)
                if mt:
                    pdb_code = mt.group(1).upper()
            if not chain:
                mc = re.search(r"_([A-Za-z0-9]+)$", sid)
                if mc:
                    chain = mc.group(1)
            if len(pdb_code) == 4:
                urls.append((f"https://files.rcsb.org/download/{pdb_code}.pdb", f"{pdb_code}.pdb"))
                urls.append((f"https://files.rcsb.org/download/{pdb_code}.cif", f"{pdb_code}.cif"))

        want_chain = chain if self.kind == "pdb" else None
        for url, fname in urls:
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "zerop-web/2"})
                with urllib.request.urlopen(req, timeout=8) as r:
                    data = r.read(10_000_000).decode("utf-8", "replace")
                if "ATOM  " in data or "_atom_site." in data:
                    try:
                        return _extract_chain_pdb_from_text(data, fname, want_chain)
                    except Exception:
                        if want_chain is not None:
                            return _extract_chain_pdb_from_text(data, fname, None)
                        raise
            except Exception:
                continue
        seq, ca = self.get_seq_ca(sid)
        return ca_to_pdb(ca, seq)

    def structure_pdb(self, sid: str) -> str:
        if sid not in self.records:
            raise KeyError(sid)
        if self._zip is not None:
            key = f"{sid}.pdb.gz"
            with self._zip_lock:
                if key in self._zip.namelist():
                    text = gzip.decompress(self._zip.read(key)).decode("utf-8", "replace")
                    return _extract_chain_pdb_from_text(text, f"{sid}.pdb", None)
        return self._fetch_pdb_cached(sid)

    def search_domains(self, q: str, limit: int = 12) -> list[dict]:
        ql = q.strip().lower()
        if len(ql) < 2:
            return []
        synonyms = {
            "cas": ["crispr"],
            "crispr": ["cas"],
            "gfp": ["fluorescent"],
            "tim": ["triosephosphate"],
        }
        token_groups = [[tok, *synonyms.get(tok, [])] for tok in ql.split()]

        def has_term(text: str, term: str) -> bool:
            if len(term) <= 3 and term.isalpha():
                return re.search(r"(?<![a-z0-9])" + re.escape(term) + r"(?![a-z0-9])", text) is not None
            return term in text

        def matches(text: str) -> bool:
            return all(any(has_term(text, term) for term in group) for group in token_groups)

        out = []
        if self.meta_list:
            scored = []
            for order, m in enumerate(self.meta_list):
                fields = {
                    "sid": m.get("sid", "").lower(),
                    "pdb": m.get("pdb", "").lower(),
                    "protein": m.get("protein", "").lower(),
                    "sccs": m.get("sccs", "").lower(),
                    "fold": m.get("fold", "").lower(),
                    "superfamily": m.get("superfamily", "").lower(),
                    "family": m.get("family", "").lower(),
                    "cl": m.get("cl", "").lower(),
                    "species": m.get("species", "").lower(),
                }
                hay = " ".join(fields.values())
                if not matches(hay):
                    continue
                sid_l = fields["sid"]
                protein_l = fields["protein"]
                if ql == sid_l:
                    rank = 0
                elif sid_l.startswith(ql):
                    rank = 1
                elif ql in sid_l:
                    rank = 2
                elif ql == protein_l or protein_l.startswith(ql):
                    rank = 3
                elif matches(protein_l):
                    rank = 4
                elif matches(" ".join([fields["family"], fields["fold"], fields["superfamily"]])):
                    rank = 5
                else:
                    rank = 6
                scored.append((rank, order, m))
            for _, _, m in sorted(scored, key=lambda x: (x[0], x[1]))[:limit]:
                out.append(
                    dict(
                        sid=m["sid"],
                        sccs=m.get("sccs", ""),
                        protein=m.get("protein", m["sid"]),
                        fold=m.get("fold", ""),
                        superfamily=m.get("superfamily", ""),
                        family=m.get("family", ""),
                        cl=m.get("cl", ""),
                        pdb=m.get("pdb", ""),
                        species=m.get("species", ""),
                        L=m.get("L", self.records.get(m["sid"], (0, 0))[1]),
                    )
                )
        else:
            for sid, (_, L) in self.records.items():
                if ql in sid.lower():
                    out.append(dict(sid=sid, sccs="", protein=sid, L=L))
                    if len(out) >= limit:
                        break
        return out


class RemoteError(Exception):
    """Upstream remote-backend failure mapped to an HTTP status for the client."""

    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status = status
        self.detail = detail


class _RemoteCache:
    """Byte-budgeted LRU of compressed responses with single-flight fetches."""

    def __init__(self, max_bytes: int, encode, decode, lock, on_clear=None):
        self.max_bytes = max_bytes
        self.ttl_s = 86400.0
        self._encode = encode
        self._decode = decode
        self._lock = lock
        self._on_clear = on_clear
        self._data: collections.OrderedDict[tuple, tuple[float, bytes]] = collections.OrderedDict()
        self._bytes = 0
        self._flights: dict[tuple, Future] = {}

    def _get_locked(self, key: tuple) -> bytes | None:
        entry = self._data.get(key)
        if entry is None:
            return None
        stored_at, blob = entry
        if time.monotonic() - stored_at >= self.ttl_s:
            del self._data[key]
            self._bytes -= len(blob)
            return None
        self._data.move_to_end(key)
        return blob

    def get(self, key: tuple):
        with self._lock:
            blob = self._get_locked(key)
        return None if blob is None else self._decode(blob)

    def _put_locked(self, key: tuple, blob: bytes) -> None:
        if not self.max_bytes or len(blob) > self.max_bytes:
            return
        previous = self._data.pop(key, None)
        if previous is not None:
            self._bytes -= len(previous[1])
        while self._bytes + len(blob) > self.max_bytes:
            _, (_, evicted) = self._data.popitem(last=False)
            self._bytes -= len(evicted)
        self._data[key] = (time.monotonic(), blob)
        self._bytes += len(blob)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()
            self._bytes = 0
            # Existing callers can finish, but their responses cannot refill the cache.
            self._flights.clear()
        if self._on_clear is not None:
            self._on_clear()

    def put(self, key: tuple, value) -> bool:
        blob = self._encode(value)
        if not self.max_bytes or len(blob) > self.max_bytes:
            return False
        with self._lock:
            self._put_locked(key, blob)
        return True

    def get_or_fetch(self, key: tuple, fetch, *, on_fetch=None, cache_if=None):
        with self._lock:
            blob = self._get_locked(key)
            if blob is None:
                flight = self._flights.get(key)
                leader = flight is None
                if leader:
                    flight = self._flights[key] = Future()
        if blob is not None:
            return self._decode(blob), True
        if not leader:
            return self._decode(flight.result()), True

        error = None
        try:
            value = fetch()
            blob = self._encode(value)
            with self._lock:
                if self._flights.get(key) is flight:
                    if on_fetch is not None:
                        on_fetch(value)
                    if cache_if is None or cache_if(value):
                        self._put_locked(key, blob)
        except BaseException as exc:
            error = exc
            raise
        finally:
            with self._lock:
                if self._flights.get(key) is flight:
                    del self._flights[key]
                if error is None:
                    flight.set_result(blob)
                else:
                    flight.set_exception(error)
        return value, False


def _remote_cache_bytes(spec: dict, key: str, env: str, default_mb: int) -> int:
    value = os.environ.get(env, spec.get(key, default_mb))
    try:
        mb = float(value)
        if mb >= 0:
            return int(mb * 1024 * 1024)
    except (TypeError, ValueError, OverflowError):
        pass
    return default_mb * 1024 * 1024


@dataclass
class _WireResponse:
    """Small internal HTTP response object returned by the keep-alive transport."""

    status: int
    reason: str
    headers: list[tuple[str, str]]
    body: bytes

    def header(self, name: str) -> str:
        wanted = name.lower()
        for key, value in self.headers:
            if key.lower() == wanted:
                return value
        return ""


@dataclass
class _PooledHTTPConnection:
    conn: http.client.HTTPConnection
    uses: int = 0


_RETRYABLE_IDLE_ERRORS = (
    http.client.RemoteDisconnected,
    http.client.BadStatusLine,
    BrokenPipeError,
    ConnectionResetError,
)


class _KeepAliveHTTPPool:
    """Bounded thread-safe HTTP/HTTPS keep-alive pool for one remote backend.

    ``http.client`` does not know whether a server has silently timed out an idle
    keep-alive socket. The request method therefore retries exactly once when a
    previously used connection fails with one of the usual stale-socket errors;
    failures on a fresh connection are surfaced immediately.
    """

    def __init__(self, base_url: str, size: int = 8):
        parts = urllib.parse.urlsplit(base_url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError(f"remote pool URL must be http(s): {base_url!r}")
        self.base_url = base_url.rstrip("/")
        self.scheme = parts.scheme
        self.host = parts.hostname
        self.port = parts.port
        self.prefix = parts.path.rstrip("/")
        self.size = max(1, int(size))
        self._ssl_context = ssl.create_default_context() if self.scheme == "https" else None
        self._idle: list[_PooledHTTPConnection] = []
        self._total = 0
        self._cond = threading.Condition()

    def _new_connection(self, timeout: float) -> http.client.HTTPConnection:
        if self.scheme == "https":
            return http.client.HTTPSConnection(
                self.host, self.port, timeout=timeout, context=self._ssl_context
            )
        return http.client.HTTPConnection(self.host, self.port, timeout=timeout)

    def _acquire(self, timeout: float) -> _PooledHTTPConnection:
        deadline = time.monotonic() + timeout
        with self._cond:
            while True:
                if self._idle:
                    return self._idle.pop()
                if self._total < self.size:
                    self._total += 1
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("timed out waiting for a remote backend connection")
                self._cond.wait(remaining)
        try:
            return _PooledHTTPConnection(self._new_connection(timeout))
        except BaseException:
            with self._cond:
                self._total -= 1
                self._cond.notify()
            raise

    def _release(self, pooled: _PooledHTTPConnection, reusable: bool) -> None:
        if not reusable:
            try:
                pooled.conn.close()
            except Exception:
                pass
        with self._cond:
            if reusable:
                self._idle.append(pooled)
            else:
                self._total -= 1
            self._cond.notify()

    def _target(self, path: str) -> str:
        if not path.startswith("/"):
            path = "/" + path
        return self.prefix + path

    @staticmethod
    def _set_timeout(conn: http.client.HTTPConnection, timeout: float) -> None:
        conn.timeout = timeout
        if conn.sock is not None:
            conn.sock.settimeout(timeout)

    def _roundtrip(
        self,
        pooled: _PooledHTTPConnection,
        method: str,
        path: str,
        *,
        headers: dict[str, str],
        body: bytes | None,
        timeout: float,
        max_wire_bytes: int,
    ) -> tuple[_WireResponse, bool]:
        conn = pooled.conn
        self._set_timeout(conn, timeout)
        conn.request(method.upper(), self._target(path), body=body, headers=headers)
        response = conn.getresponse()
        raw = response.read(max_wire_bytes + 1)
        pooled.uses += 1
        reusable = not response.will_close and len(raw) <= max_wire_bytes
        return _WireResponse(response.status, response.reason, response.getheaders(), raw), reusable

    def request(
        self,
        method: str,
        path: str,
        *,
        headers: dict[str, str],
        body: bytes | None = None,
        timeout: float,
        max_wire_bytes: int,
    ) -> _WireResponse:
        for attempt in range(2):
            pooled = self._acquire(timeout)
            reused = pooled.uses > 0
            try:
                wire, reusable = self._roundtrip(
                    pooled, method, path, headers=headers, body=body,
                    timeout=timeout, max_wire_bytes=max_wire_bytes,
                )
            except _RETRYABLE_IDLE_ERRORS:
                self._release(pooled, reusable=False)
                if reused and attempt == 0:
                    continue
                raise
            except BaseException:
                self._release(pooled, reusable=False)
                raise
            self._release(pooled, reusable=reusable)
            return wire
        raise AssertionError("unreachable")


class RemoteDatabase:
    """A database served by another 0p-compatible HTTP backend.

    Configured by a ``databases.json`` entry that has ``remote_url`` instead of ``prefix``::

        {"id": "big_db", "label": "Big DB", "kind": "afdb",
         "remote_url": "https://backend.example.org", "remote_token_env": "BIG_DB_TOKEN",
         "remote_db": "big_db", "n_domains": 1000000, "remote_timeout_s": 300}

    The upstream must implement three endpoints (bearer-token auth):

    * ``POST {remote_url}/api/search`` with JSON
      ``{"db", "query": {"name", "pdb"[, "conf_u8"]}, "top", "topk", "alpha", "mode", "exclude"}``,
      returning the same JSON object as :meth:`FastZeroPEngine.search`. ``query.conf_u8`` is
      the base64 per-residue pLDDT confidence (one byte per residue of ``query.pdb``), sent only
      for predicted queries. An optional
      response ``index_version`` identifies the index used. Requests with
      ``no_cache: true`` must bypass upstream caching.
    * ``GET {remote_url}/api/structure/{db}/{sid}`` returning PDB text. For predicted databases
      the B-factor column carries pLDDT (or 0.00 when unknown), which gallery-ID queries reuse.
    * ``GET {remote_url}/api/domains?db=&q=&limit=`` returning a list of
      ``{"sid", "sccs", "protein", "L"}``.

    The compressed 24-hour caches use ``ZEROP_REMOTE_SEARCH_CACHE_MB`` (default 128)
    and ``ZEROP_REMOTE_STRUCT_CACHE_MB`` (default 32). Zero disables retention.
    """

    MAX_RESPONSE_BYTES = 64 * 1024 * 1024
    backend = "remote"

    def __init__(self, spec: dict):
        self.id: str = spec["id"]
        self.label: str = spec.get("label", self.id)
        self.kind: str = spec.get("kind", "generic")
        self.description: str = spec.get("description", "")
        url = str(spec["remote_url"]).strip().rstrip("/")
        if urllib.parse.urlsplit(url).scheme not in ("http", "https"):
            raise ValueError(f"remote_url for {self.id!r} must be http(s): {url!r}")
        self.url = url
        self.remote_db: str = spec.get("remote_db", self.id)
        self.token_env: str | None = spec.get("remote_token_env")
        self.timeout = float(spec.get("remote_timeout_s", 300))
        self.short_timeout = float(spec.get("remote_short_timeout_s", 60))
        self.n_alignable: int = int(spec.get("n_domains", 0))
        self.default_topk: int = int(spec.get("default_topk", 1000))
        self.has_sva: bool = bool(spec.get("has_sva", False))
        self.slots = threading.BoundedSemaphore(max(1, int(spec.get("remote_max_parallel", 4))))
        self._http = _KeepAliveHTTPPool(self.url, size=int(spec.get("remote_pool_size", 8)))
        self._cache_lock = threading.RLock()
        self._index_version: str | None = None
        try:
            alias_size = int(os.environ.get("ZEROP_PUBLIC_ALIAS_CACHE_SIZE", spec.get("public_alias_cache_size", 512)))
        except (TypeError, ValueError, OverflowError):
            alias_size = 512
        self._public_aliases = _TTLCache(maxsize=max(0, alias_size), ttl_s=86400.0)
        self._search_cache = _RemoteCache(
            _remote_cache_bytes(spec, "remote_cache_mb", "ZEROP_REMOTE_SEARCH_CACHE_MB", 128),
            lambda value: zlib.compress(json.dumps(value, separators=(",", ":")).encode("utf-8"), level=1),
            lambda blob: json.loads(zlib.decompress(blob).decode("utf-8")),
            self._cache_lock,
            on_clear=self._clear_public_aliases,
        )
        self._struct_cache = _RemoteCache(
            _remote_cache_bytes(spec, "remote_struct_cache_mb", "ZEROP_REMOTE_STRUCT_CACHE_MB", 32),
            lambda value: zlib.compress(value.encode("utf-8"), level=1),
            lambda blob: zlib.decompress(blob).decode("utf-8"),
            self._cache_lock,
            on_clear=self._clear_public_aliases,
        )
        self._public_query_cache = _RemoteCache(
            _remote_cache_bytes(spec, "public_query_cache_mb", "ZEROP_PUBLIC_QUERY_CACHE_MB", 16),
            lambda value: zlib.compress(json.dumps(value, separators=(",", ":")).encode("utf-8"), level=1),
            lambda blob: json.loads(zlib.decompress(blob).decode("utf-8")),
            self._cache_lock,
            on_clear=self._clear_public_aliases,
        )

    def _clear_public_aliases(self) -> None:
        self._public_aliases.clear()

    def _clear_versioned_caches(self) -> None:
        self._search_cache.clear()
        self._struct_cache.clear()
        self._public_query_cache.clear()
        self._public_aliases.clear()

    def _record_index_version(self, res: dict) -> None:
        version = res.get("index_version")
        if not isinstance(version, str) or not version:
            return
        with self._cache_lock:
            if self._index_version is not None and version != self._index_version:
                self._clear_versioned_caches()
            self._index_version = version

    def _token(self) -> str | None:
        if not self.token_env:
            return None
        tok = os.environ.get(self.token_env, "").strip()
        if not tok:
            raise RemoteError(503, f"{self.label} backend is not configured on this server")
        return tok

    def _request(self, method: str, path: str, *, body: dict | None = None,
                 timeout: float, want_json: bool = True):
        headers = {
            "User-Agent": "zerop-web/2",
            "Accept": "application/json" if want_json else "text/plain",
            "Accept-Encoding": "gzip",
        }
        tok = self._token()
        if tok:
            headers["Authorization"] = f"Bearer {tok}"
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        try:
            wire = self._http.request(
                method,
                path,
                headers=headers,
                body=data,
                timeout=timeout,
                max_wire_bytes=self.MAX_RESPONSE_BYTES,
            )
        except (TimeoutError, OSError) as e:
            reason = getattr(e, "reason", e)
            if isinstance(reason, TimeoutError) or "timed out" in str(reason).lower():
                raise RemoteError(504, f"{self.label} backend timed out (it may be starting up; retry in a minute)")
            raise RemoteError(502, f"{self.label} backend is unreachable")
        except http.client.HTTPException:
            raise RemoteError(502, f"{self.label} backend returned an invalid HTTP response")

        raw = wire.body
        if len(raw) > self.MAX_RESPONSE_BYTES:
            raise RemoteError(502, f"{self.label} backend response is too large")
        if "gzip" in wire.header("Content-Encoding").lower():
            try:
                with gzip.GzipFile(fileobj=io.BytesIO(raw), mode="rb") as gz:
                    raw = gz.read(self.MAX_RESPONSE_BYTES + 1)
            except (EOFError, OSError, zlib.error):
                raise RemoteError(502, f"{self.label} backend returned invalid gzip data")
        if len(raw) > self.MAX_RESPONSE_BYTES:
            raise RemoteError(502, f"{self.label} backend response is too large")

        if wire.status >= 400:
            detail = ""
            try:
                payload = json.loads(raw[:65536].decode("utf-8", "replace"))
                if isinstance(payload, dict) and isinstance(payload.get("detail"), str):
                    detail = payload["detail"][:500]
            except Exception:
                pass
            if wire.status in (400, 404, 413, 422):
                raise RemoteError(wire.status if wire.status != 422 else 400, detail or f"{self.label} rejected the request")
            if wire.status in (401, 403):
                raise RemoteError(502, f"{self.label} backend rejected this server's credentials")
            if wire.status in (429, 503):
                raise RemoteError(503, f"{self.label} backend is busy; please retry shortly")
            if wire.status == 504:
                raise RemoteError(504, f"{self.label} backend timed out")
            raise RemoteError(502, f"{self.label} backend error (HTTP {wire.status})")
        if not want_json:
            return raw.decode("utf-8", "replace")
        try:
            return json.loads(raw)
        except ValueError:
            raise RemoteError(502, f"{self.label} backend returned invalid JSON")

    def search_cache_key(self, qchain: ChainInput, topk: int, exclude: str | None, mode: str) -> tuple:
        conf_hash = hashlib.sha256(np.ascontiguousarray(qchain.conf, dtype=np.uint8).tobytes()).hexdigest()[:16] if qchain.conf is not None else ""
        return (
            hashlib.sha256(qchain.pdb.encode("utf-8")).hexdigest(),
            qchain.name,
            mode,
            exclude or None,
            int(topk),
            conf_hash,
        )

    def bind_public_id(self, public_key: tuple, cache_key: tuple, query: dict | None = None) -> None:
        """Bind a normalized public structure key to an existing remote-search cache key.

        The alias itself is tiny; the optional query metadata is compressed in a separate
        byte-budgeted cache so a pre-fetch hit can return the complete search response without
        downloading or parsing the public structure again.
        """
        public_key = tuple(public_key)
        cache_key = tuple(cache_key)
        if not public_key or not cache_key:
            return
        wants_meta = isinstance(query, dict)
        if wants_meta:
            try:
                stored = self._public_query_cache.put(("public-query", cache_key), dict(query))
            except (TypeError, ValueError):
                stored = False
            if not stored:
                return
        self._public_aliases.put(public_key, (cache_key, wants_meta))

    def lookup_public_id(self, public_key: tuple, alpha: float, top: int) -> dict | None:
        """Return a cached search for a public-ID key without touching the structure source.

        Aliases point at the alpha-independent wide search entry. A different operating point is
        served only when that cached entry contains the information needed to reselect its hits
        (or when an exact alpha entry is already present); otherwise the caller performs the
        normal parse-and-search path so correctness is never sacrificed for a cache hit.
        """
        t0 = time.monotonic()
        public_key = tuple(public_key)
        alias = self._public_aliases.get(public_key)
        if alias is None:
            return None
        if isinstance(alias, tuple) and len(alias) == 2 and isinstance(alias[1], bool):
            cache_key, wants_meta = alias
        else:
            cache_key, wants_meta = alias, False
        cache_key = tuple(cache_key)
        alpha = float(alpha)
        cap = max(1, min(int(top), DISPLAY_CAP))
        exact = self._search_cache.get((*cache_key, alpha))
        if alpha in CONFORMAL_ALPHAS:
            value = exact if exact is not None else self._search_cache.get(cache_key)
        else:
            value = exact
        if value is None:
            self._public_aliases.discard(public_key)
            return None

        upstream_alpha, res = value
        out = self._select_search_hits(res, alpha, cap)
        if out is None:
            if alpha != upstream_alpha:
                return None
            out = dict(res, hits=res["hits"][:cap])
        q = out.get("query")
        if not isinstance(q, dict):
            q = {}
        meta = self._public_query_cache.get(("public-query", cache_key))
        if wants_meta and not isinstance(meta, dict):
            self._public_aliases.discard(public_key)
            return None
        if isinstance(meta, dict):
            q.update(meta)
        out["query"] = q
        out["cached"] = True
        out["seconds"] = 0.0
        timing_ms = out.get("timing_ms")
        if not isinstance(timing_ms, dict):
            timing_ms = out["timing_ms"] = {}
        timing_ms["total"] = round((time.monotonic() - t0) * 1000.0, 1)
        return out

    def search(self, qchain: ChainInput, top: int, topk: int, exclude: str | None, mode: str,
               alpha: float = DEFAULT_ALPHA, cache: bool = True) -> dict:
        t0 = time.monotonic()
        cap = max(1, min(int(top), DISPLAY_CAP))
        alpha = float(alpha)
        topk = int(topk)
        exclude = exclude or None
        if not cache:
            res = self._fetch_search(qchain, topk, exclude, mode, alpha, cache=False)
            self._record_index_version(res)
            out = self._select_search_hits(res, alpha, cap)
            cached = False
        else:
            out, res, cached = self._cached_search(qchain, topk, exclude, mode, alpha, cap)
        if out is None:
            out = dict(res, hits=res["hits"][:cap])

        q = out.get("query")
        if not isinstance(q, dict):
            q = {}
        q.setdefault("L", len(qchain.seq))
        q.setdefault("seq", qchain.seq)
        q.setdefault("labels", list(qchain.labels))
        out["query"] = q
        if cached:
            out["cached"] = True
            out["seconds"] = 0.0
            timing_ms = out.get("timing_ms")
            if not isinstance(timing_ms, dict):
                timing_ms = out["timing_ms"] = {}
            timing_ms["total"] = round((time.monotonic() - t0) * 1000.0, 1)
        else:
            out.setdefault("cached", False)
        return out

    def _cached_search(self, qchain: ChainInput, topk: int, exclude: str | None, mode: str,
                       alpha: float, cap: int) -> tuple[dict | None, dict, bool]:
        cache_key = self.search_cache_key(qchain, topk, exclude, mode)

        def fetch():
            return alpha, self._fetch_search(qchain, topk, exclude, mode, alpha)

        def record_version(value):
            self._record_index_version(value[1])

        # A full-cap response can cover both operating points. Keep the upstream alpha
        # for backends that return only their requested selection.
        exact_key = (*cache_key, alpha)
        if alpha in CONFORMAL_ALPHAS:
            exact = self._search_cache.get(exact_key)
            if exact is None:
                (upstream_alpha, res), cached = self._search_cache.get_or_fetch(cache_key, fetch, on_fetch=record_version)
            else:
                upstream_alpha, res = exact
                cached = True
        else:
            (upstream_alpha, res), cached = self._search_cache.get_or_fetch(exact_key, fetch, on_fetch=record_version)

        out = self._select_search_hits(res, alpha, cap)
        if out is None and alpha != upstream_alpha:
            (_, res), cached = self._search_cache.get_or_fetch(exact_key, fetch, on_fetch=record_version)
            out = self._select_search_hits(res, alpha, cap)
        return out, res, cached

    def _fetch_search(self, qchain: ChainInput, topk: int, exclude: str | None, mode: str,
                      alpha: float, *, cache: bool = True) -> dict:
        query_obj = dict(name=qchain.name, pdb=qchain.pdb)
        if qchain.conf is not None:
            query_obj["conf_u8"] = base64.b64encode(np.ascontiguousarray(qchain.conf, dtype=np.uint8).tobytes()).decode("ascii")
        body = dict(
            db=self.remote_db,
            query=query_obj,
            top=DISPLAY_CAP,
            topk=topk,
            alpha=alpha,
            mode=mode,
            exclude=exclude,
        )
        if not cache:
            body["no_cache"] = True
        if not self.slots.acquire(blocking=False):
            raise RemoteError(503, f"{self.label} backend is busy; please retry shortly")
        try:
            res = self._request("POST", "/api/search", body=body, timeout=self.timeout)
        finally:
            self.slots.release()
        if not isinstance(res, dict) or not isinstance(res.get("hits"), list):
            raise RemoteError(502, f"{self.label} backend returned an unexpected response")
        # Present the result under this server's database id/label (frontend uses db for /api/structure)
        res.update(db=self.id, db_label=self.label, db_kind=self.kind, backend="remote")
        if len(res["hits"]) > DISPLAY_CAP:   # browser safety cap; report the full count
            res["n_hits_total"] = len(res["hits"])
            res["hits"] = res["hits"][:DISPLAY_CAP]
        if not isinstance(res.get("conformal"), dict):
            res.pop("conformal", None)
        # Tag calibrated rows at either operating point for the browser's confidence display.
        for rows in (res["hits"], res.get("extra_hits")):
            if isinstance(rows, list):
                for h in rows:
                    if isinstance(h, dict) and "high_confidence" not in h and isinstance(h.get("p_fold"), (int, float)):
                        h["high_confidence"] = bool(h["p_fold"] >= P_CONFIDENT)
        return res

    @staticmethod
    def _select_search_hits(res: dict, alpha: float, cap: int) -> dict | None:
        """Assemble a response from the backend's ordered hit IDs at each operating point."""
        conformal = res.get("conformal", {})
        by_alpha = conformal.get("by_alpha")
        ak = alpha_key(alpha)
        if not isinstance(by_alpha, dict) or ak not in by_alpha:
            return None
        extra = res.get("extra_hits")
        pool = {
            h["sid"]: h
            for h in res["hits"] + (extra if isinstance(extra, list) else [])
            if isinstance(h, dict) and isinstance(h.get("sid"), str)
        }
        selections = {}
        for key, sel in by_alpha.items():
            if not isinstance(sel, dict) or not isinstance(sel.get("sids"), list):
                continue
            sids = sel["sids"][:cap]
            if any(not isinstance(sid, str) or sid not in pool for sid in sids):
                continue
            selection = dict(sel, sids=sids, n_shown=len(sids))
            if len(sids) < len(sel["sids"]) and sel.get("n_high_confidence") is not None:
                n_high = sum(pool[sid].get("high_confidence") is True for sid in sids)
                selection["n_high_confidence"] = n_high
                if sel.get("selection") == "confident_borderline" and n_high == len(sids):
                    selection["selection"] = "confident"
            selections[key] = selection
        if ak not in selections:
            return None

        cur = selections[ak]
        hits = []
        for rank, sid in enumerate(cur["sids"], 1):
            row = dict(pool[sid], rank=rank)
            flags = row.get("conformal_pass_by_alpha")
            if isinstance(flags, dict) and ak in flags:
                row["conformal_pass"] = flags[ak]
            hits.append(row)
        shown = set(cur["sids"])
        extra_hits = []
        for sel in selections.values():
            for sid in sel["sids"]:
                if sid not in shown:
                    shown.add(sid)
                    extra_hits.append(pool[sid])
        conformal = dict(conformal, display_cap=cap, by_alpha=selections)
        conformal.update({key: value for key, value in cur.items() if key != "sids"})
        out = dict(res, hits=hits, extra_hits=extra_hits, conformal=conformal)
        if "n_stage1" in cur:
            out["stage1_topk"] = cur["n_stage1"]
        return out

    def structure_pdb(self, sid: str) -> str:
        path = f"/api/structure/{urllib.parse.quote(self.remote_db, safe='')}/{urllib.parse.quote(sid, safe='')}"
        text, _ = self._struct_cache.get_or_fetch(
            (sid,),
            lambda: self._request("GET", path, timeout=self.short_timeout, want_json=False),
            cache_if=lambda value: isinstance(value, str) and bool(value.strip()),
        )
        return text

    def search_domains(self, q: str, limit: int = 12) -> list[dict]:
        if len(q.strip()) < 2:
            return []
        qs = urllib.parse.urlencode(dict(db=self.remote_db, q=q, limit=int(limit)))
        res = self._request("GET", f"/api/domains?{qs}", timeout=self.short_timeout)
        if not isinstance(res, list):
            raise RemoteError(502, f"{self.label} backend returned an unexpected response")
        return res[: int(limit)]


class FastZeroPEngine:
    """Zero-parameter 0p multi-database search and alignment engine using sw_fast_0p_mmap."""

    def __init__(
        self,
        db_specs: list[dict],
        binary: str | Path,
        threads: int | None = None,
        max_parallel: int = 2,
        vec3d: bool = False,
        tm_fast1: bool = False,
        max_residues: int = 2500,
    ):
        self.binary = str(binary)
        self.threads = threads or min(os.cpu_count() or 4, 16)
        self.vec3d = vec3d
        self.tm_fast1 = tm_fast1
        self.max_residues = max(50, int(max_residues))
        self.slots = threading.BoundedSemaphore(max_parallel)
        # Bounded thread-safe LRU of finished searches (repeat queries and sensitivity switches)
        self._search_cache = _TTLCache(maxsize=SEARCH_CACHE_SIZE, ttl_s=SEARCH_CACHE_TTL_S)
        self._cache_lock = threading.RLock()
        try:
            alias_size = int(os.environ.get("ZEROP_PUBLIC_ALIAS_CACHE_SIZE", "512"))
        except (TypeError, ValueError, OverflowError):
            alias_size = 512
        self._public_aliases = _TTLCache(maxsize=max(0, alias_size), ttl_s=86400.0)
        self._public_query_cache = _RemoteCache(
            _remote_cache_bytes({}, "public_query_cache_mb", "ZEROP_PUBLIC_QUERY_CACHE_MB", 16),
            lambda value: zlib.compress(json.dumps(value, separators=(",", ":")).encode("utf-8"), level=1),
            lambda blob: json.loads(zlib.decompress(blob).decode("utf-8")),
            self._cache_lock,
            on_clear=self._clear_public_aliases,
        )
        self.galleries: dict[str, MmapGallery] = {}
        self.remotes: dict[str, RemoteDatabase] = {}
        self.default_db: str | None = None
        for spec in db_specs:
            if spec.get("remote_url"):
                rdb = RemoteDatabase(spec)
                if rdb.id in self.galleries or rdb.id in self.remotes:
                    raise RuntimeError(f"duplicate database id {rdb.id!r}")
                self.remotes[rdb.id] = rdb
                continue
            g = MmapGallery(spec)
            if g.id in self.galleries or g.id in self.remotes:
                raise RuntimeError(f"duplicate database id {g.id!r}")
            self.galleries[g.id] = g
            if self.default_db is None or spec.get("default"):
                self.default_db = g.id
        if not self.galleries:
            raise RuntimeError("No valid 0p mmap databases configured")

        # Capability probes (each exits 0 and prints "1" or "0").
        #   --has-tmalign:   Foldseek TM-align compiled in -> paper-v1 --rescore3d-legacy, which is
        #                    what the shipped SVA tables were fit on.
        #   --has-rescore3d: pure-MIT --rescore3d (sw*sqrt(TM_ms*lrLDDT)); every current build.
        r = subprocess.run([self.binary, "--has-tmalign"], capture_output=True, text=True)
        self.has_tmalign = (r.returncode == 0 and r.stdout.strip() == "1")
        r = subprocess.run([self.binary, "--has-rescore3d"], capture_output=True, text=True)
        out = r.stdout.strip() if r.returncode == 0 else ""
        self.has_rescore3d = (out == "1") if out in ("0", "1") else self.has_tmalign
        # TM-align builds keep the paper-v1 score (legacy SVA tables); MIT builds use the MIT
        # score (MIT SVA tables). Both are calibrated.
        self.rescore3d_flag = "--rescore3d-legacy" if self.has_tmalign else "--rescore3d"
        # Warm up fixed random projectors once at startup
        pool.projectors()

    @property
    def sva_valid(self) -> bool:
        """True when this engine's 3D profile matches the scores an SVA table was fit on.

        MIT --rescore3d: scalar and --vec3d (max |dp| < 0.005 vs scalar on the calibration
        panels); --tm-fast1 does not affect the MIT score.
        Legacy --rescore3d-legacy: only the paper scalar 2-pass profile (no --vec3d, no --tm-fast1).
        """
        if not self.has_rescore3d:
            return False
        if self.rescore3d_flag == "--rescore3d-legacy":
            return not self.vec3d and not self.tm_fast1
        return True

    def sva_for(self, g: "MmapGallery"):
        """Return the SVA lookup matching this engine's 3D score for gallery ``g`` (or None)."""
        if not self.sva_valid:
            return None
        return g.sva_legacy if self.rescore3d_flag == "--rescore3d-legacy" else g.sva

    def get_gallery(self, db_id: str | None) -> MmapGallery:
        key = db_id or self.default_db
        if key not in self.galleries:
            raise KeyError(f"unknown database {key!r}")
        return self.galleries[key]

    def get_remote(self, db_id: str | None) -> RemoteDatabase | None:
        """Return the remote database for ``db_id``, or None if it is local or unknown."""
        return self.remotes.get(db_id) if db_id else None

    @staticmethod
    def _download(url: str, timeout: float = 20) -> bytes:
        req = urllib.request.Request(url, headers={"User-Agent": "zerop-web/2"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = r.read(20_000_001)
        if len(data) > 20_000_000:
            raise ValueError("structure file is larger than 20 MB")
        return data

    @staticmethod
    def fetch_pdb(pdb_id: str) -> tuple[str, str]:
        """Download an RCSB entry as mmCIF, falling back to legacy PDB format."""
        pdb_id = pdb_id.strip().lower()
        if not (len(pdb_id) == 4 and pdb_id.isalnum()):
            raise ValueError("PDB ID must be 4 alphanumeric characters (e.g. 5XWY)")
        cached = FETCH_CACHE.get(("pdb", pdb_id))
        if cached is not None:
            return cached
        first_err: Exception | None = None
        for ext in ("cif", "pdb"):
            try:
                data = FastZeroPEngine._download(f"https://files.rcsb.org/download/{pdb_id}.{ext}")
            except ValueError:
                raise
            except Exception as e:
                first_err = first_err or e
                continue
            text = data.decode("utf-8", "replace")
            if "_atom_site." in text or "ATOM  " in text:
                out = (text, f"{pdb_id}.{ext}")
                FETCH_CACHE.put(("pdb", pdb_id), out)
                return out
        raise first_err or ValueError(f"no coordinates found for {pdb_id.upper()}")

    @staticmethod
    def fetch_alphafold(af_id: str) -> tuple[str, str, str]:
        """Download an AlphaFold DB model by UniProt accession (``AF-...-F1`` wrappers accepted)."""
        acc, frag = split_afdb_model_id(af_id)
        cached = FETCH_CACHE.get(("afdb", acc, frag))
        if cached is not None:
            return cached
        urls: list[str] = []
        # The EBI prediction API names the current model files (v4, v6, ...)
        try:
            raw = FastZeroPEngine._download(f"https://alphafold.ebi.ac.uk/api/prediction/{acc}", timeout=12)
            items = json.loads(raw.decode("utf-8", "replace"))
            if isinstance(items, dict):
                items = [items]
            if isinstance(items, list):
                items = [it for it in items if isinstance(it, dict)]
                want = f"AF-{acc}-F{frag}"
                items.sort(key=lambda it: 0 if str(it.get("entryId", "")).upper() == want.upper() else 1)
                for it in items[:1]:
                    for key in ("cifUrl", "pdbUrl"):
                        if it.get(key):
                            urls.append(str(it[key]))
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise
        except Exception:
            pass
        for ver in (6, 4):
            urls.append(f"https://alphafold.ebi.ac.uk/files/AF-{acc}-F{frag}-model_v{ver}.cif")
        first_err: Exception | None = None
        for url in dict.fromkeys(urls):
            try:
                data = FastZeroPEngine._download(url)
            except ValueError:
                raise
            except Exception as e:
                first_err = first_err or e
                continue
            text = data.decode("utf-8", "replace")
            if "_atom_site." in text or "ATOM  " in text:
                ext = ".pdb" if url.lower().endswith(".pdb") else ".cif"
                out = (text, f"AF-{acc}{ext}", acc)
                FETCH_CACHE.put(("afdb", acc, frag), out)
                return out
        raise first_err or ValueError(f"no AlphaFold DB model found for {acc}")

    def fetch_structure_id(self, raw: str) -> tuple[str, str, str, str, str | None]:
        """Fetch a unified PDB / AlphaFold ID. Returns (text, filename, kind, label, chain)."""
        kind, ident, chain = classify_structure_id(raw)
        if kind == "pdb":
            text, fname = self.fetch_pdb(ident)
            return text, fname, "pdb", ident.upper(), chain
        text, fname, acc = self.fetch_alphafold(normalize_structure_id(raw))
        return text, fname, "afdb", f"AF-{acc}", None

    def _featurize_entry(self, ch: ChainInput, name: str, *, include_tier0: bool = True) -> zio.Entry:
        if len(ch.seq) > self.max_residues:
            raise ValueError(f"This chain has {len(ch.seq):,} residues; the limit is {self.max_residues:,}. Pick another chain or upload a single domain.")
        X = F.featurize(ch.bb, ch.seg)
        v = pool.domain_vector(X, ch.seg) if include_tier0 else None
        return zio.Entry(name=name, ca=ch.bb[:, 1].astype(np.float32), seq=ch.seq, feat=X, seg=ch.seg, vec=v, conf=ch.conf)

    def _build_temp_db(self, td: Path, stem: str, entries: list[zio.Entry], *, include_tier0: bool = True) -> Path:
        raw_prefix = td / f"{stem}_raw"
        db_prefix = td / f"{stem}_db"
        if any(e.conf is not None for e in entries):
            entries = [
                e if e.conf is not None else zio.Entry(
                    name=e.name, ca=e.ca, seq=e.seq, feat=e.feat, seg=e.seg, vec=e.vec,
                    conf=np.full(len(e.ca), 255, dtype=np.uint8), block_vecs=e.block_vecs,
                )
                for e in entries
            ]
        paths = zio.write_set(raw_prefix, entries, require_tier0=include_tier0)
        tier0_arg = str(paths["tier0"]) if include_tier0 else "none"
        cmd = [
            self.binary,
            "createdb",
            str(paths["coords"]),
            str(paths["feat"]),
            tier0_arg,
            str(db_prefix),
        ]
        if not include_tier0:
            cmd.append("--no-tier0")
        if "conf" in paths:
            cmd += ["--conf-u8", str(paths["conf"])]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if r.returncode != 0:
            raise RuntimeError(f"createdb failed: {r.stderr[-400:]}")
        return db_prefix

    def _describe(self, qchain: ChainInput, tseq: str, tca: np.ndarray, row: dict, path: list[tuple[int, int]]):
        sup = superpose(qchain.bb[:, 1], tca, path) if len(path) >= 3 else None
        ident = sum(qchain.seq[i] == tseq[j] for i, j in path)
        return dict(
            score=round(row["score"], 2),
            lddt=round(row["lddt"], 4),
            approx_tm=round(row["approx_tm"], 4),
            aligned=len(path),
            identity=round(ident / len(path), 4) if path else 0.0,
            path=[list(p) for p in path],
            aln=alignment_strings(qchain.seq, tseq, path),
            superposition=sup,
        )

    @staticmethod
    def query_sha256(qchain: ChainInput) -> str:
        """Content hash of a parsed query chain (sequence, backbone coordinates, segments, confidence)."""
        h = hashlib.sha256()
        h.update(qchain.seq.encode())
        h.update(np.ascontiguousarray(qchain.bb, dtype=np.float32).tobytes())
        h.update(np.ascontiguousarray(qchain.seg, dtype=np.int32).tobytes())
        if qchain.conf is not None:
            h.update(b"\x01")
            h.update(np.ascontiguousarray(qchain.conf, dtype=np.uint8).tobytes())
        return h.hexdigest()

    def _clear_public_aliases(self) -> None:
        self._public_aliases.clear()

    def search_cache_key(
        self,
        qchain: ChainInput,
        db_id: str | None,
        top: int,
        exclude: str | None,
        mode: str,
    ) -> tuple:
        """Return the exact wide-search cache key used for a local database query."""
        g = self.get_gallery(db_id)
        cap = max(1, min(int(top or DISPLAY_CAP), DISPLAY_CAP))
        # Must match the scoring decision in search(); otherwise 1D and 3D results share a key.
        return (g.id, self.query_sha256(qchain), self.use_3d(mode), exclude or "", cap)

    def use_3d(self, mode: str) -> bool:
        """True when a search in ``mode`` runs 3D rescoring on this engine."""
        return (mode != "1d") and self.has_rescore3d

    def bind_public_id(
        self,
        db_id: str,
        public_key: tuple,
        cache_key: tuple,
        query: dict | None = None,
    ) -> None:
        """Bind a normalized public structure key to an existing local-search cache key.

        The alias is volatile in-RAM state only. Query metadata is compressed in a bounded
        in-RAM cache so a repeat public-ID search can return before any download or parsing.
        """
        try:
            g = self.get_gallery(db_id)
        except KeyError:
            return
        public_key = tuple(public_key)
        cache_key = tuple(cache_key)
        if not public_key or len(cache_key) != 5 or cache_key[0] != g.id:
            return
        wants_meta = isinstance(query, dict)
        if wants_meta:
            try:
                stored = self._public_query_cache.put(("public-query", cache_key), dict(query))
            except (TypeError, ValueError):
                stored = False
            if not stored:
                return
        self._public_aliases.put((g.id, *public_key), (cache_key, wants_meta))

    def lookup_public_id(self, db_id: str, public_key: tuple, alpha: float, top: int) -> dict | None:
        """Return a cached local-database search for a public-ID key, without source I/O.

        Aliases point at the alpha-independent wide search entry. The returned hit list is
        reselected for the requested conformal alpha, and a smaller display cap is derived
        from a larger cached run; a larger cap than the cached run is treated as a miss.
        """
        t0 = time.monotonic()
        g = self.get_gallery(db_id)
        conformal_operating_point(g.kind, alpha)   # validates alpha
        public_key = tuple(public_key)
        alias_key = (g.id, *public_key)
        alias = self._public_aliases.get(alias_key)
        if alias is None:
            return None
        if isinstance(alias, tuple) and len(alias) == 2 and isinstance(alias[1], bool):
            cache_key, wants_meta = alias
        else:
            cache_key, wants_meta = alias, False
        cache_key = tuple(cache_key)
        if len(cache_key) != 5 or cache_key[0] != g.id:
            self._public_aliases.discard(alias_key)
            return None
        cap = max(1, min(int(top), DISPLAY_CAP))
        try:
            cached_cap = int(cache_key[-1])
        except (TypeError, ValueError):
            cached_cap = 0
        if cached_cap < cap:
            return None
        wide = self._search_cache.get(cache_key)
        if not isinstance(wide, dict):
            self._public_aliases.discard(alias_key)
            return None

        out = self._assemble(wide, float(alpha), cap=cap)
        qchain_meta = wide.get("query_chain")
        q = dict(qchain_meta) if isinstance(qchain_meta, dict) else {}
        meta = self._public_query_cache.get(("public-query", cache_key))
        if wants_meta and not isinstance(meta, dict):
            self._public_aliases.discard(alias_key)
            return None
        if isinstance(meta, dict):
            q.update(meta)
        elif len(public_key) >= 3:
            kind, ident, chain = public_key[:3]
            q.setdefault("kind", kind)
            q.setdefault("id", ident)
            q.setdefault("label", str(ident) + (f" chain {chain}" if chain else ""))
            q.setdefault("chain", chain or None)
        out["query"] = q
        out["cached"] = True
        out["seconds"] = 0.0
        timing_ms = out.get("timing_ms")
        if not isinstance(timing_ms, dict):
            timing_ms = out["timing_ms"] = {}
        timing_ms["total"] = round((time.monotonic() - t0) * 1000.0, 1)
        return out

    def search(
        self,
        qchain: ChainInput,
        db_id: str | None = None,
        top: int = DISPLAY_CAP,
        topk: int | None = None,
        exclude: str | None = None,
        mode: str = "3d",
        acquire_slot: bool = True,
        alpha: float = DEFAULT_ALPHA,
        cache: bool = True,
    ) -> dict:
        """Conformal-recall-controlled search.

        Stage 1 admits every gallery domain whose whole-chain cosine reaches the widest offered
        conformal cutoff (alpha = 0.10); Stage 2 aligns and 3D-rescores all admitted domains. The
        hit list for each offered alpha is then derived from that one run (see
        ``select_conformal_hits``): conformal hits with calibrated P(Fold) / P(Topology) >=
        ``P_CONFIDENT``, best first, capped at ``top``; when fewer than ``FALLBACK_SHOW`` qualify,
        the best borderline conformal candidates fill the list (``high_confidence`` is False on
        those rows). ``hits`` is the list for ``alpha``; ``extra_hits`` holds rows that only the
        other alpha shows, and ``conformal["by_alpha"]`` gives each alpha's ordered ids, so a
        client can switch the recall target without another request. With ``cache=True``,
        results are kept in a small LRU cache. ``topk`` is ignored.
        """
        g = self.get_gallery(db_id)
        if len(qchain.seq) > self.max_residues:
            raise ValueError(f"This chain has {len(qchain.seq):,} residues; the limit is {self.max_residues:,}. Pick another chain or upload a single domain.")
        conformal_operating_point(g.kind, alpha)   # validates alpha
        cap = max(1, min(int(top or DISPLAY_CAP), DISPLAY_CAP))
        use_3d = self.use_3d(mode)
        t_all = time.monotonic()
        key = self.search_cache_key(qchain, g.id, top, exclude, mode) if cache else None
        wide = self._search_cache.get(key) if key is not None else None
        cached = wide is not None
        if wide is None:
            wide = self._search_wide(qchain, g, cap, exclude, use_3d, acquire_slot)
            if key is not None:
                self._search_cache.put(key, wide)
        res = self._assemble(wide, alpha)
        res["cached"] = cached
        res["timing_ms"]["total"] = round((time.monotonic() - t_all) * 1000.0, 1) if cached else wide["timing_ms"]["total"]
        res["query"] = dict(L=len(qchain.seq), seq=qchain.seq, labels=qchain.labels)
        return res

    @staticmethod
    def _assemble(wide: dict, alpha: float, cap: int | None = None) -> dict:
        """Build the response for ``alpha`` from a cached wide run (shallow copies only)."""
        ak = alpha_key(alpha)
        by_alpha = wide["by_alpha"]
        wide_cap = int(wide["cap"])
        out_cap = wide_cap if cap is None else max(1, min(int(cap), wide_cap))
        selections = {
            k: (sel if out_cap == wide_cap else dict(sel, sids=sel["sids"][:out_cap]))
            for k, sel in by_alpha.items()
        }
        cur = selections[ak]
        pool_hits = wide["pool"]
        hits = [dict(pool_hits[sid], rank=i + 1, conformal_pass=pool_hits[sid]["conformal_pass_by_alpha"][ak])
                for i, sid in enumerate(cur["sids"])]
        shown = set(cur["sids"])
        extra = []
        for k, sel in selections.items():
            for sid in sel["sids"]:
                if sid not in shown:
                    shown.add(sid)
                    extra.append(dict(pool_hits[sid]))
        conformal = dict(cur["op"])
        conformal.update({k: v for k, v in cur.items() if k not in ("op", "sids")})
        conformal.update(
            stage1_lambda=round(cur["op"]["stage1_lambda"], 4),
            n_shown=len(hits),
            display_cap=out_cap,
            alpha_cutoffs={k: round(v["op"]["stage1_lambda"], 4) for k, v in by_alpha.items()},
            n_passing_by_alpha={k: v["n_conformal"] for k, v in by_alpha.items()},
            by_alpha={
                k: dict({kk: vv for kk, vv in selections[k].items() if kk not in ("op",)},
                        alpha=v["op"]["alpha"], recall_target=v["op"]["recall_target"],
                        stage1_lambda=round(v["op"]["stage1_lambda"], 4), heldout_cfnr=v["op"]["heldout_cfnr"],
                        n_shown=len(selections[k]["sids"]))
                for k, v in by_alpha.items()
            },
            wide_alpha=wide["wide_alpha"],
        )
        out = {k: v for k, v in wide.items() if k not in ("pool", "by_alpha", "cap", "wide_alpha", "query_chain")}
        out.update(hits=hits, extra_hits=extra, conformal=conformal, timing_ms=dict(wide["timing_ms"]),
                   stage1_topk=cur["n_stage1"])
        return out

    def _search_wide(self, qchain: ChainInput, g: MmapGallery, cap: int, exclude: str | None,
                     use_3d: bool, acquire_slot: bool) -> dict:
        """Run the kernel once at the widest conformal cutoff and derive every alpha's hit list."""
        t_all = time.monotonic()
        wide_op = conformal_operating_point(g.kind, ALPHA_WIDE)
        min_k = min(STAGE1_MIN_K, g.n_alignable)
        if g.stage1_max_k:
            min_k = min(min_k, g.stage1_max_k)
        use_conf = qchain.conf is not None or bool(getattr(g, "has_conf", False))

        if acquire_slot:
            self.slots.acquire()
        try:
            t_feat0 = time.monotonic()
            entry = self._featurize_entry(qchain, QUERY)
            feat_ms = (time.monotonic() - t_feat0) * 1000.0

            with tempfile.TemporaryDirectory(prefix="zerop_q_") as td_s:
                td = Path(td_s)
                qdb = self._build_temp_db(td, "q", [entry])
                hits_tsv = td / "hits.tsv"
                aln_tsv = td / "aln.tsv"
                pre_tsv = td / "pre3d.tsv"
                timing_json = td / "timing.json"

                cmd = [
                    self.binary,
                    "search",
                    str(qdb),
                    str(g.prefix),
                    str(hits_tsv),
                    "--stage1-thresh", repr(float(wide_op["stage1_lambda"])),
                    "--stage1-min-k", str(min_k),
                    "--threads", str(self.threads),
                    "--prec", "int8",
                    "--aa-weight", "1.4",
                    "--rev",
                    "--comp-bias",
                    "--dump-pre3d", str(pre_tsv),
                    "--dump-aln", str(aln_tsv),
                    # alignments for the hits of every offered alpha; up to min_k sub-cutoff
                    # neighbours can outrank the hits we keep
                    "--dump-top", str(len(CONFORMAL_ALPHAS) * cap + min_k),
                    "--timing-json", str(timing_json),
                ]
                if g.stage1_max_k > 0:
                    cmd += ["--stage1-max-k", str(g.stage1_max_k)]
                if use_3d:
                    cmd.append(self.rescore3d_flag)
                    if self.vec3d:
                        cmd.append("--vec3d")
                    if self.tm_fast1:
                        cmd.append("--tm-fast1")
                if use_conf:
                    cmd.append("--conf-weight")
                if exclude:
                    cmd += ["--exclude-name", exclude]
                else:
                    cmd.append("--no-exclude-self")

                env = dict(os.environ, OMP_NUM_THREADS=str(self.threads))
                t0 = time.monotonic()
                r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=180)
                search_ms = (time.monotonic() - t0) * 1000.0
                if r.returncode != 0:
                    raise RuntimeError(f"search failed: {r.stderr[-500:]}")

                ordered_rows = []
                for line in hits_tsv.read_text().splitlines():
                    parts = line.split("\t")
                    if len(parts) < 3:
                        continue
                    sid = parts[1]
                    score = float(parts[2])
                    lddt = float(parts[3]) if len(parts) > 3 else 0.0
                    tm = float(parts[4]) if len(parts) > 4 else 0.0
                    ordered_rows.append((sid, dict(score=score, lddt=lddt, approx_tm=tm)))
                ordered_rows.sort(key=lambda x: -x[1]["score"])   # stable: keeps kernel order on ties

                # Stage-1 cosine for every admitted target (column 8 of the pre-3D dump, all candidates)
                stage1: dict[str, float] = {}
                if pre_tsv.exists():
                    for line in pre_tsv.read_text().splitlines():
                        p = line.split("\t")
                        if len(p) >= 8:
                            try:
                                stage1[p[1]] = float(p[7])
                            except ValueError:
                                pass

                paths: dict[str, list[tuple[int, int]]] = {}
                if aln_tsv.exists():
                    for line in aln_tsv.read_text().splitlines():
                        p = line.split("\t")
                        if len(p) >= 4 and p[3]:
                            paths[p[1]] = [tuple(int(v) for v in x.split(":")) for x in p[3].split(",")]
                        elif len(p) >= 2:
                            paths[p[1]] = []

                timing = json.loads(timing_json.read_text()) if timing_json.exists() else {}
        finally:
            if acquire_slot:
                self.slots.release()

        # Use the calibration table for the active 3D score.
        lut = self.sva_for(g) if use_3d else None
        sva_ok = lut is not None
        probs: dict[str, tuple[float, float, float]] | None = None
        prob_bounds: dict[str, tuple[float, float, float, float, float, float]] | None = None
        if sva_ok:
            probs = {}
            prob_bounds = {}
            if ordered_rows:
                pred = lut.predict([row["score"] for _, row in ordered_rows])
                has_bounds = all(k in pred for k in ("fam_p_low", "fam_p_high", "sfam_p_low", "sfam_p_high", "fold_p_low", "fold_p_high"))
                for i, (sid, _) in enumerate(ordered_rows):
                    probs[sid] = (float(pred["fam_p"][i]), float(pred["sfam_p"][i]), float(pred["fold_p"][i]))
                    if has_bounds:
                        prob_bounds[sid] = (
                            float(pred["fam_p_low"][i]), float(pred["fam_p_high"][i]),
                            float(pred["sfam_p_low"][i]), float(pred["sfam_p_high"][i]),
                            float(pred["fold_p_low"][i]), float(pred["fold_p_high"][i]),
                        )

        by_alpha: dict[str, dict] = {}
        for a in CONFORMAL_ALPHAS:
            op = conformal_operating_point(g.kind, a)
            sel = select_conformal_hits(ordered_rows, stage1, probs, float(op["stage1_lambda"]), cap, min_k)
            sel.update(op=op, p_min=P_CONFIDENT if sva_ok else None)
            by_alpha[alpha_key(a)] = sel

        rows_by_sid = dict(ordered_rows)
        lam_wide32 = float(np.float32(wide_op["stage1_lambda"]))
        pool_hits: dict[str, dict] = {}
        for sel in by_alpha.values():
            lam32 = float(np.float32(sel["op"]["stage1_lambda"]))
            for sid in sel["sids"]:
                if sid in pool_hits:
                    continue
                row = rows_by_sid[sid]
                m = g.get_meta(sid)
                tseq, tca = g.get_seq_ca(sid)
                h = self._describe(qchain, tseq, tca, row, paths.get(sid, []))
                h.update(
                    sid=sid,
                    L=len(tseq),
                    sccs=m.get("sccs", ""),
                    pdb=m.get("pdb", ""),
                    region=m.get("region", ""),
                    cl=m.get("cl", ""),
                    fold=m.get("fold", ""),
                    superfamily=m.get("superfamily", ""),
                    family=m.get("family", ""),
                    protein=m.get("protein", sid),
                    species=m.get("species", ""),
                )
                if m.get("title"):
                    h["title"] = m["title"]
                if m.get("chain"):
                    h["chain"] = m["chain"]
                if m.get("uniprot"):
                    h["uniprot"] = m["uniprot"]
                if sid in stage1:
                    h["stage1_cos"] = round(stage1[sid], 4)
                    h["stage1_score"] = round(stage1[sid], 6)
                h["conformal_pass"] = stage1.get(sid, lam_wide32) >= lam_wide32
                if probs is not None and sid in probs:
                    h["p_fam"] = round(probs[sid][0], 3)
                    h["p_sfam"] = round(probs[sid][1], 3)
                    h["p_fold"] = round(probs[sid][2], 3)
                    if prob_bounds is not None and sid in prob_bounds:
                        b = prob_bounds[sid]
                        h["p_fam_lo"], h["p_fam_hi"] = round(b[0], 3), round(b[1], 3)
                        h["p_sfam_lo"], h["p_sfam_hi"] = round(b[2], 3), round(b[3], 3)
                        h["p_fold_lo"], h["p_fold_hi"] = round(b[4], 3), round(b[5], 3)
                    h["high_confidence"] = bool(probs[sid][2] >= P_CONFIDENT)
                pool_hits[sid] = h
        # conformal_pass is per alpha; store the per-alpha flag on each row for client-side filtering
        for h in pool_hits.values():
            s1 = stage1.get(h["sid"])
            h["conformal_pass_by_alpha"] = {
                k: (s1 is None or s1 >= float(np.float32(v["op"]["stage1_lambda"]))) for k, v in by_alpha.items()
            }

        total_ms = (time.monotonic() - t_all) * 1000.0
        return dict(
            db=g.id,
            db_label=g.label,
            db_kind=g.kind,
            searched=g.n_alignable,
            stage1_topk=len(ordered_rows),
            mode="3d" if use_3d else "1d",
            scoring_profile=dict(vec3d=self.vec3d, tm_fast1=self.tm_fast1, sva_applied=sva_ok, conf_weight=use_conf),
            seconds=round(search_ms / 1000.0, 4),
            timing_ms=dict(
                featurize=round(feat_ms, 1),
                stage1=round(float(timing.get("stage1_ms_per_query", 0.0)), 1),
                stage2=round(float(timing.get("stage2_ms_per_query", 0.0)), 1),
                kernel=round(float(timing.get("internal_ms_per_query", search_ms)), 1),
                total=round(total_ms, 1),
            ),
            pool=pool_hits,
            by_alpha=by_alpha,
            cap=cap,
            wide_alpha=ALPHA_WIDE,
            query_chain=dict(pdb=qchain.pdb, L=len(qchain.seq), seq=qchain.seq, labels=list(qchain.labels)),
        )

    def align(self, a: ChainInput, b: ChainInput, mode: str = "3d", acquire_slot: bool = True) -> dict:
        if len(a.seq) > self.max_residues:
            raise ValueError(f"Structure A has {len(a.seq):,} residues; the limit is {self.max_residues:,}.")
        if len(b.seq) > self.max_residues:
            raise ValueError(f"Structure B has {len(b.seq):,} residues; the limit is {self.max_residues:,}.")
        t_all = time.monotonic()
        use_3d = self.use_3d(mode)
        use_conf = (a.conf is not None) or (b.conf is not None)

        if acquire_slot:
            self.slots.acquire()
        try:
            ea = self._featurize_entry(a, QUERY)
            eb = self._featurize_entry(b, TARGET)

            with tempfile.TemporaryDirectory(prefix="zerop_p_") as td_s:
                td = Path(td_s)
                qdb = self._build_temp_db(td, "a", [ea])
                tdb = self._build_temp_db(td, "b", [eb])
                hits_tsv = td / "hits.tsv"
                aln_tsv = td / "aln.tsv"
                cmd = [
                    self.binary,
                    "search",
                    str(qdb),
                    str(tdb),
                    str(hits_tsv),
                    "--topk", "1",
                    "--max-out", "1",
                    "--threads", "1",
                    "--prec", "int8",
                    "--aa-weight", "1.4",
                    "--rev",
                    "--comp-bias",
                    "--no-exclude-self",
                    "--dump-aln", str(aln_tsv),
                    "--dump-top", "1",
                ]
                if use_3d:
                    cmd.append(self.rescore3d_flag)
                    if self.vec3d:
                        cmd.append("--vec3d")
                    if self.tm_fast1:
                        cmd.append("--tm-fast1")
                if use_conf:
                    cmd.append("--conf-weight")
                t0 = time.monotonic()
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
                secs = time.monotonic() - t0
                if r.returncode != 0:
                    raise RuntimeError(f"pairwise align failed: {r.stderr[-500:]}")
                lines = hits_tsv.read_text().splitlines()
                if not lines:
                    row = dict(score=0.0, lddt=0.0, approx_tm=0.0)
                else:
                    parts = lines[0].split("\t")
                    row = dict(
                        score=float(parts[2]),
                        lddt=float(parts[3]) if len(parts) > 3 else 0.0,
                        approx_tm=float(parts[4]) if len(parts) > 4 else 0.0,
                    )
                path = []
                if aln_tsv.exists():
                    alines = aln_tsv.read_text().splitlines()
                    if alines:
                        p = alines[0].split("\t")
                        if len(p) >= 4 and p[3]:
                            path = [tuple(int(v) for v in x.split(":")) for x in p[3].split(",")]
        finally:
            if acquire_slot:
                self.slots.release()

        res = self._describe(a, b.seq, b.bb[:, 1], row, path)
        res.update(
            mode="3d" if use_3d else "1d",
            scoring_profile=dict(vec3d=self.vec3d, tm_fast1=self.tm_fast1, conf_weight=use_conf),
            seconds=round(secs, 4),
            total_ms=round((time.monotonic() - t_all) * 1000.0, 1),
            query=dict(L=len(a.seq), seq=a.seq, labels=a.labels),
            target=dict(L=len(b.seq), seq=b.seq, labels=b.labels),
        )
        return res
