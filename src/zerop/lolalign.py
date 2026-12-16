"""Re-rank a 0p shortlist with an external Foldseek executable or LoL-align library."""

from __future__ import annotations

import csv
import ctypes
import gzip
import math
import mmap
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import zlib
from collections import defaultdict
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, fields
from itertools import groupby, product
from pathlib import Path
from typing import Callable, Iterable, Iterator, Sequence, Union

import numpy as np

from . import constants as K
from .calibrate import SVALookup, Stage2CRCLookup, default_cal_table, normalize_crc_level, sva_table_name
from .io import Entry, load_set
from .search import Hit, collect_structures, featurize_files
from .structure import STRUCT_SUFFIXES, THREE_TO_ONE, is_cif_path, is_gzip_path, structure_stem

_Path = Union[str, os.PathLike]
_PATH_SYMBOL = "run_lol_var_lorentz_t548_path_omp"
_SCORE_SYMBOL = "run_lol_var_lorentz_t548_omp"
_BACKENDS = ("auto", "foldseek", "0p-lib")
_SOURCE_HINT = ("Check the sources supplied with --query-db / --query and --target-db / --target "
                "(or --query-fsdb / --target-fsdb).")
_LIB_MAX_RESIDUES = 2048


class LolAlignNotFound(RuntimeError):
    """The requested LoL-align executable or shared library is unavailable."""


def _foldseek_path(bin_path: _Path | None) -> Path | None:
    candidate = bin_path or os.environ.get("ZEROP_FOLDSEEK_BIN") or shutil.which("foldseek")
    return Path(candidate).expanduser().absolute() if candidate else None


def find_foldseek_lolalign(bin_path: _Path | None = None) -> Path:
    """Find Foldseek and verify that it supports the lolalign command."""
    setup = "Install a Foldseek build with lolalign or set --foldseek-bin / ZEROP_FOLDSEEK_BIN."
    try:
        exe = _foldseek_path(bin_path)
    except (OSError, RuntimeError) as exc:
        raise LolAlignNotFound(f"Could not resolve the Foldseek path: {exc}. {setup}") from exc
    if exe is None:
        raise LolAlignNotFound(f"Foldseek was not found. {setup}")
    try:
        probe = subprocess.run([str(exe), "lolalign", "-h"], capture_output=True,
                               text=True, errors="replace", timeout=10)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise LolAlignNotFound(f"Could not probe Foldseek at {exe}: {exc}. {setup}") from exc
    help_text = (probe.stdout + probe.stderr).lower()
    missing_command = any(s in help_text for s in ("unknown command", "unrecognized command", "invalid command"))
    if not missing_command and (
        "--lolalign-multidomain" in help_text or (probe.returncode == 0 and "lolalign" in help_text)
    ):
        return exe
    raise LolAlignNotFound(f"Foldseek at {exe} does not support lolalign. {setup}")


def _load_lolalign_lib(path: Path) -> ctypes.CDLL:
    try:
        if not path.is_file():
            raise LolAlignNotFound(f"LoL-align shared library does not exist: {path}")
        lib = ctypes.CDLL(str(path))
    except OSError as exc:
        raise LolAlignNotFound(f"Could not load LoL-align shared library {path}: {exc}") from exc
    if not any(hasattr(lib, symbol) for symbol in (_PATH_SYMBOL, _SCORE_SYMBOL)):
        raise LolAlignNotFound(f"LoL-align shared library {path} must export {_PATH_SYMBOL} or {_SCORE_SYMBOL}.")
    return lib


def find_lolalign_lib(lib_path: _Path | None = None) -> Path:
    """Find and load a user-supplied library exposing either supported LoL-align ABI."""
    candidate = lib_path or os.environ.get("ZEROP_LOLALIGN_LIB")
    if not candidate:
        raise LolAlignNotFound("Pass --lolalign-lib or set ZEROP_LOLALIGN_LIB to a user-built LoL-align shared library.")
    try:
        path = Path(candidate).expanduser().absolute()
    except (OSError, RuntimeError) as exc:
        raise LolAlignNotFound(f"Could not resolve the LoL-align shared library path: {exc}") from exc
    _load_lolalign_lib(path)
    return path


@dataclass(frozen=True)
class _ResolvedBackend:
    name: str
    path: Path


def resolve_backend(
    backend: str = "auto",
    foldseek_bin: _Path | None = None,
    lolalign_lib: _Path | None = None,
) -> _ResolvedBackend:
    """Validate a backend and return its name and the executable or library path."""
    if backend not in _BACKENDS:
        raise ValueError(f"Unknown LoL-align backend {backend!r}; choose from {', '.join(_BACKENDS)}.")
    if backend == "0p-lib" or (backend == "auto" and (lolalign_lib or os.environ.get("ZEROP_LOLALIGN_LIB"))):
        return _ResolvedBackend("0p-lib", find_lolalign_lib(lolalign_lib))
    try:
        return _ResolvedBackend("foldseek", find_foldseek_lolalign(foldseek_bin))
    except LolAlignNotFound as exc:
        if backend == "foldseek":
            raise
        raise LolAlignNotFound(f"{exc} Alternatively, pass --lolalign-lib to use a user-built LoL-align library.") from exc


def detect_lolalign() -> dict[str, str | bool | list[str] | None]:
    """Report discoverable LoL-align dependencies without requiring either backend."""
    foldseek = None
    try:
        foldseek = _foldseek_path(None)
        find_foldseek_lolalign(foldseek)
        has_lolalign = True
    except (RuntimeError, OSError):
        has_lolalign = False
    try:
        lib = find_lolalign_lib()
    except (LolAlignNotFound, OSError):
        lib = None
    return {
        "foldseek": str(foldseek) if foldseek else None,
        "foldseek_has_lolalign": has_lolalign,
        "lolalign_lib": str(lib) if lib else None,
        "available_backends": [name for name, found in (("foldseek", has_lolalign), ("0p-lib", lib)) if found],
    }


_DB_HEADER = struct.Struct("<8sIIIIQIIQ16s")
_DOM_REC = struct.Struct("<QIHHIIII")
_HASH_SLOT = struct.Struct("<II")
_D16_HEADER = struct.Struct("<8sIIQdQIIQQ")
_D16_JUMP_DTYPE = np.dtype([("index", "<u8"), ("ca", "<f4", (3,)), ("pad", "<u4")])
_D16_MAGIC = b"0PCAD16\x00"


def _fnv1a(name: bytes) -> int:
    hash_value = 2166136261
    for byte in name:
        hash_value = ((hash_value ^ byte) * 16777619) & 0xFFFFFFFF
    return hash_value or 1


def _quantize_coord(value: float, scale: float) -> int:
    scaled = value * scale
    return round(scaled) if math.isfinite(scaled) and abs(scaled) < 4e18 else 0


class MmapDbReader:
    """Read sequences, C-alpha coordinates and descriptors from a 0PDBv4 database.

    Use as a context manager to release its mappings. Returned arrays own their
    data. Feature and scale sidecars are opened only on the first get_entry call.
    """

    def __init__(self, prefix: _Path):
        self.prefix = Path(prefix)
        self._stack = ExitStack()
        with self._stack:
            self._read_meta()
            self._aa = self._map(".aa", self._total_res)
            self._read_ca()
            self._stack = self._stack.pop_all()
        self._feat: mmap.mmap | bytes | None = None
        self._scales: mmap.mmap | bytes | None = None

    def __enter__(self) -> MmapDbReader:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        """Release the memory mappings."""
        self._stack.close()

    def _map(self, suffix: str, min_size: int = 0) -> mmap.mmap | bytes:
        path = Path(f"{self.prefix}{suffix}")
        with path.open("rb") as stream:
            size = os.fstat(stream.fileno()).st_size
            if size < min_size:
                raise ValueError(f"Truncated 0p mmap sidecar {path}")
            if size == 0:
                return b""
            return self._stack.enter_context(mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ))

    def _read_meta(self) -> None:
        self._meta = self._map(".meta", _DB_HEADER.size)
        magic, self._n_doms, _, self._dim, _, self._total_res, _, hash_cap, names_size, _ = (
            _DB_HEADER.unpack_from(self._meta)
        )
        if not magic.startswith(b"0PDBv4"):
            raise ValueError(f"Invalid 0PDBv4 header in {self.prefix}.meta")
        if hash_cap == 0 or hash_cap & (hash_cap - 1):
            raise ValueError(f"Invalid 0PDBv4 hash table capacity in {self.prefix}.meta")
        self._hash_cap = hash_cap
        self._hash_start = _DB_HEADER.size + self._n_doms * _DOM_REC.size
        self._names_start = self._hash_start + hash_cap * _HASH_SLOT.size
        self._names_size = names_size
        if self._names_start + names_size > len(self._meta):
            raise ValueError(f"Truncated 0PDBv4 names table in {self.prefix}.meta")

    def _find_record(self, name: str) -> tuple[int, int, int] | None:
        encoded = name.encode("utf-8")
        name_hash = _fnv1a(encoded)
        mask = self._hash_cap - 1
        slot = name_hash & mask
        for _ in range(self._hash_cap):
            offset = self._hash_start + slot * _HASH_SLOT.size
            slot_hash, dom_id = _HASH_SLOT.unpack_from(self._meta, offset)
            if dom_id == 0xFFFFFFFF:
                return None
            if dom_id >= self._n_doms:
                raise ValueError(f"Invalid domain ID {dom_id} in {self.prefix}.meta hash table")
            if slot_hash == name_hash:
                offset = _DB_HEADER.size + dom_id * _DOM_REC.size
                res_off, name_off, name_len, length, *_ = _DOM_REC.unpack_from(self._meta, offset)
                if name_off + name_len > self._names_size or res_off + length > self._total_res:
                    raise ValueError(f"Invalid domain record {dom_id} in {self.prefix}.meta")
                start = self._names_start + name_off
                if self._meta[start:start + name_len] == encoded:
                    return dom_id, res_off, length
            slot = (slot + 1) & mask
        raise ValueError(f"No empty slots in {self.prefix}.meta hash table")

    def find_name(self, name: str) -> int | None:
        """Return the on-disk domain ID for a name, or None if it is absent."""
        record = self._find_record(name)
        return record[0] if record is not None else None

    def _require_record(self, name: str) -> tuple[int, int, int]:
        record = self._find_record(name)
        if record is None:
            raise ValueError(f"Structure {name!r} is missing from 0p database {self.prefix}. {_SOURCE_HINT}")
        return record

    def _read_ca(self) -> None:
        compressed = Path(f"{self.prefix}.ca_d16").exists()
        suffix = ".ca_d16" if compressed else ".ca"
        self._ca = self._map(suffix)
        self._is_d16 = self._ca[:8] == _D16_MAGIC
        if not self._is_d16:
            if compressed:
                raise ValueError(f"Missing 0PCAD16 magic in {self.prefix}{suffix}")
            if len(self._ca) < self._total_res * 12:
                raise ValueError(f"Truncated 0p mmap sidecar {self.prefix}{suffix}")
            return

        path = f"{self.prefix}{suffix}"
        if len(self._ca) < _D16_HEADER.size:
            raise ValueError(f"Truncated 0PCAD16 header in {path}")
        _, version, n_doms, total_res, scale, n_jumps, flags, _, crc, _ = _D16_HEADER.unpack_from(self._ca)
        if (version not in (1, 2) or n_doms != self._n_doms or total_res != self._total_res
                or not math.isfinite(scale) or scale <= 0):
            raise ValueError(f"Invalid 0PCAD16 header in {path}")
        if flags & 1:
            start = _DB_HEADER.size
            end = start + n_doms * _DOM_REC.size
            with memoryview(self._meta)[start:end] as records:
                if zlib.crc32(records) != crc:
                    raise ValueError(f"0PCAD16 DomRec CRC32 mismatch in {path}")
        self._scale = scale
        self._deltas_start = _D16_HEADER.size + n_doms * 12
        jumps_start = (self._deltas_start + total_res * 6 + 7) & ~7
        end = jumps_start + n_jumps * _D16_JUMP_DTYPE.itemsize
        if version == 2:
            end += (total_res + 7) // 8
        if len(self._ca) < end:
            raise ValueError(f"Truncated 0PCAD16 file {path}")
        self._jumps = np.frombuffer(self._ca, dtype=_D16_JUMP_DTYPE, count=n_jumps, offset=jumps_start)
        # Release the NumPy view before closing its mapping.
        self._stack.callback(setattr, self, "_jumps", None)
        if n_jumps and (int(self._jumps["index"][-1]) >= total_res
                        or np.any(self._jumps["index"][1:] <= self._jumps["index"][:-1])):
            raise ValueError(f"Invalid 0PCAD16 jump indices in {path}")

    def _decode_d16(self, dom_id: int, start: int, length: int) -> np.ndarray:
        anchor = struct.unpack_from("<3f", self._ca, _D16_HEADER.size + dom_id * 12)
        delta_off = self._deltas_start + start * 6
        deltas = np.frombuffer(self._ca[delta_off:delta_off + length * 6], "<i2").reshape(3, length).T
        ca = np.empty((length, 3), dtype=np.float32)
        ca[0] = anchor
        tail = deltas[1:]
        if not np.any(tail == -32768):
            base = [_quantize_coord(v, self._scale) for v in anchor]
            ca[1:] = (np.cumsum(tail, axis=0, dtype=np.int64) + base) / self._scale
            return ca
        base = [_quantize_coord(v, self._scale) for v in anchor]
        for i, delta in enumerate(tail, 1):
            if -32768 in delta:
                residue = np.uint64(start + i)
                jump_id = np.searchsorted(self._jumps["index"], residue)
                if jump_id == len(self._jumps) or self._jumps["index"][jump_id] != residue:
                    raise ValueError(f"Missing 0PCAD16 jump entry at residue {residue}")
                jump = self._jumps["ca"][jump_id].tolist()
                ca[i] = jump
                base = [_quantize_coord(v, self._scale) for v in jump]
            else:
                base = [v + int(d) for v, d in zip(base, delta)]
                ca[i] = [v / self._scale for v in base]
        return ca

    def get_seq_ca(self, name: str) -> tuple[str, np.ndarray]:
        """Return the sequence and an (L, 3) float32 C-alpha trace for a name."""
        return self._seq_ca(*self._require_record(name))

    def _seq_ca(self, dom_id: int, start: int, length: int) -> tuple[str, np.ndarray]:
        seq = "".join(K.B62_ORDER[b] if b < len(K.B62_ORDER) else "A" for b in self._aa[start:start + length])
        if self._is_d16 and length:
            return seq, self._decode_d16(dom_id, start, length)
        xyz = np.frombuffer(self._ca[start * 12:(start + length) * 12], "<f4")
        return seq, xyz.reshape(3, length).T.astype(np.float32, copy=True)

    def get_entry(self, name: str) -> Entry:
        """Return a sequence, C-alpha trace and dequantized per-residue descriptors."""
        dom_id, start, length = self._require_record(name)
        seq, ca = self._seq_ca(dom_id, start, length)
        if self._feat is None:
            self._feat = self._map(".feat_u8", self._total_res * self._dim)
        if self._scales is None:
            self._scales = self._map(".rscale_f32", self._total_res * 4)
        end = start + length
        q = np.frombuffer(self._feat[start * self._dim:end * self._dim], "u1").reshape(length, self._dim)
        scale = np.frombuffer(self._scales[start * 4:end * 4], "<f4")
        feat = (q.astype(np.float32) - 90.0) * scale[:, None]
        return Entry(name, ca, seq, feat, np.zeros(length, dtype=np.int32))


_ONE_TO_THREE = {one: three for three, one in THREE_TO_ONE.items()}


def write_ca_pdb(path: _Path, seq: str, ca: np.ndarray) -> None:
    """Write a single-chain PDB containing the supplied C-alpha trace."""
    if not 0 < len(seq) <= 9999 or ca.shape != (len(seq), 3) or not np.isfinite(ca).all():
        raise ValueError(f"Cannot write C-alpha PDB {path}: expected 1–9999 residues with finite coordinates")
    with open(path, "w", encoding="ascii") as out:
        for i, (aa, (x, y, z)) in enumerate(zip(seq, ca), 1):
            res = _ONE_TO_THREE.get(aa, "ALA")
            out.write(f"ATOM  {i:5d}  CA  {res} A{i:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C\n")
        out.write("TER\nEND\n")


@dataclass
class LolAlignHit:
    """A LoL-align result joined to the original 0p hit scores."""

    query: str
    target: str
    lol_score: float
    lol_prob: float | None
    zerop_score: float
    zerop_lddt: float | None = None
    zerop_tm: float | None = None
    alnlen: int | None = None
    fident: float | None = None
    qstart: int | None = None
    qend: int | None = None
    tstart: int | None = None
    tend: int | None = None
    lddt: float | None = None
    tm_score: float | None = None
    qaln: str | None = None
    taln: str | None = None


def _read_hits(path: _Path) -> Iterator[Hit]:
    with open(path, encoding="utf-8", newline="") as stream:
        for lineno, row in enumerate(csv.reader(stream, delimiter="\t"), 1):
            if not row or row[:3] == ["query", "target", "score"]:
                continue
            try:
                query, target, score, *extra = row
                if not query or not target:
                    raise ValueError
                lddt, tm = (float(x) if x else None for x in (extra + ["", ""])[:2])
                yield Hit(query, target, float(score), lddt, tm)
            except ValueError as exc:
                raise ValueError(f"{path}:{lineno}: expected query, target, score and optional lddt and tm") from exc


def _shortlist(hits: Iterable[Hit], top: int) -> list[Hit]:
    by_query: dict[str, dict[str, Hit]] = defaultdict(dict)
    for hit in hits:
        targets = by_query[hit.query]
        previous = targets.get(hit.target)
        if previous is None:
            if not top or len(targets) < top:
                targets[hit.target] = hit
        elif hit.score > previous.score:
            targets[hit.target] = hit
    return [hit for targets in by_query.values() for hit in targets.values()]


_SVA_LEVEL_KEYS = {"family": "fam_p", "sfam_excl": "sfam_p", "superfamily": "sfam_p",
                   "fold_excl": "fold_p", "fold": "fold_p"}
_SVA_LEVEL_NAMES = {"fam_p": "family", "sfam_p": "superfamily", "fold_p": "fold"}


@dataclass(frozen=True)
class _ShortlistRule:
    top: int | None = None
    cutoff: float | None = None
    table: str | None = None
    level: str | None = None
    prob_key: str | None = None
    crc: dict | None = None
    min_k: int = 0
    max_k: int = 0


def _shortlist_rule(*, top, fnr, min_prob, min_score, level, cal_table, min_k, max_k,
                    aa_weight=None, score_mode="mit") -> _ShortlistRule:
    if sum(value is not None for value in (top, fnr, min_prob, min_score)) > 1:
        raise ValueError("top, fnr, min_prob, and min_score are mutually exclusive")
    if min_k < 0 or max_k < 0 or (max_k > 0 and min_k > max_k):
        raise ValueError("LoL-align requires min_k and max_k >= 0, with min_k <= max_k when capped")
    if fnr is None and min_prob is None and min_score is None:
        if min_k or max_k:
            raise ValueError("min_k and max_k require fnr, min_prob, or min_score")
        if top is not None and top < 0:
            raise ValueError("LoL-align requires top >= 0")
        return _ShortlistRule(top=100 if top is None else top)
    bounds = dict(min_k=min_k, max_k=max_k)
    if min_score is not None:
        if not math.isfinite(min_score):
            raise ValueError("LoL-align min_score must be finite")
        return _ShortlistRule(cutoff=min_score, **bounds)
    table = default_cal_table(aa_weight, mode=score_mode) if cal_table is None else cal_table
    if fnr is not None:
        crc = Stage2CRCLookup(table, mode=score_mode).threshold(fnr, "sfam_excl" if level is None else level)
        return _ShortlistRule(cutoff=crc["threshold"], table=table, level=crc["level"], crc=crc, **bounds)
    if not math.isfinite(min_prob) or not 0.0 < min_prob <= 1.0:
        raise ValueError("LoL-align min_prob must be finite and in (0, 1]")
    try:
        table = sva_table_name(table, score_mode)
    except KeyError as exc:
        raise ValueError(str(exc)) from exc
    raw_level = "fold" if level is None else level
    resolved_level = "family" if raw_level.strip().lower() == "family" else normalize_crc_level(raw_level)
    return _ShortlistRule(cutoff=min_prob, table=table, level=resolved_level,
                          prob_key=_SVA_LEVEL_KEYS[resolved_level], **bounds)


def _check_rescored_hits(hits: Iterable[Hit]) -> Iterator[Hit]:
    for hit in hits:
        if (hit.lddt is None or hit.tm is None
                or not (math.isfinite(hit.lddt) and math.isfinite(hit.tm))):
            raise ValueError("Calibrated LoL-align selection requires finite lDDT and TM columns. "
                             "Run 0p with --rescore3d on, use --lolalign-min-score (--min-score standalone), "
                             "or override with --lolalign-force-cal (--force standalone).")
        yield hit


def _apply_shortlist(hits: Iterable[Hit], rule: _ShortlistRule, force_cal: bool) -> tuple[list[Hit], int, bool]:
    if rule.top is not None:
        return _shortlist(hits, rule.top), 0, False
    if rule.table is not None and not force_cal:
        hits = _check_rescored_hits(hits)
    available = _shortlist(hits, 0)
    lookup = SVALookup(rule.table) if rule.prob_key is not None else None
    selected = []
    clipped = False
    for _, group in groupby(available, key=lambda hit: hit.query):
        q_hits = sorted(group, key=lambda hit: hit.score, reverse=True)
        if lookup is None:
            kept = [hit for hit in q_hits if hit.score >= rule.cutoff]
        else:
            probs = lookup.predict([hit.score for hit in q_hits])[rule.prob_key]
            kept = [hit for hit, prob in zip(q_hits, probs) if prob >= rule.cutoff]
        if len(kept) < rule.min_k:
            kept = q_hits[:rule.min_k]
        if rule.max_k and len(kept) > rule.max_k:
            kept = kept[:rule.max_k]
            clipped = True
        selected.extend(kept)
    return selected, len(available), clipped


def select_lolalign_shortlist(
    hits: Iterable[Hit], *, top: int | None = None, fnr: float | None = None,
    min_prob: float | None = None, min_score: float | None = None, level: str | None = None,
    cal_table: str | None = None, min_k: int = 0, max_k: int = 0, force_cal: bool = False,
    aa_weight: float | None = None, score_mode: str = "mit",
) -> list[Hit]:
    """Select unique hits per query from ranked 0p hits without running a backend."""
    rule = _shortlist_rule(top=top, fnr=fnr, min_prob=min_prob, min_score=min_score, level=level,
                           cal_table=cal_table, min_k=min_k, max_k=max_k, aa_weight=aa_weight, score_mode=score_mode)
    return _apply_shortlist(hits, rule, force_cal)[0]


def _report_shortlist(rule: _ShortlistRule, selected: int, available: int, clipped: bool) -> None:
    if rule.top is not None:
        return
    if rule.crc is not None:
        detail = (f"fnr={rule.crc['alpha_requested']:g} (alpha_certified={rule.crc['alpha_certified']:g}, "
                  f"crc_upper={rule.crc['crc_upper']:g}) score_cutoff={rule.cutoff}")
    elif rule.prob_key is not None:
        detail = f"min_prob={rule.cutoff} (inclusive {_SVA_LEVEL_NAMES[rule.prob_key]} probability)"
    else:
        detail = f"score_cutoff={rule.cutoff}"
    print(f"LoL-align shortlist table={rule.table or '-'} level={rule.level or '-'} "
          f"{detail} selected {selected}/{available} pairs", file=sys.stderr)
    if rule.prob_key is not None and rule.level in ("sfam_excl", "fold_excl"):
        print(f"Warning: SVA min_prob at level={rule.level} uses the inclusive "
              f"{_SVA_LEVEL_NAMES[rule.prob_key]} probability, not an exclusive probability.", file=sys.stderr)
    if rule.crc is not None and rule.cutoff <= 0.0:
        print(f"Warning: CRC cutoff for {rule.table}/{rule.level} at FNR {rule.crc['alpha_requested']:g} "
              f"is {rule.cutoff:g}, keeping all nonnegative Stage-2 hits "
              f"(calibration mean_k={rule.crc['mean_k_cal']:g}). "
              "Use a higher FNR target or --lolalign-max-k (--max-k standalone) to bound work.", file=sys.stderr)
    if rule.crc is not None and clipped:
        print(f"Warning: LoL-align max_k={rule.max_k} clipped the shortlist for at least one query. "
              "Clipping relaxes the unclipped CRC bound.", file=sys.stderr)


def _write_hits(out: _Path, hits: Sequence[LolAlignHit], include_aln_seq: bool) -> None:
    names = [f.name for f in fields(LolAlignHit)]
    if not include_aln_seq:
        names = names[:-2]
    if str(out) in ("-", "/dev/stdout"):
        stream = nullcontext(sys.stdout)
    else:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        stream = open(out, "w", encoding="utf-8", newline="")
    with stream as destination:
        writer = csv.writer(destination, delimiter="\t", lineterminator="\n")
        writer.writerow(names)
        writer.writerows([getattr(hit, name) for name in names] for hit in hits)


@dataclass(frozen=True)
class _Source:
    paths: Sequence[_Path] | _Path | None
    db: _Path | None
    fsdb: _Path | None
    entries: Iterable[Entry] | None

    def __post_init__(self) -> None:
        count = sum(x is not None for x in (self.paths, self.db, self.fsdb))
        if count > 1 or (count == 0 and self.entries is None) or (
            self.entries is not None and (self.db is not None or self.fsdb is not None)
        ):
            raise ValueError("Supply one source per side: structures, a featurize prefix, a 0p DB, "
                             "a Foldseek DB, or precomputed entries for structures.")

    def inputs(self) -> Sequence[_Path]:
        if isinstance(self.paths, (str, os.PathLike)):
            return (self.paths,)
        return self.paths or ()

    def prefix(self) -> _Path | None:
        paths = self.inputs()
        if len(paths) == 1 and Path(f"{paths[0]}.coords.bin").is_file():
            return paths[0]
        return None

    def raw_files(self, names: Iterable[str]) -> dict[str, Path]:
        wanted = set(names)
        paths: dict[str, Path] = {}
        try:
            structures = collect_structures(self.inputs())
        except ValueError as exc:
            raise ValueError(f"{exc} in the supplied source. {_SOURCE_HINT}") from exc
        for path in structures:
            name = structure_stem(path)
            if name in wanted:
                if name in paths:
                    raise ValueError(f"Duplicate structure name {name!r} in {paths[name]} and {path}")
                paths[name] = path
        _require_names(wanted, paths)
        return paths


def _require_names(names: Iterable[str], found: Iterable[str]) -> None:
    missing = sorted(set(names).difference(found))
    if missing:
        raise ValueError(f"Shortlisted structures missing from the supplied source: {', '.join(missing[:10])}. "
                         f"{_SOURCE_HINT}")


def _entries_for(
    source: _Source, names: Sequence[str], open_db: Callable[[_Path], MmapDbReader], workers: int | None,
) -> dict[str, Entry]:
    if source.db is not None:
        db = open_db(source.db)
        return {name: db.get_entry(name) for name in names}
    prefix = source.prefix()
    if source.entries is not None:
        entries = source.entries
    elif prefix is not None:
        entries = load_set(prefix)
    else:
        paths = source.raw_files(names)
        entries = featurize_files([paths[name] for name in names], workers=workers)
    wanted = set(names)
    result: dict[str, Entry] = {}
    for entry in entries:
        if entry.name in wanted:
            if entry.name in result:
                raise ValueError(f"Duplicate precomputed structure name {entry.name!r}")
            result[entry.name] = entry
    _require_names(wanted, result)
    return result


def _run_foldseek(exe: Path, command: str, *args: _Path) -> None:
    result = subprocess.run([str(exe), command, *map(str, args)], capture_output=True,
                            text=True, errors="replace")
    if result.returncode:
        message = result.stderr.strip() or result.stdout.strip()
        status = f"Foldseek {command} failed (exit {result.returncode})"
        raise RuntimeError(f"{status}: {message}" if message else status)


def _stage_foldseek_db(
    source: _Source, names: Sequence[str], workdir: Path, label: str,
    open_db: Callable[[_Path], MmapDbReader], exe: Path, options: tuple[str, ...],
) -> tuple[Path, dict[str, str]]:
    staging = workdir / f"{label}_stage"
    staging.mkdir()
    labels = {name: f"{label}{i}" for i, name in enumerate(names)}
    if source.paths is not None and source.prefix() is None:
        files = source.raw_files(names)
        for name, safe in labels.items():
            path = files[name]
            dest = staging / (safe + (".cif" if is_cif_path(path) else ".pdb"))
            if is_gzip_path(path):
                with gzip.open(path, "rb") as src, dest.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
            else:
                shutil.copyfile(path, dest)
    else:
        if source.db is not None:
            get_seq_ca = open_db(source.db).get_seq_ca
        else:
            entries = _entries_for(source, names, open_db, workers=None)

            def get_seq_ca(name: str) -> tuple[str, np.ndarray]:
                entry = entries[name]
                return entry.seq, entry.ca

        for name, safe in labels.items():
            write_ca_pdb(staging / f"{safe}.pdb", *get_seq_ca(name))
    fsdb = workdir / f"{label}_db"
    _run_foldseek(exe, "createdb", staging, fsdb, *options)
    return fsdb, labels


def _read_foldseek_headers(fsdb: _Path) -> dict[int, str]:
    """Read numeric keys and the identifier (first token) from a Foldseek header DB."""
    path = Path(f"{fsdb}_h")
    index = Path(f"{path}.index")
    headers = {}
    with path.open("rb") as blob, index.open(encoding="ascii") as rows:
        for lineno, line in enumerate(rows, 1):
            try:
                key, offset, size = map(int, line.split())
                if key < 0 or offset < 0 or size <= 0 or key in headers:
                    raise ValueError
                blob.seek(offset)
                data = blob.read(size)
                if len(data) != size or not data.endswith(b"\x00"):
                    raise ValueError
                headers[key] = data.rstrip(b"\x00").decode("utf-8").split()[0]
            except (ValueError, IndexError) as exc:
                raise ValueError(f"Invalid Foldseek header record in {index}:{lineno}") from exc
    return headers


def _strip_structure_suffix(name: str) -> str:
    if name.lower().endswith(STRUCT_SUFFIXES):
        return structure_stem(name)
    return name[:-3] if name.lower().endswith(".gz") else name


def _header_keys(headers: dict[int, str]) -> tuple[dict[str, int | None], dict[str, int | None]]:
    exact: dict[str, int | None] = {}
    stripped: dict[str, int | None] = {}
    for key, name in headers.items():
        stem = _strip_structure_suffix(name)
        exact[name] = None if name in exact else key
        stripped[stem] = None if stem in stripped else key
    return exact, stripped


def _foldseek_source_keys(
    source: _Source, names: Sequence[str], workdir: Path, label: str,
    open_db: Callable[[_Path], MmapDbReader], exe: Path, options: tuple[str, ...],
) -> tuple[Path, dict[str, list[int]], dict[str, int | None]]:
    if source.fsdb is not None:
        db = Path(source.fsdb)
        headers = _read_foldseek_headers(db)
        exact, stripped = _header_keys(headers)
        matched = {}
        unmatched = set()
        for name in names:
            stem = _strip_structure_suffix(name)
            key = exact.get(name, stripped.get(stem))
            matched[name] = [key] if key is not None else []
            if key is None:
                unmatched.add(name)
        if unmatched:
            for key, header in headers.items():
                # Visit every underscore boundary so parent names may themselves contain underscores.
                parent, sep, _ = header.rpartition("_")
                while sep:
                    if parent in unmatched:
                        matched[parent].append(key)
                    parent, sep, _ = parent.rpartition("_")
        return db, matched, exact
    db, staged = _stage_foldseek_db(source, names, workdir, label, open_db, exe, options)
    headers = _read_foldseek_headers(db)
    exact, _ = _header_keys(headers)
    by_file = defaultdict(list)
    for key, name in headers.items():
        # Foldseek can create one entry per chain or model from a staged file.
        by_file[_strip_structure_suffix(name.split("_", 1)[0])].append(key)
    return db, {name: by_file[safe] for name, safe in staged.items()}, exact


def _write_prefilter_db(prefix: Path, candidates: dict[int, Iterable[int]]) -> None:
    """Write a DBTYPE_PREFILTER_RES (7) database with a neutral seed per pair."""
    with prefix.open("wb") as data, Path(f"{prefix}.index").open("w", encoding="ascii") as index:
        for query, targets in sorted(candidates.items()):
            record = "".join(f"{target}\t100\t0\n" for target in targets).encode("ascii") + b"\x00"
            index.write(f"{query}\t{data.tell()}\t{len(record)}\n")
            data.write(record)
    Path(f"{prefix}.dbtype").write_bytes(struct.pack("<I", 7))


def _with_zerop(hit: Hit, score: float, prob: float | None, **alignment) -> LolAlignHit:
    return LolAlignHit(hit.query, hit.target, score, prob, hit.score, hit.lddt, hit.tm, **alignment)


def _foldseek_hits(
    hits: Sequence[Hit], query: _Source, target: _Source, open_db: Callable[[_Path], MmapDbReader],
    exe: Path, threads: int, multidomain: int, candidate_seeds: int, refine_seeds: int, tmp: _Path | None,
    include_aln_seq: bool,
) -> Iterator[LolAlignHit]:
    options = ("--threads", str(threads), "-v", "1")
    with tempfile.TemporaryDirectory(dir=tmp) as directory:
        workdir = Path(directory)
        qdb, qkeys, qexact = _foldseek_source_keys(query, list(dict.fromkeys(h.query for h in hits)),
                                                 workdir, "q", open_db, exe, options)
        tdb, tkeys, texact = _foldseek_source_keys(target, list(dict.fromkeys(h.target for h in hits)),
                                                   workdir, "t", open_db, exe, options)
        pairs: dict[tuple[int, int], list[Hit]] = defaultdict(list)
        candidates: dict[int, dict[int, None]] = defaultdict(dict)
        for hit in hits:
            for qkey, tkey in product(qkeys[hit.query], tkeys[hit.target]):
                candidates[qkey][tkey] = None
                pairs[qkey, tkey].append(hit)
        missing_names = []
        for side, keys in (("query", qkeys), ("target", tkeys)):
            missing = [name for name, matches in keys.items() if not matches]
            if missing:
                missing_names.append(f"{len(missing)} shortlisted {side} name(s) missing or ambiguous in the "
                                     f"Foldseek DB: {', '.join(missing[:10])}.")
        if not pairs:
            details = " ".join(missing_names)
            raise ValueError(f"Zero shortlisted pairs match the Foldseek DB headers. {details} {_SOURCE_HINT}")
        if missing_names:
            print("LoL-align:", *missing_names, _SOURCE_HINT, file=sys.stderr)
        pref, aln, raw = (workdir / name for name in ("pref", "aln", "out.tsv"))
        _write_prefilter_db(pref, candidates)
        _run_foldseek(exe, "lolalign", qdb, tdb, pref, aln,
                      "--lolalign-multidomain", str(multidomain),
                      "--candidate-seeds", str(candidate_seeds), "--refine-seeds", str(refine_seeds),
                      "-a", *options)
        columns = "query,target,evalue,bits,alnlen,fident,qstart,qend,tstart,tend,lddt,alntmscore"
        if include_aln_seq:
            columns += ",qaln,taln"
        _run_foldseek(exe, "convertalis", qdb, tdb, aln, raw, "--format-output", columns, *options)
        with raw.open(encoding="utf-8") as rows:
            for line in rows:
                q, t, score, prob, length, fid, qs, qe, ts, te, lddt, tm, *seqs = line.rstrip("\r\n").split("\t")
                qaln, taln = seqs if include_aln_seq else (None, None)
                for hit in pairs.get((qexact.get(q), texact.get(t)), ()):
                    # lolalign stores its score and probability in the evalue and bits slots.
                    yield _with_zerop(hit, float(score), float(prob), alnlen=int(length), fident=float(fid),
                                      qstart=int(qs), qend=int(qe), tstart=int(ts), tend=int(te),
                                      lddt=float(lddt), tm_score=float(tm), qaln=qaln, taln=taln)


# Standard BLOSUM62 in K.B62_ORDER, as in cpp/blosum62.inc. The ABI takes floats.
_BLOSUM62 = np.array([
    ( 4, -1, -2, -2,  0, -1, -1,  0, -2, -1, -1, -1, -1, -2, -1,  1,  0, -3, -2,  0),
    (-1,  5,  0, -2, -3,  1,  0, -2,  0, -3, -2,  2, -1, -3, -2, -1, -1, -3, -2, -3),
    (-2,  0,  6,  1, -3,  0,  0,  0,  1, -3, -3,  0, -2, -3, -2,  1,  0, -4, -2, -3),
    (-2, -2,  1,  6, -3,  0,  2, -1, -1, -3, -4, -1, -3, -3, -1,  0, -1, -4, -3, -3),
    ( 0, -3, -3, -3,  9, -3, -4, -3, -3, -1, -1, -3, -1, -2, -3, -1, -1, -2, -2, -1),
    (-1,  1,  0,  0, -3,  5,  2, -2,  0, -3, -2,  1,  0, -3, -1,  0, -1, -2, -1, -2),
    (-1,  0,  0,  2, -4,  2,  5, -2,  0, -3, -3,  1, -2, -3, -1,  0, -1, -3, -2, -2),
    ( 0, -2,  0, -1, -3, -2, -2,  6, -2, -4, -4, -2, -3, -3, -2,  0, -2, -2, -3, -3),
    (-2,  0,  1, -1, -3,  0,  0, -2,  8, -3, -3, -1, -2, -1, -2, -1, -2, -2,  2, -3),
    (-1, -3, -3, -3, -1, -3, -3, -4, -3,  4,  2, -3,  1,  0, -3, -2, -1, -3, -1,  3),
    (-1, -2, -3, -4, -1, -2, -3, -4, -3,  2,  4, -2,  2,  0, -3, -2, -1, -2, -1,  1),
    (-1,  2,  0, -1, -3,  1,  1, -2, -1, -3, -2,  5, -1, -3, -1,  0, -1, -3, -2, -2),
    (-1, -1, -2, -3, -1,  0, -2, -3, -2,  1,  2, -1,  5,  0, -2, -1, -1, -1, -1,  1),
    (-2, -3, -3, -3, -2, -3, -3, -3, -1,  0,  0, -3,  0,  6, -4, -2, -2,  1,  3, -1),
    (-1, -2, -2, -1, -3, -1, -1, -2, -2, -3, -3, -1, -2, -4,  7, -1, -1, -4, -3, -2),
    ( 1, -1,  1,  0, -1,  0,  0,  0, -1, -2, -2,  0, -1, -2, -1,  4,  1, -3, -2, -2),
    ( 0, -1,  0, -1, -1, -1, -1, -2, -2, -1, -1, -1, -1, -2, -1,  1,  5, -2, -2,  0),
    (-3, -3, -4, -4, -2, -2, -3, -2, -2, -3, -2, -3, -1,  1, -4, -3, -2, 11,  2, -3),
    (-2, -2, -2, -3, -2, -1, -2, -3,  2, -1, -1, -2, -1,  3, -3, -2, -2,  2,  7, -1),
    ( 0, -3, -3, -3, -1, -2, -2, -3, -3,  3,  1, -2,  1, -1, -2, -2,  0, -3, -1,  4),
], dtype=np.float32)


def _lib_arrays(entry: Entry) -> tuple[np.ndarray, ...]:
    length = len(entry.seq)
    if not 1 <= length <= _LIB_MAX_RESIDUES:
        raise ValueError(f"0p-lib requires chains of 1–{_LIB_MAX_RESIDUES} residues ({entry.name!r} has {length})")
    if entry.ca.shape != (length, 3) or entry.feat.shape != (length, K.DIM):
        raise ValueError(f"Invalid C-alpha or descriptor shape for {entry.name!r}")
    if not np.isfinite(entry.ca).all() or not np.isfinite(entry.feat).all():
        raise ValueError(f"0p-lib requires finite coordinates and descriptors for {entry.name!r}")
    xyz = np.ascontiguousarray(entry.ca.T, dtype=np.float32)
    aa = np.fromiter((max(0, K.B62_ORDER.find(c)) for c in entry.seq), dtype=np.int32, count=length)
    vectors = np.empty((length, K.DIM + 1), dtype=np.float32)
    vectors[:, :K.DIM] = entry.feat * np.float32(math.sqrt(K.COS_SCALE))
    vectors[:, K.DIM] = math.sqrt(-K.COS_SHIFT)
    return xyz[0], xyz[1], xyz[2], aa, vectors


@contextmanager
def _omp_threads(lib: ctypes.CDLL, threads: int) -> Iterator[None]:
    # An OpenMP runtime, when linked by the library, controls the calling thread's team size.
    if hasattr(lib, "omp_get_max_threads") and hasattr(lib, "omp_set_num_threads"):
        get_threads = lib.omp_get_max_threads
        get_threads.argtypes, get_threads.restype = [], ctypes.c_int
        set_threads = lib.omp_set_num_threads
        set_threads.argtypes, set_threads.restype = [ctypes.c_int], None
        previous = get_threads()
        set_threads(threads)
        try:
            yield
        finally:
            set_threads(previous)
    else:
        yield


def _lddt_and_tm(query: np.ndarray, target: np.ndarray, pq: np.ndarray, pt: np.ndarray) -> tuple[float, float]:
    """C-alpha lDDT with full-query neighborhoods and query-normalized Kabsch TM."""
    query = query.astype(np.float64)
    reference, model = query[pq], target[pt].astype(np.float64)
    n, query_length = len(reference), len(query)
    squared_ref = sum((reference[:, d, None] - query[:, d]) ** 2 for d in range(3))
    close = squared_ref < 15.0**2
    close[np.arange(n), pq] = False
    neighbors = close.sum(axis=1)
    i, j = np.triu_indices(n, k=1)
    aligned = close[i, pq[j]]
    i, j = i[aligned], j[aligned]
    errors = np.abs(np.sqrt(squared_ref[i, pq[j]]) - np.linalg.norm(model[i] - model[j], axis=1))
    fractions = sum((errors < threshold).astype(np.float64) for threshold in (0.5, 1, 2, 4)) / 4
    per_residue = np.bincount(i, weights=fractions, minlength=n) + np.bincount(j, weights=fractions, minlength=n)
    has_neighbors = neighbors > 0
    lddt = float(np.mean(per_residue[has_neighbors] / neighbors[has_neighbors])) if np.any(has_neighbors) else 0.0

    x = reference - reference.mean(axis=0)
    y = model - model.mean(axis=0)
    u, _, vt = np.linalg.svd(x.T @ y)
    u[:, -1] *= -1 if np.linalg.det(u @ vt) < 0 else 1
    residual = x @ (u @ vt) - y
    squared = np.sum(residual ** 2, axis=1)
    d0 = max(0.5, 1.24 * np.cbrt(query_length - 15) - 1.8)
    tm = float(np.sum(1.0 / (1.0 + squared / d0**2)) / query_length)
    return lddt, tm


def _path_hit(hit: Hit, score: float, query: Entry, target: Entry, pq: np.ndarray, pt: np.ndarray) -> LolAlignHit:
    if not len(pq):
        return _with_zerop(hit, score, None)
    for path, entry in ((pq, query), (pt, target)):
        if path[0] < 0 or path[-1] >= len(entry.seq) or np.any(np.diff(path) <= 0):
            raise RuntimeError(f"0p-lib returned an invalid alignment path for {entry.name!r}")
    qprev, tprev = int(pq[0]) - 1, int(pt[0]) - 1
    qparts, tparts = [], []
    identical = 0
    for q, t in zip(pq, pt):
        qskip = query.seq[qprev + 1:q]
        tskip = target.seq[tprev + 1:t]
        qa, ta = query.seq[q], target.seq[t]
        qparts.extend((qskip, "-" * len(tskip), qa))
        tparts.extend(("-" * len(qskip), tskip, ta))
        identical += qa == ta
        qprev, tprev = q, t
    qaln, taln = "".join(qparts), "".join(tparts)
    lddt, tm = _lddt_and_tm(query.ca, target.ca, pq, pt)
    return _with_zerop(hit, score, None, alnlen=len(qaln), fident=identical / len(qaln),
                      qstart=int(pq[0]) + 1, qend=int(pq[-1]) + 1,
                      tstart=int(pt[0]) + 1, tend=int(pt[-1]) + 1, lddt=lddt, tm_score=tm,
                      qaln=qaln, taln=taln)


def _offsets(counts: Iterable[int]) -> np.ndarray:
    offsets = np.cumsum([0, *counts], dtype=np.int64)
    if offsets[-1] > np.iinfo(np.int32).max:
        raise ValueError("The 0p-lib batch exceeds its 32-bit offsets. Use a smaller shortlist.")
    return offsets.astype(np.int32)


def _lib_hits(
    hits: Sequence[Hit], query: _Source, target: _Source, open_db: Callable[[_Path], MmapDbReader],
    path: Path, threads: int, workers: int | None, multidomain: int, candidate_seeds: int,
    refine_seeds: int, aa_weight: float,
) -> Iterator[LolAlignHit]:
    queries = list(dict.fromkeys(hit.query for hit in hits))
    targets = list(dict.fromkeys(hit.target for hit in hits))
    if query is target:
        qentries = tentries = _entries_for(query, list(dict.fromkeys(queries + targets)), open_db, workers)
    else:
        qentries = _entries_for(query, queries, open_db, workers)
        tentries = _entries_for(target, targets, open_db, workers)

    long_queries = {name for name in queries if len(qentries[name].seq) > _LIB_MAX_RESIDUES}
    long_targets = {name for name in targets if len(tentries[name].seq) > _LIB_MAX_RESIDUES}
    if long_queries or long_targets:
        kept = [hit for hit in hits if hit.query not in long_queries and hit.target not in long_targets]
        print(f"LoL-align: 0p-lib skipped {len(hits) - len(kept)} pair(s) involving chains over "
              f"{_LIB_MAX_RESIDUES} residues ({len(long_queries)} oversized query chain(s), "
              f"{len(long_targets)} oversized target chain(s)).", file=sys.stderr)
        if not kept:
            return
        hits = kept
        queries = list(dict.fromkeys(hit.query for hit in hits))
        targets = list(dict.fromkeys(hit.target for hit in hits))

    if query is target:
        entries = [qentries[name] for name in dict.fromkeys(queries + targets)]
        q_index = t_index = {entry.name: i for i, entry in enumerate(entries)}
    else:
        entries = [qentries[name] for name in queries] + [tentries[name] for name in targets]
        q_index = {name: i for i, name in enumerate(queries)}
        t_index = {name: i for i, name in enumerate(targets, len(queries))}
    qids = np.array([q_index[name] for name in queries], dtype=np.int32)
    tids = np.array([t_index[hit.target] for hit in hits], dtype=np.int32)
    arrays = [_lib_arrays(entry) for entry in entries]
    pointers = [(ctypes.c_void_p * len(entries))(*(a.ctypes.data for a in column)) for column in zip(*arrays)]
    lengths = np.array([len(entry.seq) for entry in entries], dtype=np.int32)
    pair_qids = np.array([q_index[hit.query] for hit in hits], dtype=np.int32)
    candidate_offsets = _offsets(np.bincount(pair_qids, minlength=len(entries))[qids])
    scores = np.zeros(len(hits), dtype=np.float32)

    lib = _load_lolalign_lib(path)
    path_fn = getattr(lib, _PATH_SYMBOL, None)
    fn = path_fn if path_fn is not None else getattr(lib, _SCORE_SYMBOL)
    i32, ptr, f32 = ctypes.c_int, ctypes.c_void_p, ctypes.c_float
    fn.argtypes = ([i32] + [ptr] * 10 + [i32] * 3 + [f32] * 3
                   + [i32, i32, f32, f32, f32, i32, ptr] + ([ptr] * 4 if path_fn is not None else []))
    fn.restype = None
    args = (
        len(qids), qids.ctypes.data, candidate_offsets.ctypes.data, tids.ctypes.data,
        *pointers, lengths.ctypes.data, _BLOSUM62.ctypes.data,
        K.DIM, 1, 0, 0.0, 0.0, 0.0,
        candidate_seeds, refine_seeds, K.CSLS, 0.0, aa_weight, multidomain, scores.ctypes.data,
    )
    if path_fn is not None:
        # An alignment path contains at most min(query length, target length) matched pairs.
        path_offsets = _offsets(np.minimum(lengths[pair_qids], lengths[tids]))
        pq = np.empty(int(path_offsets[-1]), dtype=np.int32)
        pt = np.empty_like(pq)
        path_lengths = np.zeros(len(hits), dtype=np.int32)
        args += (path_offsets.ctypes.data, pq.ctypes.data, pt.ctypes.data, path_lengths.ctypes.data)
    with _omp_threads(lib, threads):
        fn(*args)

    for i, hit in enumerate(hits):
        score = float(scores[i])
        if path_fn is None:
            yield _with_zerop(hit, score, None)
            continue
        start, stop = path_offsets[i:i + 2]
        count = path_lengths[i]
        if not 0 <= count <= stop - start:
            raise RuntimeError(f"0p-lib returned an invalid path length for {hit.query!r} and {hit.target!r}")
        end = start + count
        yield _path_hit(hit, score, entries[pair_qids[i]], entries[tids[i]], pq[start:end], pt[start:end])


def lolalign_hits(
    hits: Iterable[Hit] | _Path,
    out: _Path | None = None,
    *,
    query_paths: Sequence[_Path] | _Path | None = None,
    target_paths: Sequence[_Path] | _Path | None = None,
    query_db: _Path | None = None,
    target_db: _Path | None = None,
    query_fsdb: _Path | None = None,
    target_fsdb: _Path | None = None,
    query_entries: Iterable[Entry] | None = None,
    target_entries: Iterable[Entry] | None = None,
    backend: str | _ResolvedBackend = "auto",
    foldseek_bin: _Path | None = None,
    lolalign_lib: _Path | None = None,
    top: int | None = None,
    fnr: float | None = None,
    min_prob: float | None = None,
    min_score: float | None = None,
    level: str | None = None,
    cal_table: str | None = None,
    min_k: int = 0,
    max_k: int = 0,
    force_cal: bool = False,
    score_mode: str = "mit",
    multidomain: int = 1,
    candidate_seeds: int = 10,
    refine_seeds: int = 3,
    aa_weight: float = K.AA_WEIGHT,
    threads: int | None = None,
    workers: int | None = None,
    include_aln_seq: bool = True,
    tmp: _Path | None = None,
) -> list[LolAlignHit]:
    """Align shortlisted pairs from a ranked iterable of 0p Hits or a 0p hits TSV.

    Use one source per side. Paths may be structures, directories, or a single 0p
    featurize prefix. Entries can accompany raw paths to reuse precomputed features
    with the library backend. A missing target source uses the query source. Foldseek
    DB prefixes require the Foldseek backend.

    By default, align the first 100 unique targets per query. Set ``top`` to
    change that count (0 means all), or choose a Stage-2 cutoff with ``fnr``
    (conformal FNR), ``min_prob`` (inclusive SVA probability), or ``min_score``.
    Cutoff modes support a per-query floor ``min_k`` and cap ``max_k`` (0 means
    uncapped). FNR requires legacy scores and ``score_mode="legacy"``.
    FNR and SVA expect 3D-rescored hit columns unless ``force_cal`` is set.
    Results are ranked by decreasing LoL score, then decreasing 0p score, in query input order.
    Pass a path, "-" or "/dev/stdout" as ``out`` to also write a TSV.
    """
    if multidomain not in (0, 1) or candidate_seeds <= 0 or refine_seeds < 0:
        raise ValueError("LoL-align requires multidomain in {0, 1}, candidate_seeds > 0 and refine_seeds >= 0")
    if threads is not None and threads <= 0:
        raise ValueError("LoL-align requires threads > 0")
    rule = _shortlist_rule(top=top, fnr=fnr, min_prob=min_prob, min_score=min_score, level=level,
                           cal_table=cal_table, min_k=min_k, max_k=max_k, aa_weight=aa_weight, score_mode=score_mode)
    hit_rows = _read_hits(hits) if isinstance(hits, (str, os.PathLike)) else hits
    shortlist, available, clipped = _apply_shortlist(hit_rows, rule, force_cal)
    threads = threads or os.cpu_count() or 1
    resolved = backend if isinstance(backend, _ResolvedBackend) else resolve_backend(backend, foldseek_bin, lolalign_lib)
    query = _Source(query_paths, query_db, query_fsdb, query_entries)
    target_args = (target_paths, target_db, target_fsdb, target_entries)
    target = _Source(*target_args) if any(value is not None for value in target_args) else query
    if resolved.name != "foldseek" and (query.fsdb is not None or target.fsdb is not None):
        raise ValueError("Prebuilt Foldseek DBs require the foldseek backend")

    _report_shortlist(rule, len(shortlist), available, clipped)
    best: dict[tuple[str, str], LolAlignHit] = {}
    if shortlist:
        with ExitStack() as stack:
            readers: dict[Path, MmapDbReader] = {}

            def open_db(path: _Path) -> MmapDbReader:
                prefix = Path(path).absolute()
                if prefix not in readers:
                    readers[prefix] = stack.enter_context(MmapDbReader(prefix))
                return readers[prefix]

            if resolved.name == "foldseek":
                aligned = _foldseek_hits(shortlist, query, target, open_db, resolved.path, threads, multidomain,
                                         candidate_seeds, refine_seeds, tmp, include_aln_seq)
            else:
                aligned = _lib_hits(shortlist, query, target, open_db, resolved.path, threads, workers,
                                    multidomain, candidate_seeds, refine_seeds, aa_weight)
            for hit in aligned:
                key = hit.query, hit.target
                if key not in best or hit.lol_score > best[key].lol_score:
                    best[key] = hit
    queries = dict.fromkeys(hit.query for hit in shortlist)
    order = {name: i for i, name in enumerate(queries)}
    results = sorted(best.values(), key=lambda h: (order[h.query], -h.lol_score, -h.zerop_score))
    if out is not None:
        _write_hits(out, results, include_aln_seq)
    return results
