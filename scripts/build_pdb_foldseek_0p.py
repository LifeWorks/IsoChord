#!/usr/bin/env python3
"""Build a 0PDBv4 skeleton (.meta/.aa/.ca) plus rich metadata from Foldseek's PDB database.

The official `foldseek databases PDB` download is a clustered PDB100 database:
`pdb` holds representative chains and `pdb_seq` is a split two-part database holding
all member chains. This builder supports either representative-only mode or full-member
mode. It decodes Foldseek Coordinate16 diff-compressed Cα coordinates directly into
0PDBv4 SoA float32 layout.
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import mmap
import os
import re
import struct
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

HEADER_FMT = "<8sIIIIQIIQQQ"
HEADER_SIZE = struct.calcsize(HEADER_FMT)
DOMREC_FMT = "<QIHHIIII"
DOMREC_SIZE = struct.calcsize(DOMREC_FMT)
B62_ORDER = "ARNDCQEGHILKMFPSTWYV"

_AA_TRANS = bytearray([20] * 256)
for _i, _c in enumerate(B62_ORDER.encode("ascii")):
    _AA_TRANS[_c] = _i
AA_TRANS = bytes(_AA_TRANS)

_READERS = {}
_OUT_FDS = {}
_TAXONOMY = None


def fnv1a32(data: bytes) -> int:
    h = 2166136261
    for b in data:
        h = ((h ^ b) * 16777619) & 0xFFFFFFFF
    return h


class SplitReader:
    """Read a one-file or multi-part MMseqs data file using global concatenated offsets."""

    def __init__(self, stem: str | Path):
        stem = str(stem)
        parts = []
        i = 0
        while Path(f"{stem}.{i}").exists():
            parts.append(Path(f"{stem}.{i}"))
            i += 1
        if not parts:
            parts = [Path(stem)]
        self.files = []
        self.mmaps = []
        self.bounds = [0]
        total = 0
        for p in parts:
            fh = open(p, "rb")
            mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
            self.files.append(fh)
            self.mmaps.append(mm)
            total += len(mm)
            self.bounds.append(total)
        self.total = total

    def read(self, offset: int, length: int) -> memoryview:
        if offset < 0 or length < 0 or offset + length > self.total:
            raise ValueError(f"read outside split db: offset={offset} len={length} total={self.total}")
        fi = bisect.bisect_right(self.bounds, offset) - 1
        local = offset - self.bounds[fi]
        if local + length <= len(self.mmaps[fi]):
            return memoryview(self.mmaps[fi])[local:local + length]
        out = bytearray()
        left = length
        pos = offset
        while left:
            fi = bisect.bisect_right(self.bounds, pos) - 1
            local = pos - self.bounds[fi]
            n = min(left, len(self.mmaps[fi]) - local)
            out += self.mmaps[fi][local:local + n]
            pos += n
            left -= n
        return memoryview(bytes(out))

    def close(self):
        for mm in self.mmaps:
            mm.close()
        for fh in self.files:
            fh.close()


class BinaryTaxonomy:
    """Reader for MMseqs2's serialized binary NCBI taxonomy (`*_taxonomy`)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.fh = open(self.path, "rb")
        self.mm = mmap.mmap(self.fh.fileno(), 0, access=mmap.ACCESS_READ)
        version = struct.unpack_from("<i", self.mm, 0)[0]
        if version != 2:
            raise ValueError(f"unsupported taxonomy serialization version {version}")
        self.max_nodes = struct.unpack_from("<Q", self.mm, 4)[0]
        self.max_taxid = struct.unpack_from("<i", self.mm, 12)[0]
        self.node_off = 16
        matrix_dim = self.max_nodes * 2
        matrix_k = int(math.floor(math.log2(matrix_dim))) + 1
        pos = (
            16
            + self.max_nodes * 32
            + (self.max_taxid + 1) * 4
            + 2 * (self.max_nodes * 2) * 4
            + self.max_nodes * 4
            + matrix_dim * matrix_k * 4
        )
        byte_cap = struct.unpack_from("<Q", self.mm, pos)[0]
        self.entry_cap = struct.unpack_from("<I", self.mm, pos + 8)[0]
        self.str_data_off = pos + 16
        self.str_offsets_off = self.str_data_off + byte_cap
        end = self.str_offsets_off + self.entry_cap * 4
        if end != len(self.mm):
            raise ValueError(f"taxonomy block bounds mismatch: computed end {end}, file bytes {len(self.mm)}")
        self.d_off = self.node_off + self.max_nodes * 32
        self._cache: dict[int, tuple[str, str]] = {}

    def _string(self, idx: int) -> str:
        if idx >= self.entry_cap:
            return ""
        off = struct.unpack_from("<I", self.mm, self.str_offsets_off + idx * 4)[0]
        start = self.str_data_off + off
        end = self.mm.find(b"\0", start)
        return self.mm[start:end].decode("utf-8", "replace")

    def taxon(self, taxid: int) -> tuple[str, str]:
        """Return (scientific name, rank), or empty strings for missing/unassigned taxids."""
        if taxid <= 0 or taxid > self.max_taxid:
            return "", ""
        got = self._cache.get(taxid)
        if got is not None:
            return got
        node_i = struct.unpack_from("<i", self.mm, self.d_off + taxid * 4)[0]
        if node_i < 0:
            out = ("", "")
        else:
            _id, _tax, _parent, rank_i, name_i = struct.unpack_from(
                "<iii4xQQ", self.mm, self.node_off + node_i * 32
            )
            out = (self._string(name_i), self._string(rank_i))
        self._cache[taxid] = out
        return out


def parse_lookup(path: Path) -> dict[int, str]:
    out = {}
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 2:
                out[int(p[0])] = p[1]
    return out


def parse_key_taxid(path: Path) -> dict[int, int]:
    out = {}
    with open(path, "r", encoding="ascii") as fh:
        for line in fh:
            p = line.split()
            if len(p) >= 2:
                out[int(p[0])] = int(p[1])
    return out


def parse_clusters(fs_prefix: Path) -> tuple[dict[int, tuple[int, int]], int]:
    """Return key -> (representative key, cluster size)."""
    clu_idx = Path(f"{fs_prefix}_clu.index")
    clu_data = Path(f"{fs_prefix}_clu")
    if not clu_idx.exists() or not clu_data.exists():
        return {}, 0
    data = clu_data.read_bytes()
    member_to: dict[int, tuple[int, int]] = {}
    memberships = 0
    with open(clu_idx, "r", encoding="ascii") as fh:
        for line in fh:
            p = line.split()
            if len(p) < 3:
                continue
            rep, off, ln = int(p[0]), int(p[1]), int(p[2])
            raw = data[off:off + ln].rstrip(b"\0\n")
            vals = [int(x) for x in raw.splitlines() if x.strip()]
            size = len(vals)
            for key in vals:
                member_to[key] = (rep, size)
            memberships += len(vals)
    return member_to, memberships


def parse_index(path: Path) -> np.ndarray:
    arr = np.loadtxt(path, dtype=np.int64, ndmin=2)
    if arr.shape[1] < 3:
        raise ValueError(f"{path} does not look like an MMseqs index")
    return arr[:, :3].astype(np.int64, copy=False)


def decode_ca(ca_raw: memoryview, L: int) -> np.ndarray:
    """Decode one Foldseek Cα entry to (3, L) float32 SoA (x, y, z planes)."""
    uncompressed = L * 3 * 4
    if len(ca_raw) >= uncompressed:
        arr = np.frombuffer(ca_raw, dtype="<f4", count=3 * L).reshape(3, L)
        return arr.astype("<f4", copy=True)

    xyz = np.empty((3, L), dtype="<f4")
    pos = 0
    scale = np.float32(1000.0)
    for d in range(3):
        if pos + 4 + max(0, L - 1) * 2 > len(ca_raw):
            raise ValueError(f"truncated Coordinate16 entry: need dim bytes at pos {pos}, have {len(ca_raw)}")
        start = struct.unpack_from("<i", ca_raw, pos)[0]
        pos += 4
        vals = np.empty(L, dtype=np.int32)
        vals[0] = start
        if L > 1:
            diffs = np.frombuffer(ca_raw, dtype="<i2", count=L - 1, offset=pos).astype(np.int32, copy=False)
            vals[1:] = start + np.cumsum(diffs, dtype=np.int32)
            pos += 2 * (L - 1)
        xyz[d, :] = vals.astype(np.float32) / scale
    return xyz


def parse_header_title(raw: bytes, sid: str) -> tuple[str, bool]:
    text = raw.rstrip(b"\0\n").decode("utf-8", "replace")
    if text.startswith(sid + " "):
        return text[len(sid) + 1:].strip(), True
    parts = text.split(None, 1)
    if parts and parts[0].lower() == sid.lower():
        return (parts[1].strip() if len(parts) == 2 else ""), True
    return text.strip(), False


def parse_sid(sid: str) -> tuple[str, str, str]:
    """Return (pdb_id uppercase, assembly, chain) from a Foldseek PDB assembly chain id."""
    m = re.match(r"^([A-Za-z0-9]{4})-assembly([^_]+)_(.+)$", sid)
    if m:
        return m.group(1).upper(), m.group(2), m.group(3)
    if len(sid) >= 4:
        pdb = sid[:4].upper()
        chain = sid.split("_", 1)[1] if "_" in sid else ""
        return pdb, "", chain
    return sid.upper(), "", ""


def init_worker(stems: dict[str, str], out_prefix: str, taxonomy_path: str):
    global _READERS, _OUT_FDS, _TAXONOMY
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    _READERS = {name: SplitReader(stem) for name, stem in stems.items()}
    _OUT_FDS = {
        "ca": os.open(out_prefix + ".ca", os.O_WRONLY),
        "aa": os.open(out_prefix + ".aa", os.O_WRONLY),
    }
    _TAXONOMY = BinaryTaxonomy(taxonomy_path) if taxonomy_path else None


def process_chunk(task):
    """Decode/write one contiguous chunk and write its metadata JSON fragment."""
    chunk_i, entries, frag_path = task
    total_l = sum(int(e["L"]) for e in entries)
    ca_buf = bytearray(total_l * 12)
    aa_buf = bytearray(total_l)
    ca_mv = memoryview(ca_buf)
    aa_mv = memoryview(aa_buf)
    local = 0
    meta_parts = []
    stats = {
        "entries": 0,
        "residues": 0,
        "compressed_ca": 0,
        "float_ca": 0,
        "header_sid_match": 0,
        "header_sid_mismatch": 0,
        "missing_taxon": 0,
        "parse_sid_fallback": 0,
        "errors": [],
    }

    for e in entries:
        key = int(e["key"])
        sid = e["sid"]
        L = int(e["L"])
        try:
            seq_raw = bytes(_READERS["seq"].read(int(e["seq_off"]), int(e["seq_len"])))
            seq = seq_raw.rstrip(b"\0\n").decode("ascii", "replace")
            if len(seq) != L:
                raise ValueError(f"sequence length {len(seq)} != index length {L}")
            aa_mv[local:local + L] = seq.encode("ascii", "replace").translate(AA_TRANS)

            ca_raw = _READERS["ca"].read(int(e["ca_off"]), int(e["ca_len"]))
            if len(ca_raw) >= L * 12:
                stats["float_ca"] += 1
            else:
                stats["compressed_ca"] += 1
            xyz = decode_ca(ca_raw, L)
            ca_mv[local * 12:(local + L) * 12] = xyz.tobytes(order="C")

            hraw = bytes(_READERS["h"].read(int(e["h_off"]), int(e["h_len"])))
            title, hmatch = parse_header_title(hraw, sid)
            stats["header_sid_match" if hmatch else "header_sid_mismatch"] += 1
            pdb_id, assembly, chain = parse_sid(sid)
            if not assembly:
                stats["parse_sid_fallback"] += 1
            taxid = int(e["taxid"])
            organism, taxon_rank = _TAXONOMY.taxon(taxid) if _TAXONOMY is not None else ("", "")
            if not organism:
                stats["missing_taxon"] += 1
            rep_key = int(e["rep_key"])
            meta = {
                "sid": sid,
                "foldseek_sid": sid.split("__k", 1)[0],
                "key": key,
                "pdb_id": pdb_id,
                "pdb": pdb_id.lower(),
                "chain": chain,
                "assembly": assembly,
                "title": title,
                "protein": title or sid,
                "organism": organism,
                "species": organism,
                "taxid": taxid,
                "taxon_rank": taxon_rank,
                "L": L,
                "length": L,
                "rcsb_url": f"https://www.rcsb.org/structure/{pdb_id}",
                "cluster_rep_key": rep_key,
                "cluster_rep_sid": e["rep_sid"],
                "cluster_size": int(e["cluster_size"]),
                "is_cluster_rep": key == rep_key,
            }
            meta_parts.append(json.dumps(meta, ensure_ascii=False, separators=(",", ":")))
        except Exception as exc:
            stats["errors"].append(f"{sid}: {exc}")
        local += L

    base_res = int(entries[0]["res_off"])
    os.pwrite(_OUT_FDS["ca"], bytes(ca_buf), base_res * 12)
    os.pwrite(_OUT_FDS["aa"], bytes(aa_buf), base_res)

    frag = Path(frag_path)
    frag.parent.mkdir(parents=True, exist_ok=True)
    frag.write_text(",\n".join(meta_parts), encoding="utf-8")
    stats["entries"] = len(entries) - len(stats["errors"])
    stats["residues"] = total_l
    stats["fragment"] = str(frag)
    return chunk_i, stats


def write_meta_file(out_prefix: str, names: list[str], lengths: np.ndarray) -> dict:
    """Write 0PDBv4 .meta and return header statistics."""
    n = len(names)
    total_res = int(np.sum(lengths, dtype=np.int64))
    max_l = int(np.max(lengths)) if n else 0
    hash_cap = 1
    while hash_cap < max(1, n * 2):
        hash_cap <<= 1

    recs = bytearray(n * DOMREC_SIZE)
    names_blob = bytearray()
    htab = np.empty((hash_cap, 2), dtype="<u4")
    htab[:, 0] = 0
    htab[:, 1] = 0xFFFFFFFF

    res_off = 0
    seen = set()
    for i, (sid, Lobj) in enumerate(zip(names, lengths)):
        L = int(Lobj)
        nb = sid.encode("ascii")
        if len(nb) > 65535 or any(c in nb for c in b" \t\n"):
            raise ValueError(f"bad DB name {sid!r}")
        if nb in seen:
            raise ValueError(f"duplicate DB name {sid!r}")
        seen.add(nb)
        name_off = len(names_blob)
        names_blob += nb + b"\0"
        struct.pack_into(DOMREC_FMT, recs, i * DOMREC_SIZE, res_off, name_off, len(nb), L, 1, 0, 0, 0)
        h = fnv1a32(nb)
        slot = h & (hash_cap - 1)
        while int(htab[slot, 1]) != 0xFFFFFFFF:
            slot = (slot + 1) & (hash_cap - 1)
        htab[slot, 0] = h
        htab[slot, 1] = i
        res_off += L
    if res_off != total_res:
        raise RuntimeError("residue offset mismatch while writing .meta")

    hdr = struct.pack(
        HEADER_FMT,
        b"0PDBv4\0\0",
        n,
        n,
        55,
        512,
        total_res,
        max_l,
        hash_cap,
        len(names_blob),
        0,
        0,
    )
    with open(out_prefix + ".meta", "wb") as fh:
        fh.write(hdr)
        fh.write(recs)
        fh.write(htab.tobytes(order="C"))
        fh.write(names_blob)
    return {"n_doms": n, "n_alignable": n, "total_res": total_res, "max_L": max_l, "hash_cap": hash_cap, "names_bytes": len(names_blob)}


def combine_metadata(fragment_by_chunk: dict[int, str], meta_json: Path):
    tmp = meta_json.with_suffix(meta_json.suffix + ".tmp")
    first = True
    with open(tmp, "w", encoding="utf-8") as out:
        out.write("[\n")
        for chunk_i in sorted(fragment_by_chunk):
            text = Path(fragment_by_chunk[chunk_i]).read_text(encoding="utf-8").strip()
            if not text:
                continue
            if not first:
                out.write(",\n")
            out.write(text)
            first = False
        out.write("\n]\n")
    os.replace(tmp, meta_json)


def build(args) -> dict:
    t0 = time.time()
    fs_prefix = Path(args.foldseek_prefix)
    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    frag_dir = Path(args.fragment_dir) if args.fragment_dir else out_prefix.parent / "meta_fragments"
    frag_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "full":
        seq_index_path = Path(str(fs_prefix) + "_seq.index")
        stems = {
            "seq": str(fs_prefix) + "_seq",
            "ca": str(fs_prefix) + "_seq_ca",
            "h": str(fs_prefix) + "_seq_h",
        }
        source_level = "PDB100 all member chains (clustered database expanded)"
    elif args.mode == "representatives":
        seq_index_path = Path(str(fs_prefix) + ".index")
        stems = {"seq": str(fs_prefix), "ca": str(fs_prefix) + "_ca", "h": str(fs_prefix) + "_h"}
        source_level = "PDB100 cluster representatives"
    else:
        raise ValueError(args.mode)

    seq_idx = parse_index(seq_index_path)
    ca_idx = parse_index(Path(stems["ca"] + ".index"))
    h_idx = parse_index(Path(stems["h"] + ".index"))
    if not (len(seq_idx) == len(ca_idx) == len(h_idx)):
        raise RuntimeError(f"index count mismatch: seq={len(seq_idx)} ca={len(ca_idx)} h={len(h_idx)}")
    if not (np.array_equal(seq_idx[:, 0], ca_idx[:, 0]) and np.array_equal(seq_idx[:, 0], h_idx[:, 0])):
        raise RuntimeError("sequence/ca/header index keys are not aligned")
    if args.max_entries:
        seq_idx, ca_idx, h_idx = seq_idx[:args.max_entries], ca_idx[:args.max_entries], h_idx[:args.max_entries]

    lookup = parse_lookup(Path(str(fs_prefix) + ".lookup"))
    key_taxid = parse_key_taxid(Path(str(fs_prefix) + "_mapping"))
    member_to_rep, cluster_memberships = parse_clusters(fs_prefix)

    n = len(seq_idx)
    keys = seq_idx[:, 0].astype(int)
    lengths = seq_idx[:, 2].astype(np.int64) - 2
    names = []
    key_to_unique = {}
    missing_lookup = []
    name_counts = {}
    renamed_duplicates = 0
    for key in keys:
        base_sid = lookup.get(int(key))
        if base_sid is None:
            missing_lookup.append(int(key))
            base_sid = f"pdbkey{key}"
        seen_n = name_counts.get(base_sid, 0)
        name_counts[base_sid] = seen_n + 1
        sid = base_sid if seen_n == 0 else f"{base_sid}__k{key}"
        if seen_n:
            renamed_duplicates += 1
        key_to_unique[int(key)] = sid
        names.append(sid)
    if missing_lookup:
        raise RuntimeError(f"missing lookup names for {len(missing_lookup)} keys, first {missing_lookup[:5]}")
    if renamed_duplicates:
        print(f"DUPLICATE_NAMES_RENAMED {renamed_duplicates} (suffix __k<key>)", flush=True)

    meta_stats = write_meta_file(str(out_prefix), names, lengths)
    total_res = meta_stats["total_res"]
    with open(str(out_prefix) + ".ca", "wb") as fh:
        fh.truncate(total_res * 12)
    with open(str(out_prefix) + ".aa", "wb") as fh:
        fh.truncate(total_res)
    print(f"SKELETON_PREALLOC n={n} total_res={total_res} ca_bytes={total_res*12} aa_bytes={total_res}", flush=True)

    taxonomy_path = str(fs_prefix) + "_taxonomy"
    if not Path(taxonomy_path).exists():
        taxonomy_path = ""
    tasks = []
    chunk_entries = int(args.chunk_entries)
    res_offsets = np.concatenate(([0], np.cumsum(lengths, dtype=np.int64)))
    for chunk_i, start in enumerate(range(0, n, chunk_entries)):
        stop = min(start + chunk_entries, n)
        entries = []
        for row in range(start, stop):
            key = int(keys[row])
            sid = names[row]
            rep_key, cluster_size = member_to_rep.get(key, (key, 1))
            entries.append({
                "key": key,
                "sid": sid,
                "L": int(lengths[row]),
                "seq_off": int(seq_idx[row, 1]),
                "seq_len": int(seq_idx[row, 2]),
                "ca_off": int(ca_idx[row, 1]),
                "ca_len": int(ca_idx[row, 2]),
                "h_off": int(h_idx[row, 1]),
                "h_len": int(h_idx[row, 2]),
                "res_off": int(res_offsets[row]),
                "taxid": int(key_taxid.get(key, 0)),
                "rep_key": int(rep_key),
                "rep_sid": key_to_unique.get(int(rep_key), lookup.get(int(rep_key), f"pdbkey{rep_key}")),
                "cluster_size": int(cluster_size),
            })
        tasks.append((chunk_i, entries, str(frag_dir / f"frag_{chunk_i:06d}.json")))

    aggregate = {
        "entries": 0,
        "residues": 0,
        "compressed_ca": 0,
        "float_ca": 0,
        "header_sid_match": 0,
        "header_sid_mismatch": 0,
        "missing_taxon": 0,
        "parse_sid_fallback": 0,
        "errors": [],
    }
    fragment_by_chunk = {}
    done = 0
    print(f"DECODE_START chunks={len(tasks)} workers={args.workers} mode={args.mode}", flush=True)
    with ProcessPoolExecutor(
        max_workers=int(args.workers),
        initializer=init_worker,
        initargs=(stems, str(out_prefix), taxonomy_path),
    ) as ex:
        futs = [ex.submit(process_chunk, task) for task in tasks]
        for fut in as_completed(futs):
            chunk_i, stats = fut.result()
            fragment_by_chunk[chunk_i] = stats.pop("fragment")
            for k in ("entries", "residues", "compressed_ca", "float_ca", "header_sid_match",
                      "header_sid_mismatch", "missing_taxon", "parse_sid_fallback"):
                aggregate[k] += int(stats[k])
            aggregate["errors"].extend(stats["errors"][:20])
            done += 1
            if done == len(tasks) or done % 5 == 0:
                print(f"DECODE_PROGRESS {done}/{len(tasks)} entries={aggregate['entries']} res={aggregate['residues']}", flush=True)

    if aggregate["errors"]:
        raise RuntimeError(f"decode errors in {len(aggregate['errors'])} entries; first: {aggregate['errors'][:3]}")

    meta_json = Path(args.meta_json)
    meta_json.parent.mkdir(parents=True, exist_ok=True)
    combine_metadata(fragment_by_chunk, meta_json)

    elapsed = time.time() - t0
    files = {}
    for ext in (".meta", ".aa", ".ca"):
        files[ext] = os.path.getsize(str(out_prefix) + ext)
    files["meta_json"] = meta_json.stat().st_size
    receipt = {
        "mode": "foldseek_pdb_skeleton_build",
        "status": "passed",
        "source_mode": args.mode,
        "clustering_level": source_level,
        "foldseek_prefix": str(fs_prefix),
        "out_prefix": str(out_prefix),
        "meta_json": str(meta_json),
        "entries": n,
        "residues": total_res,
        "max_L": meta_stats["max_L"],
        "files": files,
        "decode_stats": aggregate,
        "cluster_memberships": cluster_memberships,
        "elapsed_seconds": round(elapsed, 3),
        "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if args.receipt:
        rp = Path(args.receipt)
        rp.parent.mkdir(parents=True, exist_ok=True)
        tmp = rp.with_suffix(rp.suffix + ".tmp")
        tmp.write_text(json.dumps(receipt, indent=2) + "\n")
        os.replace(tmp, rp)
    print("SKELETON_OK " + json.dumps({"entries": n, "residues": total_res, "elapsed_seconds": round(elapsed, 3)}), flush=True)
    return receipt


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--foldseek-prefix", required=True, help="Foldseek PDB prefix, e.g. .../foldseek_pdb/pdb")
    ap.add_argument("--out-prefix", required=True, help="Output skeleton prefix for .meta/.aa/.ca")
    ap.add_argument("--meta-json", required=True, help="Output rich metadata JSON (list format)")
    ap.add_argument("--receipt", required=True, help="Output build receipt JSON")
    ap.add_argument("--mode", choices=["full", "representatives"], default="full")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--chunk-entries", type=int, default=8192)
    ap.add_argument("--fragment-dir")
    ap.add_argument("--max-entries", type=int, default=0, help="debug: build only the first N entries")
    args = ap.parse_args()
    try:
        build(args)
    except Exception as exc:
        if args.receipt:
            rp = Path(args.receipt)
            rp.parent.mkdir(parents=True, exist_ok=True)
            fail = {
                "mode": "foldseek_pdb_skeleton_build",
                "status": "failed",
                "error": str(exc),
                "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            rp.write_text(json.dumps(fail, indent=2) + "\n")
        raise


if __name__ == "__main__":
    main()
