"""End-to-end 0p search: featurize -> createdb -> Stage-1 512D + Stage-2 Smith-Waterman."""
from __future__ import annotations

import math
import os
import shutil
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import constants as K
from . import kernels
from .features import featurize
from .io import BLOCK_SUFFIXES, Entry, block_sidecars, write_pairs_tsv, write_set
from .pool import domain_vector
from .structure import STRUCT_SUFFIXES, read_structure


def _entry_from_path(path, conf_opts=None) -> Entry:
    from .confidence import (
        confidence_from_backbone, conf_to_u8, load_pae_json, pae_block_vectors, pae_path_for_structure,
        use_plddt_from_file,
    )

    b = read_structure(path)
    opts = conf_opts or {}
    pae = None
    pae_dir = opts.get("pae_dir")
    if pae_dir is not None:
        pae = load_pae_json(pae_path_for_structure(path, pae_dir))
        if pae.shape != (len(b), len(b)):
            raise ValueError(f"{path}: PAE shape {pae.shape} does not match structure length {len(b)}")
    conf = None
    use_plddt = False
    chop_with_pae = opts.get("pae_chop", False) and pae is not None
    if opts.get("bfactor_is_plddt", False) or chop_with_pae:
        use_plddt = use_plddt_from_file(path, assume_model=(
            opts.get("assume_bfactor_is_plddt", False) or pae is not None))
    if opts.get("write_conf", False):
        conf = conf_to_u8(confidence_from_backbone(
            b, opts.get("conf_mode", "ramp"),
            bfactor_is_plddt=opts.get("bfactor_is_plddt", False) and use_plddt))
    pae_gate = opts.get("pae_gate", 10.0)
    X = featurize(b.bb, b.seg, pae=pae, pae_max=pae_gate)
    vec = domain_vector(X, b.seg)
    blocks = None
    if opts.get("pae_chop", False):
        if not chop_with_pae or not use_plddt:
            blocks = vec[None, :]
        else:
            if b.bfactor is None:
                raise ValueError(f"{path}: no C-alpha pLDDT values available for PAE chopping")
            blocks, _ = pae_block_vectors(
                b.bb, b.seg, b.bfactor, pae, pae_gate=pae_gate,
                pae_max=opts["pae_chop_max"], min_plddt=opts["pae_chop_min_plddt"],
                min_len=opts["pae_chop_min_len"])
    return Entry(b.name, b.ca.astype(np.float32), b.seq, X, b.seg, vec, conf, blocks)


def _entry_from_path_job(job):
    path, conf_opts = job
    return _entry_from_path(path, conf_opts)


def collect_structures(inputs):
    """Expand files and directories into a sorted list of structure files."""
    out = []
    for p in map(Path, inputs):
        if p.is_dir():
            out += sorted(q for q in p.rglob("*") if q.is_file() and q.name.lower().endswith(STRUCT_SUFFIXES))
        else:
            out.append(p)
    if not out:
        raise ValueError("no structure files found")
    return out


def featurize_files(paths, workers: int | None = None, *, bfactor_is_plddt: bool = False,
                    assume_bfactor_is_plddt: bool = False,
                    conf_mode: str = "ramp", pae_dir=None, pae_gate: float = 10.0,
                    pae_chop: bool = False, pae_chop_max: float = 10.0,
                    pae_chop_min_plddt: float = 50.0, pae_chop_min_len: int = 35):
    """Featurize structure files into :class:`zerop.io.Entry` objects (55D + 512D).

    Confidence extraction and PAE gating are opt-in; with default arguments the output
    descriptor bytes are exactly the historic unweighted descriptor.
    """
    paths = [str(p) for p in paths]
    if pae_chop and pae_chop_min_len < 1:
        raise ValueError("pae_chop_min_len must be positive")
    write_conf = bool(bfactor_is_plddt or pae_dir is not None)
    conf_opts = dict(bfactor_is_plddt=bfactor_is_plddt, conf_mode=conf_mode,
                     assume_bfactor_is_plddt=assume_bfactor_is_plddt,
                     pae_dir=None if pae_dir is None else str(pae_dir), pae_gate=float(pae_gate),
                     write_conf=write_conf, pae_chop=pae_chop, pae_chop_max=pae_chop_max,
                     pae_chop_min_plddt=pae_chop_min_plddt, pae_chop_min_len=pae_chop_min_len)
    jobs = [(p, conf_opts) for p in paths]
    workers = workers or min(len(paths), os.cpu_count() or 1)
    if workers <= 1 or len(paths) < 4:
        entries = [_entry_from_path_job(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            entries = list(ex.map(_entry_from_path_job, jobs, chunksize=8))
    names = [e.name for e in entries]
    if len(set(names)) != len(names):
        raise ValueError("duplicate structure names (file stems must be unique)")
    return entries


def createdb_from_prefix(src_prefix, db_prefix, *, pae_chop: bool = False):
    """Build the mmap search DB at ``db_prefix`` directly from an existing ``featurize`` prefix."""
    src_prefix = Path(src_prefix)
    db_prefix = Path(db_prefix)
    db_prefix.parent.mkdir(parents=True, exist_ok=True)
    coords = Path(f"{src_prefix}.coords.bin")
    feat = Path(f"{src_prefix}.feat.bin")
    tier0 = Path(f"{src_prefix}.tier0.bin")
    for p in (coords, feat, tier0):
        if not p.is_file():
            raise FileNotFoundError(f"missing featurized input file: {p}")
    blocks = block_sidecars(src_prefix)
    args = ["createdb", coords, feat, tier0, db_prefix,
            "--dim", K.DIM, "--tier0-dim", K.TIER0_DIM]
    conf = Path(f"{src_prefix}.conf.bin")
    if conf.is_file():
        args += ["--conf-u8", conf]
    kernels.run("sw_fast_0p_mmap", args)
    needs_copy = bool(blocks) and src_prefix.resolve() != db_prefix.resolve()
    if needs_copy or (pae_chop and not blocks):
        with tempfile.TemporaryDirectory(dir=db_prefix.parent) as td:
            staged = {key: Path(td) / f"blocks{suffix}" for key, suffix in BLOCK_SUFFIXES.items()}
            if needs_copy:
                for key, src in blocks.items():
                    shutil.copyfile(src, staged[key])
            else:
                # A legacy featurized prefix has one usable vector per chain.
                shutil.copyfile(tier0, staged["block_vecs"])
                row_bytes = K.TIER0_DIM * np.dtype("<f4").itemsize
                np.arange(tier0.stat().st_size // row_bytes, dtype="<u4").tofile(staged["block_map"])
            for key, path in staged.items():
                path.replace(f"{db_prefix}{BLOCK_SUFFIXES[key]}")
    elif not blocks:
        for suffix in BLOCK_SUFFIXES.values():
            Path(f"{db_prefix}{suffix}").unlink(missing_ok=True)
    return db_prefix


def createdb(entries, db_prefix):
    """Stage raw binary inputs in a temporary directory and build the mmap search DB at ``db_prefix``."""
    db_prefix = Path(db_prefix)
    db_prefix.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=db_prefix.parent) as td:
        src = Path(td) / "src"
        write_set(src, entries, require_tier0=True)
        return createdb_from_prefix(src, db_prefix)


def stage1_block_search(query_blocks, query_map, target_blocks, target_map,
                        n_queries, n_targets, topk=1000):
    """Rank parent chains by their best block cosine, with target ID breaking ties.

    Block vectors are unit-normalized by featurization. A parent with no blocks
    has score -inf. Return (scores, target_ids), each with min(topk, n_targets)
    columns in query parent order.
    """
    def group_blocks(blocks, parents, n):
        blocks = np.asarray(blocks, dtype=np.float32)
        parents = np.asarray(parents, dtype=np.intp)
        if blocks.ndim != 2 or parents.shape != (len(blocks),):
            raise ValueError("each block row needs one parent ID")
        if n < 0 or np.any((parents < 0) | (parents >= n)):
            raise ValueError("block parent IDs are out of range")
        order = np.argsort(parents, kind="stable")
        ids, starts = np.unique(parents[order], return_index=True)
        return blocks[order], ids, starts

    q, q_ids, q_starts = group_blocks(query_blocks, query_map, n_queries)
    t, t_ids, t_starts = group_blocks(target_blocks, target_map, n_targets)
    if q.shape[1] != t.shape[1]:
        raise ValueError("query and target block vector widths differ")
    if topk < 0:
        raise ValueError("topk must be nonnegative")
    k = min(topk, n_targets)
    scores = np.full((n_queries, k), -np.inf, dtype=np.float32)
    target_ids = np.broadcast_to(np.arange(k), scores.shape).copy()
    if k == 0 or not len(t):
        return scores, target_ids
    parent_scores = np.full(n_targets, -np.inf, dtype=np.float32)
    for qi, start, stop in zip(q_ids, q_starts, np.r_[q_starts[1:], len(q)]):
        block_scores = (q[start:stop] @ t.T).max(axis=0)
        parent_scores[t_ids] = np.maximum.reduceat(block_scores, t_starts)
        ranked = np.argsort(-parent_scores, kind="stable")[:k]
        scores[qi] = parent_scores[ranked]
        target_ids[qi] = ranked
    return scores, target_ids


def stage1_dual_channel_merge(struct_ids, seq_ids, topk=1000, struct_ratio=0.8):
    """Interleave ranked IDs, taking four structural hits per sequence hit by default.

    Accept a single ranking or two batches of rankings. Skip duplicates within
    each channel, drawing from the other channel if the preferred one runs out.
    Short batched rows are padded with -1.
    """
    structural, sequence = np.asarray(struct_ids), np.asarray(seq_ids)
    if (structural.ndim not in (1, 2) or structural.ndim != sequence.ndim
            or structural.shape[:-1] != sequence.shape[:-1]):
        raise ValueError("expected two rankings or two equally sized batches of rankings")
    if topk < 0 or not 0.0 <= struct_ratio <= 1.0:
        raise ValueError("topk must be nonnegative and struct_ratio must be in [0, 1]")
    budget = min(topk, structural.shape[-1] + sequence.shape[-1])
    slots = [math.ceil((i + 1) * struct_ratio) == math.ceil(i * struct_ratio) for i in range(budget)]
    rows = []
    for st, aa in zip(np.atleast_2d(structural), np.atleast_2d(sequence)):
        seen = set()
        channels = (iter(st), iter(aa))
        row = []
        for channel in slots:
            hit = next((x for x in channels[channel] if x >= 0 and x not in seen), None)
            if hit is None:
                hit = next((x for x in channels[not channel] if x >= 0 and x not in seen), None)
            if hit is None:
                break
            seen.add(hit)
            row.append(hit)
        rows.append(row)
    merged = np.full((len(rows), max(map(len, rows), default=0)), -1, dtype=np.intp)
    for i, row in enumerate(rows):
        merged[i, :len(row)] = row
    return merged[0] if structural.ndim == 1 else merged


@dataclass
class Hit:
    query: str
    target: str
    score: float
    lddt: float | None = None
    tm: float | None = None

    @property
    def is_gated_out(self) -> bool:
        """True if score < 0.0 (only meaningful for ``--gate-enable`` searches;
        sequence-only ``fwd - rev`` and ``--t548-neg-3d`` hits can be legitimately negative)."""
        return self.score < 0.0


def _read_hits(path):
    hits = []
    with open(path) as f:
        for line in f:
            c = line.rstrip("\n").split("\t")
            if len(c) < 3:
                continue
            h = Hit(c[0], c[1], float(c[2]))
            if len(c) >= 5:
                h.lddt, h.tm = float(c[3]), float(c[4])
            hits.append(h)
    return hits


DIAG_CHOICES = {
    "--diag-null": ("gaussian", "empirical"),
    "--diag-query-mode": ("1bit", "ternary"),
    "--diag-reducer": ("top2", "top3"),
}


def _gpu_search_flags(gpu, stage1_mode, diag_d, diag_bits, diag_top2_band,
                      diag_znorm, diag_load_index, stage1_only, out_bin, *,
                      diag_null=None, diag_query_mode=None, diag_reducer=None):
    """Validate and assemble options shared by Python and CLI search."""
    values = {
        "--stage1-mode": stage1_mode,
        "--diag-d": diag_d,
        "--diag-bits": diag_bits,
        "--diag-top2-band": diag_top2_band,
        "--diag-load-index": diag_load_index,
        "--out-bin": out_bin,
        "--diag-null": diag_null,
        "--diag-query-mode": diag_query_mode,
        "--diag-reducer": diag_reducer,
    }
    switches = [flag for flag, enabled in (
        ("--diag-znorm", diag_znorm), ("--stage1-only", stage1_only),
    ) if enabled]
    requested = [flag for flag, value in values.items() if value is not None] + switches
    if gpu is None:
        if requested:
            raise ValueError(f"{', '.join(requested)} require --gpu DEVICE (Python gpu=DEVICE)")
        return []
    if gpu < 0:
        raise ValueError("--gpu must be a nonnegative device number")
    if stage1_mode not in (None, "tier0", "diag"):
        raise ValueError("--stage1-mode must be tier0 or diag")
    if any(flag.startswith("--diag-") for flag in requested) and stage1_mode != "diag":
        raise ValueError("--diag-* options require --stage1-mode diag")
    for flag, choices in DIAG_CHOICES.items():
        if values[flag] is not None and values[flag] not in choices:
            raise ValueError(f"{flag} must be {' or '.join(choices)}")
    if stage1_only and out_bin is None:
        raise ValueError("--stage1-only requires --out-bin PREFIX")
    for flag in ("--diag-load-index", "--out-bin"):
        if values[flag] is not None and not str(values[flag]):
            raise ValueError(f"{flag} requires a non-empty path")
    flags = ["--gpu", gpu]
    for flag, value in values.items():
        if value is not None:
            flags.extend((flag, value))
    return flags + switches


def search_to_file(query_db, target_db, out_tsv=None, *, topk: int = 1000, threads: int | None = None,
                   rescore3d: bool | str | None = None, aa_weight: float | None = None,
                   rev: bool = True, tm_fast1: bool = False,
                   stage1_thresh: float | None = None,
                   stage1_min_k: int = 0, stage1_max_k: int = 0, max_out: int | None = None,
                   isa: str | None = None, gate_enable: bool = False, gate_mode: str | None = None,
                   gate_thresh: float | None = None, skip_rev_early: bool = False,
                   dump_pre3d: str | Path | None = None, timing_json: str | Path | None = None,
                   bnb_exact: bool = False, bnb_cqr: str | Path | None = None,
                   gpu: int | None = None, stage1_mode: str | None = None,
                   diag_d: int | None = None, diag_bits: int | None = None,
                   diag_top2_band: int | None = None, diag_znorm: bool = False,
                   diag_load_index: str | Path | None = None, stage1_only: bool = False,
                   out_bin: str | Path | None = None, conf_weight: bool = False,
                   conf_3d_blend: bool = False, extra=(),
                   diag_null: str | None = None, diag_query_mode: str | None = None,
                   diag_reducer: str | None = None):
    """Run the primary 0p search and stream hits directly from ``sw_fast_0p_mmap`` to ``out_tsv``.

    ``topk`` is the bounded Stage-1 shortlist size used when ``stage1_thresh`` is omitted.
    ``aa_weight`` overrides the BLOSUM62 weight (default ``K.AA_WEIGHT``), ``rev`` controls
    reverse-query subtraction (``--rev``), and ``tm_fast1`` enables 1-pass fast TM-score for
    the legacy 3D score. ``rescore3d=True`` adds the pure-MIT 3D score
    ``sw * sqrt(TM_ms * lrLDDT)`` (every build); ``rescore3d="legacy"`` uses the paper-v1
    Foldseek TM-align * LDDT score (TM-align build only); ``None`` means True on CPU when the
    kernel supports it and False on GPU. ``stage1_thresh`` switches to uncapped nested-threshold candidate
    admission, with ``stage1_min_k`` / ``stage1_max_k`` giving optional rank bounds and ``max_out``
    optionally capping emitted hits per query (``None`` means uncapped output in threshold mode).
    ``isa`` selects the Stage-2 instruction-set path (``auto``, ``avx2``, or ``vnni256``).
    ``gate_enable``, ``gate_mode``, ``gate_thresh``, and ``skip_rev_early`` forward the
    conformal 1D-to-3D gate controls. ``dump_pre3d`` writes the pre-3D candidate score TSV,
    and ``timing_json`` writes the kernel's timing/counter JSON. ``bnb_exact`` enables exact
    branch-and-bound 3D rescoring and ``bnb_cqr`` forwards a Mondrian CQR model JSON.
    ``threads`` forwards the kernel thread count; ``extra`` is appended verbatim after all
    standard options.

    ``gpu=0`` selects CUDA device 0. GPU search defaults to SW-only scoring.
    On GPU, ``conf_weight`` weights Stage-2 SW and Stage-1 ``diag`` windows.
    GPU 3D rescoring requires unit confidence when ``conf_weight`` is enabled.
    Set ``stage1_only=True`` and ``out_bin`` to export the selected Stage-1 rows as
    SoA CSR. With ``out_tsv=None`` and ``out_bin`` set, return the CSR prefix.

    Uncapped ``stage1_thresh=-math.inf`` admission can have a large memory footprint: for
    ``Q`` queries and ``N`` targets it keeps the int32 Stage-1 candidate IDs
    (``~Q * N * 4`` bytes). When ``dump_pre3d`` is also set, it additionally keeps a
    float32 Stage-1 score buffer (``~Q * N * 4`` bytes), plus a transient 64-row score
    block (``64 * N * 4`` bytes). For example, SCOPe ``11,202 x 11,202`` holds
    ``~502 MB`` of candidate IDs, plus ``~502 MB`` with ``dump_pre3d``.
    """
    gpu_flags = _gpu_search_flags(gpu, stage1_mode, diag_d, diag_bits, diag_top2_band,
                                  diag_znorm, diag_load_index, stage1_only, out_bin,
                                  diag_null=diag_null, diag_query_mode=diag_query_mode,
                                  diag_reducer=diag_reducer)
    if gpu is not None:
        cpu_options = {
            "--threads": threads is not None, "--isa": isa is not None,
            "--gate-enable": gate_enable, "--gate-mode": gate_mode is not None,
            "--gate-thresh": gate_thresh is not None, "--skip-rev-early": skip_rev_early,
            "--dump-pre3d": dump_pre3d is not None, "--bnb-exact": bnb_exact,
            "--bnb-cqr": bnb_cqr is not None,
            "--conf-3d-blend": conf_3d_blend,
        }
        unsupported = [flag for flag, enabled in cpu_options.items() if enabled]
        if unsupported:
            raise ValueError(f"GPU search does not support {', '.join(unsupported)}")
    if isinstance(rescore3d, str) and rescore3d != "legacy":
        raise ValueError(f"rescore3d must be True, False, None or 'legacy' (got {rescore3d!r})")
    legacy3d = rescore3d == "legacy"
    if stage1_only and rescore3d:
        raise ValueError("--stage1-only conflicts with --rescore3d")
    if out_tsv is None:
        if out_bin is None:
            raise ValueError("search_to_file requires out_tsv or out_bin")
        out_tsv = "none"
    do_bnb = bnb_exact or bnb_cqr is not None
    if bnb_exact and bnb_cqr is not None:
        raise ValueError("--bnb-exact and --bnb-cqr are mutually exclusive")
    if rescore3d is None:
        rescore3d = kernels.has_rescore3d("sw_fast_0p_mmap") if gpu is None else False

    if do_bnb:
        if bnb_cqr is not None and not str(bnb_cqr):
            raise ValueError("--bnb-cqr requires a non-empty model path")
        if not rescore3d:
            raise ValueError("--bnb-exact/--bnb-cqr require rescore3d=True")
        if rescore3d == "legacy" and bnb_cqr is not None:
            raise ValueError("--bnb-cqr models are fit on the MIT TM_ms score and cannot prune "
                             "rescore3d='legacy'; use bnb_exact or rescore3d=True")
        if not rev:
            raise ValueError("--bnb-exact/--bnb-cqr require reverse subtraction (rev=True)")
        if stage1_thresh is None:
            effective_max_out = topk if max_out is None else max_out
        else:
            effective_max_out = 0 if max_out is None else max_out
        if effective_max_out is None or effective_max_out <= 0:
            raise ValueError("--bnb-exact/--bnb-cqr require max_out > 0")

        extra_args = [str(x) for x in extra]

        def extra_has(name):
            return any(x == name or x.startswith(name + "=") for x in extra_args)

        sort_hits_value = None
        for i, x in enumerate(extra_args):
            if x == "--sort-hits" and i + 1 < len(extra_args):
                sort_hits_value = extra_args[i + 1]
            elif x.startswith("--sort-hits="):
                sort_hits_value = x.split("=", 1)[1]
        sort_hits_zero = False
        if sort_hits_value is not None:
            try:
                sort_hits_zero = int(sort_hits_value) == 0
            except ValueError:
                pass  # the kernel reports malformed integer values itself

        if gate_enable or extra_has("--gate-enable"):
            raise ValueError("--bnb-exact/--bnb-cqr cannot be combined with gate_enable")
        if skip_rev_early or extra_has("--skip-rev-early"):
            raise ValueError("--bnb-exact/--bnb-cqr cannot be combined with skip_rev_early")
        if dump_pre3d is not None or extra_has("--dump-pre3d"):
            raise ValueError("--bnb-exact/--bnb-cqr cannot be combined with dump_pre3d")
        if extra_has("--t548-neg-3d"):
            raise ValueError("--bnb-exact/--bnb-cqr cannot be combined with --t548-neg-3d")
        if sort_hits_zero:
            raise ValueError("--bnb-exact/--bnb-cqr cannot be combined with sort_hits == 0")
        if extra_has("--cands-tsv"):
            raise ValueError("--bnb-exact/--bnb-cqr cannot be combined with --cands-tsv")

    aa_w = K.AA_WEIGHT if aa_weight is None else float(aa_weight)
    flags = [
        "--cos-scale", str(K.COS_SCALE), "--cos-shift", str(K.COS_SHIFT),
        "--gap-open", str(K.GAP_OPEN), "--gap-extend", str(K.GAP_EXTEND),
        "--csls", str(K.CSLS), "--aa-weight", str(aa_w),
    ]
    if rev:
        flags.append("--rev")
    if aa_w > 0.0:
        flags.append("--comp-bias")
    if rescore3d:
        flags.append("--rescore3d-legacy" if legacy3d else "--rescore3d")
        if tm_fast1:
            flags.append("--tm-fast1")
    if bnb_exact:
        flags.append("--bnb-exact")
    if bnb_cqr is not None:
        flags += ["--bnb-cqr", bnb_cqr]
    args = ["search", query_db, target_db, out_tsv]
    if stage1_thresh is None:
        args += ["--topk", topk, "--max-out", topk if max_out is None else max_out]
    else:
        args += ["--stage1-thresh", stage1_thresh,
                 "--stage1-min-k", stage1_min_k, "--stage1-max-k", stage1_max_k]
        if max_out is not None:
            args += ["--max-out", max_out]
    args += list(flags)
    if isa is not None:
        args += ["--isa", isa]
    if gate_enable:
        args += ["--gate-enable"]
    if gate_mode is not None:
        args += ["--gate-mode", gate_mode]
    if gate_thresh is not None:
        args += ["--gate-thresh", gate_thresh]
    if skip_rev_early:
        args += ["--skip-rev-early"]
    if dump_pre3d is not None:
        args += ["--dump-pre3d", dump_pre3d]
    if timing_json is not None:
        args += ["--timing-json", timing_json]
    if conf_weight:
        args += ["--conf-weight"]
    if conf_3d_blend:
        args += ["--conf-3d-blend"]
    if threads:
        args += ["--threads", threads]
    kernel = "sw_fast_0p_mmap" if gpu is None else "sw_fast_0p_gpu"
    result = kernels.run(kernel, args + gpu_flags + list(extra))
    for line in (getattr(result, "stderr", None) or "").splitlines():
        if line.startswith("WARNING: --conf-weight"):
            print(line, file=sys.stderr)
    return Path(out_bin if out_bin is not None and str(out_tsv) in ("none", "/dev/null") else out_tsv)


def search(query_db, target_db, out_tsv=None, *, topk: int = 1000, threads: int | None = None,
           rescore3d: bool | str | None = None, aa_weight: float | None = None,
           rev: bool = True, tm_fast1: bool = False,
           stage1_thresh: float | None = None,
           stage1_min_k: int = 0, stage1_max_k: int = 0, max_out: int | None = None,
           isa: str | None = None, gate_enable: bool = False, gate_mode: str | None = None,
           gate_thresh: float | None = None, skip_rev_early: bool = False,
           dump_pre3d: str | Path | None = None, timing_json: str | Path | None = None,
           bnb_exact: bool = False, bnb_cqr: str | Path | None = None,
           gpu: int | None = None, stage1_mode: str | None = None,
           diag_d: int | None = None, diag_bits: int | None = None,
           diag_top2_band: int | None = None, diag_znorm: bool = False,
           diag_load_index: str | Path | None = None, stage1_only: bool = False,
           out_bin: str | Path | None = None, conf_weight: bool = False,
           conf_3d_blend: bool = False, extra=(),
           diag_null: str | None = None, diag_query_mode: str | None = None,
           diag_reducer: str | None = None):
    """Run the primary 0p search; returns a list of :class:`Hit` sorted per query by score.

    ``rescore3d=None`` uses the primary configuration with 3D rescoring
    (``sw * sqrt(TM_ms * lrLDDT)``, pure MIT) on CPU. Kernels without 3D rescoring fall back
    to the unsuperposed structure + sequence score (55D geometry + BLOSUM62, ``fwd - rev`` with
    window-40 composition bias). ``rescore3d="legacy"`` selects the paper-v1 TM-align score.
    The remaining keyword arguments are forwarded to :func:`search_to_file` unchanged.
    """
    kw = dict(topk=topk, threads=threads, rescore3d=rescore3d, aa_weight=aa_weight,
              rev=rev, tm_fast1=tm_fast1, stage1_thresh=stage1_thresh,
              stage1_min_k=stage1_min_k, stage1_max_k=stage1_max_k, max_out=max_out,
              isa=isa, gate_enable=gate_enable, gate_mode=gate_mode,
              gate_thresh=gate_thresh, skip_rev_early=skip_rev_early,
              dump_pre3d=dump_pre3d, timing_json=timing_json,
              bnb_exact=bnb_exact, bnb_cqr=bnb_cqr, gpu=gpu, stage1_mode=stage1_mode,
              diag_d=diag_d, diag_bits=diag_bits, diag_top2_band=diag_top2_band,
              diag_znorm=diag_znorm, diag_load_index=diag_load_index,
              stage1_only=stage1_only, out_bin=out_bin, conf_weight=conf_weight,
              conf_3d_blend=conf_3d_blend, extra=extra,
              diag_null=diag_null, diag_query_mode=diag_query_mode, diag_reducer=diag_reducer)
    if out_tsv is not None:
        search_to_file(query_db, target_db, out_tsv, **kw)
        return _read_hits(out_tsv)
    with tempfile.TemporaryDirectory() as td:
        tmp_tsv = Path(td) / "hits.tsv"
        search_to_file(query_db, target_db, tmp_tsv, **kw)
        return _read_hits(tmp_tsv)


def align_pairs(coords_bin, feat_bin, pairs, *, rescore3d: bool | str | None = None, dump_aln=None,
                kernel: str = "sw_gotoh_t548_aln", extra=()):
    """Score explicit (query, target) pairs with the reference fp32 Gotoh kernel.

    ``rescore3d`` is True/False/None (auto) or ``"legacy"`` (paper-v1 TM-align score).
    """
    if isinstance(rescore3d, str) and rescore3d != "legacy":
        raise ValueError(f"rescore3d must be True, False, None or 'legacy' (got {rescore3d!r})")
    if rescore3d is None:
        rescore3d = kernels.has_rescore3d(kernel)
    if rescore3d == "legacy":
        flags = K.LEGACY_SEARCH_FLAGS
    else:
        flags = K.PRIMARY_SEARCH_FLAGS if rescore3d else K.SEQ_ONLY_SEARCH_FLAGS
    # The reference Gotoh kernels fix the cosine scale at 55.
    keep = []
    it = iter(flags)
    for f in it:
        if f == "--cos-scale":
            next(it)
            continue
        keep.append(f)
    with tempfile.TemporaryDirectory() as td:
        ptsv = Path(td) / "pairs.tsv"
        write_pairs_tsv(ptsv, pairs)
        args = [coords_bin, feat_bin, ptsv, K.DIM, *keep, *extra]
        if dump_aln:
            args += ["--dump-aln", dump_aln]
        r = kernels.run(kernel, args)
    hits = []
    for line in r.stdout.splitlines():
        c = line.split("\t")
        if len(c) >= 3:
            h = Hit(c[0], c[1], float(c[2]))
            if len(c) >= 5:
                h.lddt, h.tm = float(c[3]), float(c[4])
            hits.append(h)
    return hits
