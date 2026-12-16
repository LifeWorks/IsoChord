"""``zerop`` command-line interface.

    zerop featurize  <structures...> -o PREFIX       55D + 512D features -> PREFIX.{coords,feat,tier0}.bin
    zerop createdb   <structures...|PREFIX> -o DB    build an mmap search DB
    zerop search     QUERY_DB TARGET_DB -o hits.tsv  Stage-1 512D + Stage-2 SW (primary config)
    zerop easy-search <query structures> <target structures> -o hits.tsv [--tmp DIR]
    zerop lolalign   hits.tsv -o aligned.tsv         re-rank 0p hits with LoL-align
    zerop calibrate  hits.tsv -o calibrated.tsv      Venn-Abers family/superfamily/fold probabilities
    zerop calibrate-crc scores.npy --labels sccs.txt --alpha 0.40
    zerop index      PREFIX -o index.faiss           FAISS index over 512D vectors (flat | ivf + e-means)
    zerop multimer   Q.pdb T.pdb [...]               chain-matched complex score
    zerop info                                       kernels, TM-align status, constants
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

from . import __version__
from . import constants as K
from .calibrate import CRC_LEVELS, SCOP_POSITIVE_LEVELS, SVA_TABLES
from .lolalign import LolAlignNotFound, _shortlist_rule, detect_lolalign, lolalign_hits, resolve_backend

_LOLALIGN_DEFAULTS = dict(multidomain=1, backend="auto", candidate_seeds=10, refine_seeds=3)
_LOLALIGN_SELECTION = ("top", "fnr", "min_prob", "min_score", "level", "table", "min_k", "max_k")
_STDOUT_PATHS = ("-", "/dev/stdout")


def _is_featurize_prefix(inputs) -> bool:
    return len(inputs) == 1 and Path(f"{inputs[0]}.coords.bin").exists()


def _count_coords_bin(path) -> int:
    with open(path, "rb") as f:
        data = f.read(4)
    if len(data) != 4:
        raise ValueError(f"truncated coords binary: {path}")
    return struct.unpack("<i", data)[0]


def _conf_build_kwargs(a):
    return dict(bfactor_is_plddt=getattr(a, "bfactor_is_plddt", False),
                conf_mode=getattr(a, "conf_mode", "ramp"),
                pae_dir=getattr(a, "pae_dir", None),
                pae_gate=getattr(a, "pae_gate", 10.0),
                pae_chop=getattr(a, "pae_chop", False),
                pae_chop_max=getattr(a, "pae_chop_max", 10.0),
                pae_chop_min_plddt=getattr(a, "pae_chop_min_plddt", 50.0),
                pae_chop_min_len=getattr(a, "pae_chop_min_len", 35))


def _entries_from_inputs(inputs, workers, conf_opts=None):
    from .io import load_set
    from .search import collect_structures, featurize_files
    if _is_featurize_prefix(inputs):
        return load_set(inputs[0])
    return featurize_files(collect_structures(inputs), workers=workers, **(conf_opts or {}))


def _entries_from_inputs_for_args(inputs, workers, a, *, assume_bfactor_is_plddt=False):
    opts = _conf_build_kwargs(a)
    if assume_bfactor_is_plddt:
        opts.update(bfactor_is_plddt=True, assume_bfactor_is_plddt=True)
    default = (not opts["bfactor_is_plddt"] and opts["conf_mode"] == "ramp"
               and opts["pae_dir"] is None and opts["pae_gate"] == 10.0 and not opts["pae_chop"])
    if default:
        # Keep the long-standing two-argument helper shape (and monkeypatch compatibility)
        # when no confidence/PAE build option was requested.
        return _entries_from_inputs(inputs, workers)
    return _entries_from_inputs(inputs, workers, opts)


def cmd_featurize(a):
    from .io import write_set
    from .search import collect_structures, featurize_files
    ents = featurize_files(collect_structures(a.inputs), workers=a.workers, **_conf_build_kwargs(a))
    paths = write_set(a.output, ents)
    print(json.dumps({k: str(v) for k, v in paths.items()} | {"n": len(ents)}))


def cmd_createdb(a):
    from .search import createdb, createdb_from_prefix
    if _is_featurize_prefix(a.inputs):
        createdb_from_prefix(a.inputs[0], a.output, pae_chop=a.pae_chop)
        n = _count_coords_bin(f"{a.inputs[0]}.coords.bin")
        print(f"created {a.output} ({n} entries)")
        return
    ents = _entries_from_inputs_for_args(a.inputs, a.workers, a)
    createdb(ents, a.output)
    print(f"created {a.output} ({len(ents)} entries)")


def _rescore_arg(a):
    return {"auto": None, "on": True, "off": False, "legacy": "legacy"}[a.rescore3d]


def _validate_search_args(parser, a):
    from .search import _gpu_search_flags
    try:
        _gpu_search_flags(a.gpu, a.stage1_mode, a.diag_d, a.diag_bits, a.diag_top2_band,
                          a.diag_znorm, a.diag_load_index, a.stage1_only, a.out_bin,
                          diag_null=a.diag_null, diag_query_mode=a.diag_query_mode,
                          diag_reducer=a.diag_reducer)
    except ValueError as exc:
        parser.error(str(exc))
    if a.stage1_only and _rescore_arg(a):
        parser.error("--stage1-only conflicts with --rescore3d on")
    if a.gpu is not None:
        cpu_options = {
            "--threads": a.threads is not None, "--isa": a.isa is not None,
            "--gate-enable": a.gate_enable, "--gate-mode": a.gate_mode is not None,
            "--gate-thresh": a.gate_thresh is not None, "--skip-rev-early": a.skip_rev_early,
            "--dump-pre3d": a.dump_pre3d is not None, "--bnb-exact": a.bnb_exact,
            "--bnb-cqr": a.bnb_cqr is not None,
            "--conf-3d-blend": a.conf_3d_blend,
        }
        unsupported = [flag for flag, enabled in cpu_options.items() if enabled]
        if unsupported:
            parser.error(f"GPU search does not support {', '.join(unsupported)}")
    thresh_mode = a.stage1_thresh is not None
    if thresh_mode:
        if math.isnan(a.stage1_thresh) or (math.isinf(a.stage1_thresh) and a.stage1_thresh > 0.0):
            parser.error(f"--stage1-thresh must be finite or -inf (got {a.stage1_thresh})")
        if a.topk is not None:
            parser.error("--topk cannot be combined with --stage1-thresh")
    else:
        if a.stage1_min_k is not None or a.stage1_max_k is not None:
            parser.error("--stage1-min-k and --stage1-max-k require --stage1-thresh")
        if a.topk is None:
            a.topk = 4096 if a.lolalign_fnr is not None else 1000

    min_k = 0 if a.stage1_min_k is None else a.stage1_min_k
    max_k = 0 if a.stage1_max_k is None else a.stage1_max_k
    if min_k < 0 or max_k < 0 or (max_k > 0 and min_k > max_k):
        parser.error(f"invalid Stage-1 rank bounds (min_k={min_k}, max_k={max_k})")
    a.stage1_min_k = min_k
    a.stage1_max_k = max_k
    if thresh_mode and a.max_out is not None and a.max_out < 0:
        parser.error(f"--max-out must be nonnegative in --stage1-thresh mode (got {a.max_out})")

    gate_thresh_set = a.gate_thresh is not None
    if gate_thresh_set and not math.isfinite(a.gate_thresh):
        parser.error(f"--gate-thresh must be finite (got {a.gate_thresh})")
    if a.gate_enable and not gate_thresh_set:
        parser.error("--gate-enable requires --gate-thresh")
    if not a.gate_enable and gate_thresh_set:
        parser.error("--gate-thresh requires --gate-enable")
    if not a.gate_enable and a.gate_mode is not None:
        parser.error("--gate-mode requires --gate-enable")
    if a.skip_rev_early and not a.gate_enable:
        parser.error("--skip-rev-early requires --gate-enable")
    if a.gate_enable:
        rescore3d = _rescore_arg(a)
        if rescore3d is False:
            parser.error("--gate-enable requires --rescore3d")
        if rescore3d is None:
            from . import kernels
            try:
                has_3d = kernels.has_rescore3d("sw_fast_0p_mmap")
            except kernels.KernelNotFound:
                has_3d = False
            if not has_3d:
                parser.error("--gate-enable requires --rescore3d")
    if a.dump_pre3d is not None and (a.gate_enable or a.skip_rev_early):
        parser.error("--dump-pre3d cannot be combined with --gate-enable or --skip-rev-early")

    do_bnb = a.bnb_exact or a.bnb_cqr is not None
    if a.bnb_exact and a.bnb_cqr is not None:
        parser.error("--bnb-exact and --bnb-cqr are mutually exclusive")
    if do_bnb:
        if a.bnb_cqr is not None and not str(a.bnb_cqr):
            parser.error("--bnb-cqr requires a non-empty model path")
        rescore3d = _rescore_arg(a)
        if rescore3d is False:
            parser.error("--bnb-exact/--bnb-cqr require --rescore3d")
        if rescore3d == "legacy" and a.bnb_cqr is not None:
            parser.error("--bnb-cqr models are fit on the MIT TM_ms score and cannot prune --rescore3d legacy; "
                         "use --bnb-exact or --rescore3d on")
        if rescore3d is None:
            from . import kernels
            try:
                has_3d = kernels.has_rescore3d("sw_fast_0p_mmap")
            except kernels.KernelNotFound:
                has_3d = False
            if not has_3d:
                parser.error("--bnb-exact/--bnb-cqr require --rescore3d")
        if a.no_rev:
            parser.error("--bnb-exact/--bnb-cqr require reverse subtraction (omit --no-rev)")
        if thresh_mode:
            effective_max_out = 0 if a.max_out is None else a.max_out
        else:
            effective_max_out = a.topk if a.max_out is None else a.max_out
        if effective_max_out is None or effective_max_out <= 0:
            parser.error("--bnb-exact/--bnb-cqr require --max-out > 0")
        if a.gate_enable:
            parser.error("--bnb-exact/--bnb-cqr cannot be combined with --gate-enable")
        if a.skip_rev_early:
            parser.error("--bnb-exact/--bnb-cqr cannot be combined with --skip-rev-early")
        if a.dump_pre3d is not None:
            parser.error("--bnb-exact/--bnb-cqr cannot be combined with --dump-pre3d")

    if a.lolalign:
        if a.stage1_only:
            parser.error("--lolalign requires Stage-2 search hits")
        if a.output is None:
            a.output = "-"
        if a.lolalign_keep_zerop is not None:
            raw, aligned = a.lolalign_keep_zerop, a.output
            if (raw in _STDOUT_PATHS and aligned in _STDOUT_PATHS) or Path(raw).resolve() == Path(aligned).resolve():
                parser.error("--lolalign-keep-zerop and --output must be different destinations")
        _validate_lolalign_args(parser, a, integrated=True)
    else:
        if a.no_aln_seq:
            parser.error("--no-aln-seq requires --lolalign")
        if a.lolalign_force_cal:
            parser.error("--lolalign-force-cal requires --lolalign")
        for name in [*("lolalign_" + key for key in (*_LOLALIGN_DEFAULTS, *_LOLALIGN_SELECTION)),
                     "lolalign_keep_zerop", "foldseek_bin", "lolalign_lib"]:
            if getattr(a, name) is not None:
                parser.error(f"--{name.replace('_', '-')} requires --lolalign")


def _validate_lolalign_args(parser, a, *, integrated=False):
    prefix = "lolalign_" if integrated else ""
    flag_prefix = prefix.replace("_", "-")
    options = {key: getattr(a, prefix + key) for key in _LOLALIGN_DEFAULTS}
    options = {key: _LOLALIGN_DEFAULTS[key] if value is None else value for key, value in options.items()}
    selection = {key: getattr(a, prefix + key) for key in _LOLALIGN_SELECTION}
    if selection["top"] is not None and selection["top"] < 0:
        parser.error(f"--{flag_prefix}top must be nonnegative")
    for key, minimum in (("candidate_seeds", 1), ("refine_seeds", 0)):
        if options[key] < minimum:
            flag = (prefix + key).replace("_", "-")
            parser.error(f"--{flag} must be {'positive' if minimum else 'nonnegative'}")
    if a.threads is not None and a.threads <= 0:
        parser.error("--threads must be positive")
    fnr, min_prob, min_score = (selection[key] for key in ("fnr", "min_prob", "min_score"))
    calibrated_mode = fnr is not None or min_prob is not None
    if all(value is None for value in (fnr, min_prob, min_score)):
        for key in ("min_k", "max_k"):
            if selection[key] is not None:
                flag = key.replace("_", "-")
                parser.error(f"--{flag_prefix}{flag} requires --{flag_prefix}fnr, --{flag_prefix}min-prob, "
                             f"or --{flag_prefix}min-score")
    force_cal = getattr(a, prefix + "force_cal")
    if not calibrated_mode:
        for key in ("level", "table"):
            if selection[key] is not None:
                parser.error(f"--{flag_prefix}{key} requires --{flag_prefix}fnr or --{flag_prefix}min-prob")
        if force_cal:
            force_flag = "--lolalign-force-cal" if integrated else "--force"
            parser.error(f"{force_flag} requires --{flag_prefix}fnr or --{flag_prefix}min-prob")
    if integrated:
        rescore3d = _rescore_arg(a)
        score_mode = "legacy" if rescore3d == "legacy" else "mit"
        if fnr is not None and score_mode != "legacy":
            parser.error("--lolalign-fnr requires --rescore3d legacy until MIT scores have a CRC refit")
        if min_prob is not None and not force_cal:
            no_3d = rescore3d is False or (rescore3d is None and a.gpu is not None)
            if rescore3d is None and a.gpu is None:
                from . import kernels
                try:
                    no_3d = not kernels.has_rescore3d("sw_fast_0p_mmap")
                except kernels.KernelNotFound:
                    pass
            if no_3d:
                parser.error("--lolalign-min-prob requires --rescore3d on or --lolalign-force-cal")
    else:
        score_mode = a.score_mode
    selection["score_mode"] = score_mode
    explicit_table = selection.pop("table")
    selection["cal_table"] = explicit_table
    selection["min_k"] = selection["min_k"] or 0
    selection["max_k"] = selection["max_k"] or 0
    try:
        rule = _shortlist_rule(**selection, aa_weight=a.aa_weight)
        selection["level"] = rule.level
        selection["cal_table"] = rule.table
        options["backend"] = resolve_backend(options["backend"], a.foldseek_bin, a.lolalign_lib)
    except (ValueError, LolAlignNotFound) as exc:
        parser.error(str(exc))
    if integrated and calibrated_mode:
        if fnr is not None and (
            a.stage1_thresh is not None
            or (a.topk is not None and a.topk < 4096)
            or (a.max_out is not None and 0 < a.max_out < 4096)
        ):
            print("Warning: --lolalign-fnr cutoffs were calibrated at Stage-1 --topk 4096 "
                  "without --stage1-thresh or --max-out < 4096; a narrower Stage-1 candidate "
                  "set weakens the certified FNR bound.", file=sys.stderr)
        score_mods = [
            flag for enabled, flag in (
                (a.tm_fast1, "--tm-fast1"),
                (a.no_rev, "--no-rev"),
                (a.gate_enable, "--gate-enable"),
                (a.bnb_exact, "--bnb-exact"),
                (a.bnb_cqr is not None, "--bnb-cqr"),
            ) if enabled
        ]
        if score_mods:
            print(f"Warning: {', '.join(score_mods)} changes Stage-2 scores relative to the "
                  f"calibrated {rule.table} reference regime.", file=sys.stderr)
    if calibrated_mode and explicit_table is not None:
        eff_aa = K.AA_WEIGHT if a.aa_weight is None else a.aa_weight
        table_aa = 0.0 if explicit_table.removesuffix("_legacy").endswith("_aa00") else K.AA_WEIGHT
        if abs(eff_aa - table_aa) >= 1e-6:
            print(f"Warning: explicit calibration table {explicit_table} was calibrated at "
                  f"aa_weight={table_aa:g}, but search uses aa_weight={eff_aa:g}.", file=sys.stderr)
    a.lolalign_options = dict(options, **selection, force_cal=force_cal,
                              threads=a.threads, workers=getattr(a, "workers", None),
                              aa_weight=K.AA_WEIGHT if a.aa_weight is None else a.aa_weight,
                              include_aln_seq=not a.no_aln_seq, tmp=getattr(a, "tmp", None))


def _validate_lolalign_sources(parser, a):
    query_flags = ("query_db", "query", "query_fsdb")
    if sum(getattr(a, flag) is not None for flag in query_flags) != 1:
        parser.error("choose one LoL-align query source: --query-db, --query, or --query-fsdb")
    for suffix in ("_db", "", "_fsdb"):
        if getattr(a, "target" + suffix) is not None and getattr(a, "query" + suffix) is None:
            spelling = suffix.replace("_", "-")
            parser.error(f"--target{spelling} requires --query{spelling}")
    if a.query_fsdb is not None and a.backend == "0p-lib":
        parser.error("--query-fsdb requires the foldseek backend")
    _validate_lolalign_args(parser, a)
    if a.query_fsdb is not None and a.lolalign_options["backend"].name != "foldseek":
        parser.error("--query-fsdb requires the foldseek backend (pass --backend foldseek)")


def _run_search_output(query_db, target_db, out, *, topk, threads, rescore3d,
                       aa_weight=None, rev=True, tm_fast1=False,
                       stage1_thresh=None, stage1_min_k=0, stage1_max_k=0, max_out=None,
                       isa=None, gate_enable=False, gate_mode=None, gate_thresh=None,
                       skip_rev_early=False, dump_pre3d=None, timing_json=None,
                       bnb_exact=False, bnb_cqr=None, conf_weight=False, **gpu_options):
    from .search import search_to_file
    kw = dict(topk=topk, threads=threads, rescore3d=rescore3d, aa_weight=aa_weight,
              rev=rev, tm_fast1=tm_fast1, stage1_thresh=stage1_thresh,
              stage1_min_k=stage1_min_k, stage1_max_k=stage1_max_k, max_out=max_out,
              isa=isa, gate_enable=gate_enable, gate_mode=gate_mode,
              gate_thresh=gate_thresh, skip_rev_early=skip_rev_early,
              dump_pre3d=dump_pre3d, timing_json=timing_json,
              bnb_exact=bnb_exact, bnb_cqr=bnb_cqr, conf_weight=conf_weight, **gpu_options)
    if dump_pre3d is not None:
        Path(dump_pre3d).parent.mkdir(parents=True, exist_ok=True)
    if timing_json is not None:
        Path(timing_json).parent.mkdir(parents=True, exist_ok=True)
    if gpu_options.get("out_bin") is not None:
        Path(gpu_options["out_bin"]).parent.mkdir(parents=True, exist_ok=True)
    if out not in _STDOUT_PATHS:
        if out is not None:
            Path(out).parent.mkdir(parents=True, exist_ok=True)
        search_to_file(query_db, target_db, out, **kw)
        return
    with tempfile.TemporaryDirectory() as td:
        tmp_tsv = Path(td) / "hits.tsv"
        search_to_file(query_db, target_db, tmp_tsv, **kw)
        with open(tmp_tsv, "r") as fh:
            shutil.copyfileobj(fh, sys.stdout)


def _exit_called_process_error(exc):
    msg = exc.stderr or exc.stdout
    if msg:
        if isinstance(msg, bytes):
            msg = msg.decode(errors="replace")
        sys.stderr.write(msg)
        if not msg.endswith("\n"):
            sys.stderr.write("\n")
    sys.exit(exc.returncode)


def _run_search_output_or_exit(*args, **kwargs):
    try:
        _run_search_output(*args, **kwargs)
    except subprocess.CalledProcessError as exc:
        _exit_called_process_error(exc)


def _search_kwargs(a):
    return dict(
        topk=a.topk,
        threads=a.threads,
        rescore3d=_rescore_arg(a),
        aa_weight=a.aa_weight,
        rev=not a.no_rev,
        tm_fast1=a.tm_fast1,
        stage1_thresh=a.stage1_thresh,
        stage1_min_k=a.stage1_min_k,
        stage1_max_k=a.stage1_max_k,
        max_out=a.max_out,
        isa=a.isa,
        gate_enable=a.gate_enable,
        gate_mode=a.gate_mode,
        gate_thresh=a.gate_thresh,
        skip_rev_early=a.skip_rev_early,
        dump_pre3d=a.dump_pre3d,
        timing_json=a.timing_json,
        bnb_exact=a.bnb_exact,
        bnb_cqr=a.bnb_cqr,
        gpu=a.gpu,
        stage1_mode=a.stage1_mode,
        diag_d=a.diag_d,
        diag_bits=a.diag_bits,
        diag_top2_band=a.diag_top2_band,
        diag_znorm=a.diag_znorm,
        diag_load_index=a.diag_load_index,
        diag_null=a.diag_null,
        diag_query_mode=a.diag_query_mode,
        diag_reducer=a.diag_reducer,
        stage1_only=a.stage1_only,
        out_bin=a.out_bin,
        conf_weight=a.conf_weight,
        conf_3d_blend=a.conf_3d_blend,
    )


def _align_output(a, hits, **sources):
    try:
        lolalign_hits(hits, a.output, **sources, **a.lolalign_options)
    except (RuntimeError, ValueError, OSError) as exc:
        sys.exit(f"LoL-align: {exc}")


def _search_and_align(a, qdb, tdb, **sources):
    kwargs = _search_kwargs(a)
    if not a.lolalign:
        out = "-" if a.output is None and a.out_bin is None else a.output
        _run_search_output_or_exit(qdb, tdb, out, **kwargs)
        return
    with tempfile.TemporaryDirectory(dir=a.lolalign_options["tmp"]) as td:
        keep = a.lolalign_keep_zerop
        hits = Path(td) / "hits.tsv" if keep is None or keep in _STDOUT_PATHS else keep
        _run_search_output_or_exit(qdb, tdb, hits, **kwargs)
        if keep in _STDOUT_PATHS:
            with open(hits) as fh:
                shutil.copyfileobj(fh, sys.stdout)
        _align_output(a, hits, **sources)


def cmd_search(a):
    _search_and_align(a, a.query_db, a.target_db, query_db=a.query_db, target_db=a.target_db)


def _prepare_easy_source(inputs, prefix, a, *, assume_bfactor_is_plddt):
    from .search import createdb, createdb_from_prefix
    if _is_featurize_prefix(inputs):
        return createdb_from_prefix(inputs[0], prefix), None
    entries = _entries_from_inputs_for_args(
        inputs, a.workers, a, assume_bfactor_is_plddt=assume_bfactor_is_plddt)
    return createdb(entries, prefix), entries


def cmd_easy_search(a):
    with tempfile.TemporaryDirectory(dir=a.tmp) as td:
        qdb, qentries = _prepare_easy_source(a.query, Path(td) / "q", a, assume_bfactor_is_plddt=a.query_bfactor_is_plddt)
        tdb, tentries = _prepare_easy_source(a.target, Path(td) / "t", a, assume_bfactor_is_plddt=a.target_bfactor_is_plddt)
        _search_and_align(a, qdb, tdb, query_paths=a.query, target_paths=a.target,
                          query_entries=qentries, target_entries=tentries)


def cmd_lolalign(a):
    _align_output(a, a.hits, query_paths=a.query, target_paths=a.target,
                  query_db=a.query_db, target_db=a.target_db, query_fsdb=a.query_fsdb, target_fsdb=a.target_fsdb)


def _write_ca_pdb(path, ca, aa="A"):
    """Write a CA-only PDB (one chain) for the self-test."""
    three = {"A": "ALA", "G": "GLY", "L": "LEU", "K": "LYS", "E": "GLU"}
    lines = []
    for i, (x, y, z) in enumerate(ca, 1):
        res = three[aa[(i - 1) % len(aa)]]
        lines.append(f"ATOM  {i:5d}  CA  {res} A{i:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00 90.00           C  ")
    lines.append("END")
    Path(path).write_text("\n".join(lines) + "\n")


def run_self_test() -> int:
    """Check the installed kernels and run a tiny end-to-end search. Returns a process exit code."""
    import numpy as np

    from . import kernels
    from .search import createdb, featurize_files, search_to_file

    def say(msg):
        print(f"zerop self-test: {msg}", flush=True)

    try:
        exe = kernels.find_kernel("sw_fast_0p_mmap")
    except kernels.KernelNotFound as exc:
        say(f"FAIL: {exc}. Build the kernels first: cmake -S . -B build && cmake --build build -j")
        return 1
    say(f"zerop {__version__}; kernel {exe}")
    rc = subprocess.run([str(exe), "--self-test"], capture_output=True, text=True)
    if rc.returncode != 0:
        say(f"FAIL: sw_fast_0p_mmap --self-test exited {rc.returncode}\n{rc.stdout}{rc.stderr}")
        return 1
    say("sw_fast_0p_mmap --self-test passed")

    # Ideal alpha helix, a rotated + jittered copy, and a random-walk decoy of the same length.
    n = 64
    t = np.arange(n) * np.deg2rad(100.0)
    helix = np.stack([2.3 * np.cos(t), 2.3 * np.sin(t), 1.5 * np.arange(n)], axis=1)
    rng = np.random.default_rng(0)
    c, s_ = np.cos(0.7), np.sin(0.7)
    rot = np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])
    copy = helix @ rot.T + np.array([10.0, -4.0, 3.0]) + rng.normal(0.0, 0.2, helix.shape)
    steps = rng.normal(size=(n, 3))
    steps *= 3.8 / np.linalg.norm(steps, axis=1, keepdims=True)
    decoy = np.cumsum(steps, axis=0)
    seq = "AELKKLLEEA"
    with tempfile.TemporaryDirectory(prefix="zerop_selftest_") as td:
        td = Path(td)
        for name, ca in (("query", helix), ("copy", copy), ("decoy", decoy)):
            _write_ca_pdb(td / f"{name}.pdb", ca, seq)
        q = createdb(featurize_files([td / "query.pdb"], workers=1), td / "q")
        g = createdb(featurize_files([td / "copy.pdb", td / "decoy.pdb"], workers=1), td / "g")
        out = search_to_file(q, g, td / "hits.tsv", topk=2, rescore3d=True)
        rows = [line.split("\t") for line in Path(out).read_text().splitlines() if line.strip()]
    scores = {r[1]: float(r[2]) for r in rows}
    if not rows or rows[0][1] != "copy" or not scores["copy"] > scores.get("decoy", float("-inf")):
        say(f"FAIL: expected the helix copy to rank first, got {rows}")
        return 1
    say(f"end-to-end search passed (copy score {scores['copy']:.4g}, "
        f"decoy score {scores.get('decoy', float('nan')):.4g})")
    say("OK")
    return 0


class _SelfTestAction(argparse.Action):
    def __init__(self, option_strings, dest, **kw):
        super().__init__(option_strings, dest, nargs=0, default=argparse.SUPPRESS, **kw)

    def __call__(self, parser, namespace, values, option_string=None):
        parser.exit(run_self_test())


#: DB sidecars that ``compressca`` must never overwrite.
_DB_SIDECARS = (".meta", ".aa", ".ca", ".feat_u8", ".rscale_f32", ".conf_u8", ".seg_i32", ".tier0_fp16")


def _same_path(a: Path, b: Path) -> bool:
    if a.resolve() == b.resolve():
        return True
    try:
        return a.exists() and b.exists() and a.samefile(b)
    except OSError:
        return False


def cmd_compressca(a):
    from . import kernels
    if a.delete_ca and a.no_verify:
        sys.exit("compressca: --delete-ca requires the verified round trip; drop --no-verify")
    if a.output is not None:
        out = Path(a.output)
        for sfx in _DB_SIDECARS:
            side = Path(f"{a.db}{sfx}")
            if _same_path(out, side):
                sys.exit(f"compressca: output {out} would overwrite the DB sidecar {side}; "
                         f"use the default <db>.ca_d16")
    if a.delete_ca and a.output is not None and not _same_path(Path(a.output), Path(f"{a.db}.ca_d16")):
        sys.exit("compressca: --delete-ca needs the default output <db>.ca_d16 (the engines read only that path)")
    try:
        kernels.find_kernel("sw_fast_0p_mmap")
    except kernels.KernelNotFound as exc:
        sys.exit(f"compressca: {exc}")
    args = ["compressca", a.db]
    if a.output is not None:
        args.append(a.output)
    if a.scale is not None:
        args += ["--scale", str(a.scale)]
    if not a.no_verify:
        args.append("--verify")
    r = kernels.run("sw_fast_0p_mmap", args, capture=False, check=False)
    if r.returncode != 0:
        sys.exit(r.returncode)
    if a.delete_ca:
        ca = Path(f"{a.db}.ca")
        d16 = Path(a.output) if a.output is not None else Path(f"{a.db}.ca_d16")
        if not d16.exists():
            sys.exit(f"compressca: {d16} was not written; keeping {ca}")
        ca.unlink(missing_ok=True)
        print(f"removed {ca} (search engines read {d16} directly)")


def default_diag_index_path(db, diag_d=None, diag_bits=None, conf_weight=False) -> str:
    """``<db>.diag_d<D>_b<B>[_conf].diagidx`` using the GPU engine's defaults for omitted values."""
    bits = 1 if diag_bits is None else diag_bits
    d = diag_d if diag_d is not None else (512 if bits == 1 else 128)
    return f"{db}.diag_d{d}_b{bits}{'_conf' if conf_weight else ''}.diagidx"


def cmd_diag_index(a):
    from . import kernels
    try:
        kernels.find_kernel("sw_fast_0p_gpu")
    except kernels.KernelNotFound as exc:
        sys.exit(f"diag-index: {exc}. Build it with cmake -DZEROP_WITH_CUDA=ON.")
    out = a.output or default_diag_index_path(a.db, a.diag_d, a.diag_bits, a.conf_weight)
    args = ["build-diag-index", a.db, out, "--gpu", str(a.gpu)]
    if a.diag_d is not None:
        args += ["--diag-d", str(a.diag_d)]
    if a.diag_bits is not None:
        args += ["--diag-bits", str(a.diag_bits)]
    if a.conf_weight:
        args.append("--conf-weight")
    r = kernels.run("sw_fast_0p_gpu", args, capture=False, check=False)
    if r.returncode != 0:
        sys.exit(r.returncode)
    print(f"wrote {out}")


def cmd_calibrate_crc(a):
    import numpy as np

    from .calibrate import build_scop_positives, fnr_crc_from_positive_scores

    try:
        labels = a.labels.read_text().split()
        scores = np.load(a.scores, mmap_mode="r", allow_pickle=False)
        if (not isinstance(scores, np.ndarray) or scores.shape != (len(labels), len(labels))
                or scores.dtype.kind != "f"):
            raise ValueError("expected a square floating-point .npy matrix with one SCOP label per row")
        if not 0 < a.alpha < 1:
            raise ValueError("--alpha must be in (0, 1)")
        positives, folds = build_scop_positives(labels, a.positive_level)
        rows = range(len(labels))
        if a.calibration_rows is not None:
            rows = [int(value) for value in a.calibration_rows.read_text().split()]
            if len(set(rows)) != len(rows) or any(i < 0 or i >= len(labels) for i in rows):
                raise ValueError("--calibration-rows must contain distinct in-range row indices")
        result, = fnr_crc_from_positive_scores(
            [scores[i, positives[i]] for i in rows], [a.alpha],
            cluster_ids=folds[list(rows)], n_quantiles=2001,
        )
        if not math.isfinite(result["lambda_"]):
            result["lambda_"] = str(result["lambda_"])
        result["positive_level"] = a.positive_level
        payload = json.dumps(result, allow_nan=False) + "\n"
        if a.output is None:
            sys.stdout.write(payload)
        else:
            a.output.write_text(payload)
    except (OSError, ValueError) as exc:
        sys.exit(f"calibrate-crc: {exc}")


def cmd_calibrate(a):
    from .calibrate import SVALookup
    rows = []
    scores = []
    with open(a.hits) as fh:
        for lineno, raw in enumerate(fh, 1):
            if not raw.strip():
                continue
            cols = raw.rstrip("\n").split("\t")
            if not rows and len(cols) >= 3 and [c.lower() for c in cols[:3]] == ["query", "target", "score"]:
                continue
            if len(cols) < 3:
                sys.exit(f"calibrate: {a.hits}:{lineno}: expected at least 3 tab-separated columns, got {len(cols)}")
            if len(cols) < 5 and not a.force:
                sys.exit(f"calibrate: {a.hits}:{lineno}: hit has no TM/LDDT columns, so it was not produced by a "
                         "3D-rescored search (--rescore3d, or --rescore3d legacy with a *_legacy table). "
                         "Use --force to apply anyway.")
            try:
                sc = float(cols[2])
            except ValueError:
                sys.exit(f"calibrate: {a.hits}:{lineno}: invalid numeric score {cols[2]!r}")
            if not math.isfinite(sc):
                sys.exit(f"calibrate: {a.hits}:{lineno}: non-finite score {cols[2]!r}")
            if not a.force:
                try:
                    lddt_v, tm_v = float(cols[3]), float(cols[4])
                except ValueError:
                    sys.exit(f"calibrate: {a.hits}:{lineno}: invalid LDDT/TM fields ({cols[3]!r}, {cols[4]!r}); "
                             "use --force to apply without 3D rescoring")
                if not (math.isfinite(lddt_v) and math.isfinite(tm_v)):
                    sys.exit(f"calibrate: {a.hits}:{lineno}: non-finite LDDT/TM fields ({cols[3]!r}, {cols[4]!r})")
            rows.append(cols)
            if sc < 0.0 and not a.force:
                sys.exit(f"calibrate: {cols[0]}\t{cols[1]} has negative score {sc} (gated-out/rejected hit); pass --force to override")
            scores.append(sc)
    lut = SVALookup(a.table)
    p = lut.predict(scores) if scores else {}
    keys = ("fam_p", "sfam_p", "fold_p", "fam_p_low", "fam_p_high", "sfam_p_low", "sfam_p_high",
            "fold_p_low", "fold_p_high")
    if a.table.startswith("cath"):
        headers = ("s35_p", "hom_p", "top_p", "s35_p_low", "s35_p_high", "hom_p_low", "hom_p_high",
                   "top_p_low", "top_p_high")
    else:
        headers = keys
    with open(a.output, "w") as fh:
        fh.write("\t".join(["query", "target", "score", *headers]) + "\n")
        for i, r in enumerate(rows):
            fh.write("\t".join(r[:3] + [f"{p[k][i]:.4f}" for k in keys]) + "\n")


def cmd_index(a):
    import faiss
    import numpy as np
    from .index import build_index
    Z = np.fromfile(f"{a.prefix}.tier0.bin", np.float32).reshape(-1, K.TIER0_DIM)
    idx = build_index(Z, a.kind, nlist=a.nlist, lists=a.lists, nprobe=a.nprobe, use_emeans=not a.no_emeans)
    faiss.write_index(idx, a.output)
    print(f"wrote {a.output} ({idx.ntotal} vectors, {a.kind})")


def cmd_multimer(a):
    from .complexes import chain_entries, multimer_scores
    from .structure import structure_stem
    q_stem = structure_stem(a.query)
    seen_targets: dict[str, str] = {}
    t_specs = []
    for i, tp in enumerate(a.targets):
        ts = structure_stem(tp)
        if ts in seen_targets:
            sys.exit(f"multimer: duplicate target name {ts!r} from {seen_targets[ts]!r} and {tp!r}")
        seen_targets[ts] = tp
        t_specs.append((f"t{i}", ts, tp))
    cx = {"q": chain_entries(a.query, prefix="q")}
    chain_display = {e.name: f"{q_stem}_{e.name[2:]}" for e in cx["q"]}
    for tid, ts, tp in t_specs:
        cx[tid] = chain_entries(tp, prefix=tid)
        for e in cx[tid]:
            chain_display[e.name] = f"{ts}_{e.name[len(tid) + 1:]}"
    res = multimer_scores(cx, [("q", tid) for tid, _, _ in t_specs], rescore3d=_rescore_arg(a))
    t_label = {tid: ts for tid, ts, _ in t_specs}
    for (_, tid), r in sorted(res.items(), key=lambda kv: -kv[1]["score"]):
        m = ",".join(f"{chain_display[x]}:{chain_display[y]}" for x, y, _ in r["matches"])
        print(f"{q_stem}\t{t_label[tid]}\t{r['score']:.6g}\t{m}")


def cmd_info(a):
    from . import kernels
    info = {"version": __version__, "constants": {k: getattr(K, k) for k in (
        "DIM", "TIER0_DIM", "TIER0_SEED", "COS_SCALE", "COS_SHIFT", "GAP_OPEN", "GAP_EXTEND", "CSLS", "AA_WEIGHT")}}
    kk = {}
    for name in kernels.KERNELS:
        try:
            kk[name] = str(kernels.find_kernel(name))
        except kernels.KernelNotFound:
            kk[name] = None
    info["kernels"] = kk
    try:
        kernels.find_kernel("sw_fast_0p_mmap")
        info["tmalign"] = kernels.has_tmalign("sw_fast_0p_mmap")
        info["rescore3d"] = kernels.has_rescore3d("sw_fast_0p_mmap")
        info["vnni256"] = kernels.has_vnni256("sw_fast_0p_mmap")
    except kernels.KernelNotFound:
        info["tmalign"] = None
        info["rescore3d"] = None
        info["vnni256"] = None
    info["lolalign"] = detect_lolalign()
    print(json.dumps(info, indent=2))


def main(argv=None):
    from .search import DIAG_CHOICES

    p = argparse.ArgumentParser(prog="zerop", description="Zero-parameter protein structure search (0p).")
    p.add_argument("--version", action="version", version=f"zerop {__version__}")
    p.add_argument("--self-test", action=_SelfTestAction,
                   help="run the kernel self-test and a tiny end-to-end search, then exit")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_workers(sp):
        sp.add_argument("--workers", type=int, default=None, help="featurization processes")

    def add_conf_build_opts(sp):
        sp.add_argument("--bfactor-is-plddt", action="store_true",
                        help="use C-alpha B-factors as pLDDT for detected AFDB/ModelCIF models. "
                             "Other files use occupancy with a warning.")
        sp.add_argument("--conf-mode", choices=("ramp", "linear", "gaussian", "mask50"), default="ramp")
        sp.add_argument("--pae-dir", default=None, help="directory of AFDB PAE JSON files")
        sp.add_argument("--pae-gate", type=float, default=10.0,
                        help="maximum symmetric PAE for descriptor partners (default 10.0)")

    def add_pae_chop_opts(sp):
        sp.add_argument("--pae-chop", action="store_true",
                        help="write Stage-1 PAE block vectors using C-alpha pLDDT and --pae-dir; "
                             "use whole-chain vectors without --pae-dir or when no block qualifies")
        sp.add_argument("--pae-chop-max", type=float, default=10.0,
                        help="maximum symmetric PAE within a block in angstroms (default 10.0)")
        sp.add_argument("--pae-chop-min-plddt", type=float, default=50.0,
                        help="minimum residue pLDDT for a block (default 50.0)")
        sp.add_argument("--pae-chop-min-len", type=int, default=35,
                        help="minimum block size in residues (default 35)")

    def add_lolalign_opts(sp, *, integrated=False):
        prefix = "lolalign-" if integrated else ""
        defaults = {} if integrated else _LOLALIGN_DEFAULTS
        selection = sp.add_mutually_exclusive_group()
        selection.add_argument(f"--{prefix}top", type=int,
                               help="maximum 0p hits to align per query (default 100, 0 = all)")
        selection.add_argument(f"--{prefix}fnr", type=float,
                               help="conformal FNR target on Stage-2 scores (e.g. 0.20)")
        selection.add_argument(f"--{prefix}min-prob", type=float,
                               help="minimum inclusive calibrated SVA probability (e.g. 0.25)")
        selection.add_argument(f"--{prefix}min-score", type=float, help="minimum Stage-2 0p score")
        sp.add_argument(f"--{prefix}level", choices=CRC_LEVELS,
                        help="calibration hierarchy level (default sfam_excl for FNR, fold for SVA)")
        sp.add_argument(f"--{prefix}table", choices=SVA_TABLES,
                        help="calibration table (default SCOPe table matching --aa-weight)")
        sp.add_argument(f"--{prefix}min-k", type=int, help="per-query floor for cutoff selection (default 0)")
        sp.add_argument(f"--{prefix}max-k", type=int, help="per-query cap for cutoff selection (0 = uncapped)")
        force_flag = "--lolalign-force-cal" if integrated else "--force"
        sp.add_argument(force_flag, action="store_true", dest=f"{prefix.replace('-', '_')}force_cal",
                        help="allow applying calibration cutoffs to hits without lDDT and TM columns")
        sp.add_argument(f"--{prefix}multidomain", type=int, choices=(0, 1), default=defaults.get("multidomain"),
                        help="enable multidomain alignment (default 1)")
        sp.add_argument(f"--{prefix}backend", choices=("auto", "foldseek", "0p-lib"), default=defaults.get("backend"),
                        help="LoL-align backend (default auto)")
        sp.add_argument("--foldseek-bin", metavar="PATH", help="Foldseek executable with lolalign")
        sp.add_argument("--lolalign-lib", metavar="PATH", help="user-built shared library exposing the continuous 55D 0p ABI")
        sp.add_argument(f"--{prefix}candidate-seeds", type=int, default=defaults.get("candidate_seeds"),
                        help="candidate seeds per pair (default 10)")
        sp.add_argument(f"--{prefix}refine-seeds", type=int, default=defaults.get("refine_seeds"),
                        help="seeds to refine per pair (default 3)")
        sp.add_argument("--no-aln-seq", action="store_true", help="omit qaln and taln columns")

    def add_search_opts(sp):
        sp.add_argument("--topk", type=int, default=None,
                        help="Stage-1 shortlist size (default 1000, or 4096 with --lolalign-fnr, "
                             "when --stage1-thresh is unset)")
        sp.add_argument("--threads", type=int, default=None)
        sp.add_argument("--gpu", nargs="?", const=0, type=int, metavar="DEVICE",
                        help="use the CUDA search engine (device 0 when omitted)")
        sp.add_argument("--stage1-mode", choices=("tier0", "diag"))
        sp.add_argument("--diag-d", type=int, choices=(128, 256, 512))
        sp.add_argument("--diag-bits", type=int, choices=(1, 4, 8))
        for flag, choices in DIAG_CHOICES.items():
            sp.add_argument(flag, choices=choices)
        sp.add_argument("--diag-top2-band", type=int)
        sp.add_argument("--diag-znorm", action="store_true",
                        help="standardize each diag row using non-self alignable targets")
        sp.add_argument("--diag-load-index", metavar="PATH")
        sp.add_argument("--stage1-only", action="store_true")
        sp.add_argument("--out-bin", metavar="PREFIX", help="write SoA CSR sidecars")
        sp.add_argument("--rescore3d", choices=("auto", "on", "off", "legacy"), default="auto",
                        help="3D rescoring sw*sqrt(TM_ms*lrLDDT) (pure MIT); auto = on for CPU search. "
                             "legacy = paper-v1 TM-align*LDDT (needs a -DZEROP_WITH_TMALIGN=ON build, CPU or GPU; "
                             "default MIT builds reject it)")
        sp.add_argument("--aa-weight", type=float, default=None,
                        help=f"BLOSUM62 weight for 0p search and 0p-lib (default {K.AA_WEIGHT}, 0.0 for structure-only)")
        sp.add_argument("--no-rev", action="store_true",
                        help="disable reverse-query subtraction (forward-only SW; useful for large helical / size-mismatched queries)")
        sp.add_argument("--tm-fast1", action="store_true",
                        help="use 1-pass fast TM-score with --rescore3d legacy")
        sp.add_argument("--isa", choices=("auto", "avx2", "vnni256"), default=None)
        sp.add_argument("--conf-weight", action="store_true",
                        help="weight structural Smith-Waterman and GPU Stage-1 diag with .conf_u8 "
                             "(GPU 3D rescoring requires unit confidence)")
        sp.add_argument("--conf-3d-blend", action="store_true",
                        help="use the legacy confidence blend for 3D rescoring")
        sp.add_argument("--gate-enable", action="store_true")
        sp.add_argument("--gate-mode", choices=("raw", "sqrt_lq", "sqrt_minl", "ka_log"), default=None)
        sp.add_argument("--gate-thresh", type=float, default=None)
        sp.add_argument("--skip-rev-early", action="store_true")
        sp.add_argument("--stage1-thresh", type=float, default=None,
                        help="uncapped threshold in Stage-1 score units; write --stage1-thresh=-inf because "
                             "argparse parses space-separated -inf as an option")
        sp.add_argument("--stage1-min-k", type=int, default=None,
                        help="minimum Stage-1 candidates per query with --stage1-thresh (default 0)")
        sp.add_argument("--stage1-max-k", type=int, default=None,
                        help="maximum Stage-1 candidates per query with --stage1-thresh (0 = uncapped)")
        sp.add_argument("--max-out", type=int, default=None,
                        help="maximum reported hits per query (defaults to --topk, or all passing hits with --stage1-thresh)")
        sp.add_argument("--dump-pre3d", default=None)
        sp.add_argument("--timing-json", default=None)
        sp.add_argument("--bnb-exact", action="store_true",
                        help="exact branch-and-bound for Top-max-out 3D rescoring "
                             "(pruning disabled with --conf-weight)")
        sp.add_argument("--bnb-cqr", default=None, metavar="PATH",
                        help="Mondrian quadratic CQR model JSON for branch-and-bound 3D rescoring")
        sp.add_argument("--lolalign", action="store_true", help="re-rank hits with LoL-align")
        sp.add_argument("--lolalign-keep-zerop", metavar="PATH", help="also write the original 0p hits TSV")
        add_lolalign_opts(sp, integrated=True)

    sp = sub.add_parser("featurize", help="compute 55D + 512D features")
    sp.add_argument("inputs", nargs="+")
    sp.add_argument("-o", "--output", required=True, help="output prefix")
    add_workers(sp)
    add_conf_build_opts(sp)
    add_pae_chop_opts(sp)
    sp.set_defaults(fn=cmd_featurize)

    sp = sub.add_parser("createdb", help="build a search DB from structures or a featurize prefix")
    sp.add_argument("inputs", nargs="+")
    sp.add_argument("-o", "--output", required=True, help="DB prefix")
    add_workers(sp)
    add_conf_build_opts(sp)
    add_pae_chop_opts(sp)
    sp.set_defaults(fn=cmd_createdb)

    sp = sub.add_parser("search", help="search a query DB against a target DB")
    sp.add_argument("query_db")
    sp.add_argument("target_db")
    sp.add_argument("-o", "--output", help="TSV output (default stdout unless --out-bin is set)")
    add_search_opts(sp)
    sp.set_defaults(fn=cmd_search)

    sp = sub.add_parser("easy-search", help="featurize + createdb + search in one step")
    sp.add_argument("query", nargs=1)
    sp.add_argument("target", nargs="+")
    sp.add_argument("-o", "--output", help="TSV output (default stdout unless --out-bin is set)")
    sp.add_argument("--tmp", default=None, help="directory for temporary DBs")
    add_workers(sp)
    add_conf_build_opts(sp)
    for side in ("query", "target"):
        sp.add_argument(f"--{side}-bfactor-is-plddt", action="store_true",
                        help=f"use C-alpha B-factors as pLDDT for {side} models without prediction metadata. "
                             "Experimental files use occupancy with a warning.")
    add_search_opts(sp)
    sp.set_defaults(fn=cmd_easy_search)

    sp = sub.add_parser("lolalign", help="re-rank 0p hits with LoL-align")
    sp.add_argument("hits", help="0p hits TSV")
    sp.add_argument("-o", "--output", required=True, help="LoL-align hits TSV or - for stdout")
    sp.add_argument("--query-db", metavar="QDB", help="query 0p mmap database prefix")
    sp.add_argument("--target-db", metavar="TDB", help="target 0p mmap database prefix (defaults to query)")
    sp.add_argument("--query", nargs="+", metavar="PATH", help="query structures, directories, or a featurize prefix")
    sp.add_argument("--target", nargs="+", metavar="PATH", help="target structures or prefix (defaults to query)")
    sp.add_argument("--query-fsdb", metavar="Q_FSDB", help="query Foldseek database prefix")
    sp.add_argument("--target-fsdb", metavar="T_FSDB", help="target Foldseek database prefix (defaults to query)")
    add_lolalign_opts(sp)
    sp.add_argument("--aa-weight", type=float, default=K.AA_WEIGHT,
                    help=f"BLOSUM62 weight for 0p-lib and calibration table selection (default {K.AA_WEIGHT})")
    sp.add_argument("--threads", type=int, default=None)
    sp.add_argument("--tmp", default=None, help="directory for temporary Foldseek DBs")
    add_workers(sp)
    sp.add_argument("--score-mode", choices=("mit", "legacy"), default="mit",
                    help="3D score used to produce the input TSV (legacy required for FNR)")
    sp.set_defaults(fn=cmd_lolalign)

    sp = sub.add_parser("calibrate", help="add calibrated Venn-Abers probabilities using optional precomputed SCOPe40 v2.01 / CATH S40 maps")
    sp.add_argument("hits")
    sp.add_argument("-o", "--output", required=True)
    sp.add_argument("--table", default="scope_aa14", choices=SVA_TABLES,
                    help="empirical Venn-Abers map for ca_reflect scores from SCOPe40 v2.01 or CATH S40. "
                         "Default names match the MIT --rescore3d score (TM_ms); use *_legacy for --rescore3d legacy")
    sp.add_argument("--force", action="store_true")
    sp.set_defaults(fn=cmd_calibrate)

    sp = sub.add_parser("calibrate-crc", help="fit an unclipped Stage-1 threshold using fold-cluster FNR")
    sp.add_argument("scores", type=Path, help="square .npy score matrix in SCOP label order")
    sp.add_argument("--labels", type=Path, required=True, help="one SCOP classification per domain (e.g. a.1.2.3)")
    sp.add_argument("--alpha", type=float, required=True, help="target fold-cluster false-negative rate")
    sp.add_argument("--positive-level", choices=SCOP_POSITIVE_LEVELS, default="fold_excl",
                    help="positive definition (default fold_excl, same fold and different superfamily)")
    sp.add_argument("--calibration-rows", type=Path, help="file of zero-based calibration query rows (default all)")
    sp.add_argument("-o", "--output", type=Path, help="JSON threshold receipt (default stdout)")
    sp.set_defaults(fn=cmd_calibrate_crc)

    sp = sub.add_parser("index", help="build a FAISS index over 512D vectors")
    sp.add_argument("prefix", help="prefix written by `zerop featurize`")
    sp.add_argument("-o", "--output", required=True)
    sp.add_argument("--kind", choices=("flat", "ivf"), default="flat")
    sp.add_argument("--nlist", type=int, default=256)
    sp.add_argument("--lists", default="Flat", help="FAISS IVF list codec (Flat, SQ8, ...)")
    sp.add_argument("--nprobe", type=int, default=16)
    sp.add_argument("--no-emeans", action="store_true", help="use FAISS spherical k-means instead of e-means")
    sp.set_defaults(fn=cmd_index)

    sp = sub.add_parser("multimer", help="score a query complex against target complexes")
    sp.add_argument("query")
    sp.add_argument("targets", nargs="+")
    sp.add_argument("--rescore3d", choices=("auto", "on", "off", "legacy"), default="auto")
    sp.set_defaults(fn=cmd_multimer)

    sp = sub.add_parser("compressca", help="write the lossless compact .ca_d16 coordinate sidecar for a DB")
    sp.add_argument("db", help="DB prefix from zerop createdb")
    sp.add_argument("-o", "--output", default=None, help="output path (default <db>.ca_d16)")
    sp.add_argument("--scale", type=float, default=None, help="quantization scale (kernel default 1000)")
    sp.add_argument("--no-verify", action="store_true", help="skip the bit-exact round-trip check")
    sp.add_argument("--delete-ca", action="store_true",
                    help="remove <db>.ca after a successful verified write (not allowed with --no-verify)")
    sp.set_defaults(fn=cmd_compressca)

    sp = sub.add_parser("diag-index", help="build a persistent GPU Stage-1 diag index for a target DB")
    sp.add_argument("db", help="target DB prefix")
    sp.add_argument("-o", "--output", default=None,
                    help="index path (default <db>.diag_d<D>_b<B>[_conf].diagidx)")
    sp.add_argument("--gpu", type=int, default=0, metavar="DEVICE", help="CUDA device (default 0)")
    sp.add_argument("--diag-d", type=int, choices=(128, 256, 512))
    sp.add_argument("--diag-bits", type=int, choices=(1, 4, 8))
    sp.add_argument("--conf-weight", action="store_true",
                    help="build a confidence-weighted index from <db>.conf_u8 (search with --conf-weight)")
    sp.set_defaults(fn=cmd_diag_index)

    sp = sub.add_parser("info", help="show kernels, TM-align status and constants")
    sp.set_defaults(fn=cmd_info)

    a = p.parse_args(argv)
    if a.cmd in ("search", "easy-search"):
        _validate_search_args(p, a)
    elif a.cmd == "lolalign":
        _validate_lolalign_sources(p, a)
    a.fn(a)


if __name__ == "__main__":
    main()
