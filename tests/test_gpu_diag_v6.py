"""Numerical, index-format and RTX 2080 Ti gates for the opt-in diag modes."""

from __future__ import annotations

import json
import os
import re
import struct
import time
from pathlib import Path

import numpy as np
import pytest

from test_stage1_diag_gpu import (
    BUILD,
    DB,
    GPU_BIN,
    SRC,
    TC,
    require_file,
    require_gpu,
    run,
    runtime_gpu_bin,
)

def _env_path(name: str) -> Path:
    val = os.environ.get(name, "").strip()
    if not val:
        pytest.skip(f"set {name} to run external panel test")
    return Path(val)


DESIGN = Path(os.environ["ZEROP_DIAG_DESIGN"]) if os.environ.get("ZEROP_DIAG_DESIGN") else None
PANEL_ROOT = Path(os.environ["ZEROP_PANEL_ROOT"]) if os.environ.get("ZEROP_PANEL_ROOT") else None
AUDIT = Path(os.environ["ZEROP_CAS13_AUDIT"]) if os.environ.get("ZEROP_CAS13_AUDIT") else None
AFDB = Path(os.environ["ZEROP_AFDB_PREFIX"]) if os.environ.get("ZEROP_AFDB_PREFIX") else None
PANEL_DB = PANEL_ROOT / "v2_ca_reflect" / "scope_target_ca_reflect" if PANEL_ROOT else None
MODE_FLAGS = {
    "base": ("gaussian", "1bit", "top2", 32),
    "empirical": ("empirical", "1bit", "top2", 32),
    "empirical_top3_b64": ("empirical", "1bit", "top3", 64),
    "ternary_empirical": ("empirical", "ternary", "top2", 32),
    "ternary_empirical_top3_b64": ("empirical", "ternary", "top3", 64),
}
SCORE_MAGIC = b"DIAGSC1\0"


def checked(cmd, **kwargs):
    result = run(cmd, **kwargs)
    assert result.returncode == 0, f"{result.args}\n{result.stdout[-4000:]}\n{result.stderr[-8000:]}"
    return result


def write_ids(path, ids):
    path.write_text("".join(f"{name}\n" for name in ids))
    return path


def score_map(path):
    with path.open("rb") as f:
        magic, nq, nt = struct.unpack("<8sQQ", f.read(24))
    assert magic == SCORE_MAGIC and path.stat().st_size == 24 + 4 * nq * nt
    return np.memmap(path, mode="r", dtype="<f4", offset=24, shape=(nq, nt))


def flags(d, mode):
    null, query, reducer, band = MODE_FLAGS[mode]
    return ("--diag-d", d, "--diag-bits", 1, "--diag-null", null, "--diag-query-mode", query,
            "--diag-reducer", reducer, "--diag-top2-band", band)


def replay(query, target, out, d, mode, *extra, dump=None):
    receipt = Path(f"{out}.json")
    cmd = [runtime_gpu_bin(), "search", query, target, "none", "--stage1-only", "--out-bin", out,
           "--stage1-mode", "diag", "--topk", 5, "--timing-json", receipt]
    cmd += list(flags(d, mode) if mode is not None else ("--diag-d", d))
    cmd += extra
    if dump is not None:
        cmd += ["--diag-dump-scores", dump]
    start = time.monotonic()
    checked(cmd)
    wall = time.monotonic() - start
    timing = json.loads(receipt.read_text())
    timing.update(wall_s=wall, wall_ms_per_query=1000 * wall / timing["n_queries"],
                  command=[str(arg) for arg in cmd])
    receipt.write_text(json.dumps(timing, indent=2) + "\n")
    return timing


def test_invalid_v6_cli_without_cuda():
    # The existing static suite creates this binary even in a CPU-only session.
    if not GPU_BIN.exists() or GPU_BIN.stat().st_mtime < SRC.stat().st_mtime:
        from test_stage1_diag_gpu import compile_gpu

        compile_gpu(GPU_BIN, "sm_75")
    args = [GPU_BIN, "search", "q", "t", "out.tsv"]
    for flag, val in (("--diag-null", "other"), ("--diag-query-mode", "other"), ("--diag-reducer", "other")):
        r = run([*args, "--stage1-mode", "diag", flag, val])
        assert r.returncode == 1 and f"{flag} must be" in r.stderr
        r = run([*args, "--stage1-mode", "diag", flag])
        assert r.returncode == 1 and f"{flag} must be" in r.stderr
    for bits in (4, 8):
        for flag, val in (("--diag-null", "empirical"), ("--diag-query-mode", "ternary"),
                          ("--diag-query-mode", "1bit")):
            r = run([*args, "--stage1-mode", "diag", "--diag-bits", bits, flag, val])
            assert r.returncode == 1 and "requires --diag-bits 1" in r.stderr
    r = run([*args, "--diag-reducer", "top3"])
    assert r.returncode == 1 and "require --stage1-mode diag" in r.stderr


@pytest.mark.parametrize("arch", ["sm_75", "sm_90"])
def test_v6_registers(arch):
    from test_stage1_diag_gpu import compile_gpu

    BUILD.mkdir(parents=True, exist_ok=True)
    ptx = BUILD / f"diag_{arch.replace('_', '')}.ptx"
    compile_gpu(ptx, arch, True)
    result = checked([TC / "bin" / "ptxas", f"-arch={arch}", "-v", ptx, "-o",
                      BUILD / f"v6-{arch}.cubin"])
    records = {}
    for entry in re.split(r"ptxas info\s*: Compiling entry function ", result.stderr)[1:]:
        name = entry.split("'")[1]
        if not any(tag in name for tag in ("diag_v6_", "diag_null_histogram", "diag_empirical_lut",
                                           "diag_build_windows")):
            continue
        records[name] = [
            int(re.search(r"Used (\d+) registers", entry)[1]),
            int(re.search(r"(\d+) bytes spill stores", entry)[1]),
            int(re.search(r"(\d+) bytes spill loads", entry)[1]),
        ]
    assert any("diag_v6_group" in name for name in records)
    assert any("diag_v6_pair" in name for name in records)
    assert sum("diag_null_histogram" in name for name in records) == 6
    assert any("diag_empirical_lut" in name for name in records)
    (BUILD / f"v6-resources-{arch}.json").write_text(json.dumps(records, indent=2) + "\n")
    assert all(regs <= 128 and stores == loads == 0 for regs, stores, loads in records.values()), records


@pytest.mark.parametrize("d", [128, 256, 512])
def test_v6_diagidx1_roundtrip(d, tmp_path):
    require_gpu()
    from test_stage1_diag_gpu import create_db, make_entries

    # Odd window counts and a target beyond both grouped length limits.
    entries = make_entries(18, lengths=(1, 8, 9, 17, 65, 257, 4301, 380))
    db = create_db(tmp_path / "db", entries)
    names = [entry.name for entry in entries]
    query = write_ids(tmp_path / "query.txt", [names[i] for i in (0, 3, 5, 6, 7, 8)])
    nulls = write_ids(tmp_path / "nulls.txt", names[2::2] + names[3::2])
    original, saved = tmp_path / "original.diagidx", tmp_path / "saved.diagidx"
    checked([runtime_gpu_bin(), "build-diag-index", db, original, "--diag-d", d, "--diag-null-list", nulls])
    mode = "ternary_empirical_top3_b64"
    live, loaded = tmp_path / "live.bin", tmp_path / "loaded.bin"
    common = ("--diag-null-list", nulls, "--diag-rev", 1, "--batch-q", 3)
    replay(query, db, tmp_path / "live", d, mode, *common, "--diag-save-index", saved, dump=live)
    replay(query, db, tmp_path / "load", d, mode, *common, "--diag-load-index", original,
           "--max-block-bytes", 1 << 20, dump=loaded)
    assert original.read_bytes() == saved.read_bytes()
    assert original.read_bytes().startswith(b"DIAGIDX1")
    assert live.read_bytes() == loaded.read_bytes()
    assert np.isfinite(score_map(live)).all()
    omitted, explicit = tmp_path / "omitted.bin", tmp_path / "explicit.bin"
    replay(query, db, tmp_path / "omitted", d, None, *common, dump=omitted)
    replay(query, db, tmp_path / "explicit", d, "base", *common, dump=explicit)
    assert omitted.read_bytes() == explicit.read_bytes()


# Reuse Track 3's projection, integer Hamming and reducers. Replace its raw
# floating empirical weights with the fixed-point weights specified by Track 2.
REFERENCE_DRIVER = r"""
#define main track3_main
#include "t3_chaining.cpp"
#undef main

template<int D, bool Ternary>
void scores(Engine<D>& e, float* output) {
    const size_t nt = e.panel.targets.size();
    const auto& sample = e.null_codes[2];
    #pragma omp parallel for schedule(dynamic, 1)
    for (size_t row = 0; row < e.queries.size(); row++) {
        const auto& q = e.queries[row];
        const int nq = q.binary.size();
        std::vector<std::array<float, D+1>> weights(nq);
        for (int i = 0; i < nq; i++) {
            Histogram<D> hist{};
            e.template accumulate<Ternary>(q, i, 2, hist);
            uint64_t greater = 0;
            for (int h = 0; h <= D; h++) {
                double p = (greater + 0.5 * hist[h] + 0.5) / (sample.size() + 1.0);
                if (p >= 0.006209665325776135) break;
                double z = positive_normal_quantile(p);
                weights[i][h] = std::nearbyint((z - TAU) * 256) / 256;
                greater += hist[h];
            }
        }
        std::vector<Hit> hits;
        Reducers reducer;
        for (size_t target = 0; target < nt; target++) {
            const auto& t = e.panel.targets[target];
            if (!t.windows) continue;
            hits.clear();
            for (int i = 0; i < nq; i++)
                for (int j = 0; j < t.windows; j++) {
                    const int h = hamming<D, Ternary>(q.binary[i], e.target_codes[t.start+j], q.active[i]);
                    const float weight = weights[i][h];
                    if (weight) hits.push_back({i, j, QSTRIDE*(nq-1-i) + TSTRIDE*j, weight});
                }
            float reduced[METHODS]{};
            reducer.finish(hits, nq, t.windows, 0, 0, reduced);
            const size_t cell = (row * nt + target) * 4 + (Ternary ? 2 : 0);
            output[cell] = reduced[0];
            output[cell + 1] = reduced[6];
        }
    }
}

template<int D>
int reference(const char* spec, const char* path) {
    const auto projection = std::make_unique<Projection<D>>();
    Engine<D> engine(spec, *projection);
    std::vector<float> out(engine.queries.size() * engine.panel.targets.size() * 4);
    scores<D, false>(engine, out.data());
    scores<D, true>(engine, out.data());
    std::ofstream dest(path, std::ios::binary);
    dest.write(reinterpret_cast<const char*>(out.data()), out.size() * sizeof(float));
    return !dest;
}

int main(int argc, char** argv) {
    if (argc != 4) return 1;
    return std::string(argv[1]) == "256" ? reference<256>(argv[2], argv[3])
                                          : reference<512>(argv[2], argv[3]);
}
"""


@pytest.fixture(scope="session")
def ref_binary(tmp_path_factory):
    directory = _env_path("ZEROP_DIAG_DESIGN") / "fable_tests" / "t3_chaining"
    require_file(directory / "t3_chaining.cpp")
    tmp = tmp_path_factory.mktemp("diag_v6_ref")
    source, exe = tmp / "reference.cpp", tmp / "reference"
    source.write_text(REFERENCE_DRIVER)
    checked(["g++", "-O3", "-std=c++17", "-march=native", "-ffp-contract=off", "-fopenmp",
             "-I", directory, source, "-o", exe])
    return exe


def panel_inputs(panel):
    if panel == "cas13":
        audit = _env_path("ZEROP_CAS13_AUDIT")
        design = _env_path("ZEROP_DIAG_DESIGN")
        prefix = audit / "slice_db" / "afdb"
        qfile = design / "kenny_dali_cmp" / "queries.txt"
        manifest = audit / "runs" / "manifest.json"
        require_file(manifest)
        null_names = json.loads(manifest.read_text())["decoy_names"]
    else:
        panel_root = _env_path("ZEROP_PANEL_ROOT")
        prefix = panel_root / "v2_ca_reflect" / "scope_target_ca_reflect"
        qfile = panel_root / "speed_v4" / "dbs" / "scope_q250.txt"
        null_names = None
    require_file(Path(f"{prefix}.meta"))
    require_file(qfile)
    db = DB(prefix)
    alignable = [name for name, rec in zip(db.names, db.doms) if rec["flags"] & 1 and rec["L"]]
    if null_names is None:
        null_names = alignable
    alignable_set = set(alignable)
    query_names = [name for name in qfile.read_text().split() if name in alignable_set]
    assert len(query_names) == (26 if panel == "cas13" else 250)
    assert len(null_names) == (10000 if panel == "cas13" else 11202)
    return prefix, db, alignable, query_names, null_names


@pytest.mark.parametrize("panel", ["cas13", "scope"])
@pytest.mark.parametrize("d", [256, 512])
def test_empirical_panel_parity(d, panel, ref_binary, tmp_path):
    require_gpu()
    prefix, db, alignable, queries, nulls = panel_inputs(panel)
    ids = {name: i for i, name in enumerate(db.names)}
    null_set, eligible = set(nulls), set(alignable)
    qfile = write_ids(tmp_path / "q.txt", queries)
    null_file = write_ids(tmp_path / "null.txt", nulls)
    spec = tmp_path / "spec.txt"
    spec.write_text(
        f'{json.dumps(str(prefix))} "" "parity" {db.n} {len(queries)}\n'
        + "".join(f'{rec["res_off"]} {rec["L"] if name in eligible else 0} '
                   f'{2 if name in null_set else 0}\n' for name, rec in zip(db.names, db.doms))
        + "".join(f"{ids[name]}\n" for name in queries)
    )
    expected_file = tmp_path / "reference.f32"
    checked([ref_binary, d, spec, expected_file],
            env={**os.environ, "OMP_NUM_THREADS": os.environ.get("ZEROP_DIAG_REF_THREADS", "8")})
    expected = np.memmap(expected_file, mode="r", dtype="<f4", shape=(len(queries), db.n, 4))
    mask = np.array([name in eligible for name in db.names])
    errors = {}
    for j, mode in enumerate(list(MODE_FLAGS)[1:]):
        out = tmp_path / mode
        dump = out.with_suffix(".bin")
        timing = replay(qfile, prefix, out, d, mode, "--diag-null-list", null_file, dump=dump)
        assert timing["n_queries"] == len(queries)
        assert timing["diag_null_n_targets"] == len(nulls)
        errors[mode] = float(np.max(np.abs(score_map(dump)[:, mask] - expected[:, mask, j])))
        print(f"{panel} d={d} {mode} max abs delta = {errors[mode]:.9g}")
    (tmp_path / "parity.json").write_text(json.dumps(errors, indent=2) + "\n")
    assert max(errors.values()) <= 1e-3, errors


def test_existing_afdb_diagidx1(tmp_path):
    require_gpu()
    afdb = _env_path("ZEROP_AFDB_PREFIX")
    design = _env_path("ZEROP_DIAG_DESIGN")
    index = Path(f"{afdb}.diag_d256_b1.diagidx")
    queries = design / "afdb2m_probe" / "probe_q.txt"
    require_file(Path(f"{afdb}.meta"))
    require_file(index)
    require_file(queries)
    timing = replay(queries, afdb, tmp_path / "afdb", 256, "ternary_empirical_top3_b64",
                    "--diag-load-index", index, "--low-host-ram")
    assert timing["diag_index_file_bytes"] == index.stat().st_size
    assert timing["n_queries"] == len(queries.read_text().split())
    assert timing["diag_target_windows"] > 0 and timing["total_pairs"] > 0


def publish_scope_scores(source, dest, mask):
    scores = score_map(source)
    assert scores.shape == (11202, len(mask)) and int(mask.sum()) == 11202
    pending = dest.with_suffix(".tmp")
    with pending.open("wb") as f:
        f.write(struct.pack("<8sQQ", SCORE_MAGIC, 11202, 11202))
        for start in range(0, 11202, 256):
            scores[start:start + 256, mask].tofile(f)
    pending.replace(dest)


def test_scope2080ti_latency_and_full_scores(tmp_path):
    output = os.environ.get("ZEROP_DIAG_V6_EVAL")
    if not output:
        pytest.skip("set ZEROP_DIAG_V6_EVAL to run the RTX 2080 Ti benchmark and publish scores")
    require_gpu()
    prefix, db, alignable, queries, _ = panel_inputs("scope")
    outdir = Path(output)
    outdir.mkdir(parents=True, exist_ok=True)
    full = prefix.with_name("all_ids_scope.txt")
    require_file(full)
    aligned = set(alignable)
    ordered = [name for name in full.read_text().split() if name in aligned]
    assert set(ordered) == aligned and len(ordered) == 11202
    write_ids(outdir / "scope_query_ids.txt", ordered)
    write_ids(outdir / "scope_target_ids.txt", alignable)
    sample_sizes = {"q250": write_ids(tmp_path / "q250.txt", queries),
                    "full": write_ids(tmp_path / "full.txt", ordered)}
    mask = np.array([name in aligned for name in db.names])
    for d in (512, 256):
        for size, query_path in sample_sizes.items():
            for mode in MODE_FLAGS:
                name = f"scope_{size}_d{d}_{mode}"
                timing = replay(query_path, prefix, outdir / name, d, mode)
                assert "RTX 2080 Ti" in timing["gpu_name"], timing["gpu_name"]
                assert timing["n_queries"] == (250 if size == "q250" else 11202)
                print(f"{name:52s} {timing['wall_ms_per_query']:.3f} ms/query  {timing['wall_s']:.3f} s")
                if size == "full" and mode in ("empirical", "ternary_empirical_top3_b64"):
                    dump = tmp_path / f"{name}.raw"
                    replay(query_path, prefix, tmp_path / name, d, mode, dump=dump)
                    publish_scope_scores(dump, outdir / f"scope_d{d}_{mode}.bin", mask)
                    dump.unlink()
