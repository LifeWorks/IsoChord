"""Gates for the persistent `sw_fast_0p_gpu serve` daemon.

Every SEARCH answered by the daemon must produce a hits TSV that is
byte-identical to a standalone `sw_fast_0p_gpu search` with the same flags,
for rescore3d on and off, single queries and 2-query batches, and again after
DETACH / REOPEN. After DETACH the daemon must hold no target DB descriptors
or mappings, and its thread count must return to the READY count.

Environment:
  ZEROP_SERVE_BIN_DIR directory with sw_fast_0p_gpu and sw_fast_0p_mmap (default <repo>/bin)
  ZEROP_SERVE_RECEIPTS where the AFDB-2M JSON receipt goes (default <repo>/build_daemon)
  ZEROP_SERVE_GPU     CUDA device index (default 0)
  ZEROP_SERVE_AFDB=1  also run the AFDB-2M gate (needs about 7 GB free VRAM)
  ZEROP_SERVE_BASELINE_BIN  optional older sw_fast_0p_gpu; its `search` output must match too
"""
from __future__ import annotations

import json
import os
import select
import shutil
import subprocess
import time
from datetime import date
from pathlib import Path

import numpy as np
import pytest

def _cuda_toolchain() -> Path:
    """CUDA toolkit root: $ZEROP_CUDA_TOOLCHAIN, $CUDA_HOME, $CUDA_PATH, nvcc on PATH, /usr/local/cuda."""
    for var in ("ZEROP_CUDA_TOOLCHAIN", "CUDA_HOME", "CUDA_PATH"):
        if os.environ.get(var):
            return Path(os.environ[var])
    nvcc = shutil.which("nvcc")
    return Path(nvcc).resolve().parents[1] if nvcc else Path("/usr/local/cuda")


ROOT = Path(__file__).resolve().parents[1]
# CMake puts executables in <repo>/bin unless CMAKE_RUNTIME_OUTPUT_DIRECTORY is set.
BUILD = Path(os.environ.get("ZEROP_SERVE_BIN_DIR", ROOT / "bin")).resolve()
RECEIPTS = Path(os.environ.get("ZEROP_SERVE_RECEIPTS", ROOT / "build_daemon")).resolve()
GPU_BIN = BUILD / "sw_fast_0p_gpu"
MMAP_BIN = BUILD / "sw_fast_0p_mmap"
GPU = os.environ.get("ZEROP_SERVE_GPU", "0")
BASELINE_BIN = os.environ.get("ZEROP_SERVE_BASELINE_BIN", "")
DATA = ROOT / "tests" / "data"
# The CMake build has no rpath to a non-default CUDA toolkit; add its libraries to LD_LIBRARY_PATH.
CUDA_LIB = _cuda_toolchain() / "targets" / "x86_64-linux" / "lib"
ENV = dict(os.environ)
if CUDA_LIB.is_dir():
    ENV["LD_LIBRARY_PATH"] = os.pathsep.join(x for x in (str(CUDA_LIB), ENV.get("LD_LIBRARY_PATH", "")) if x)
AFDB_DIR = Path(os.environ["AFDB_DIR"]) if os.environ.get("AFDB_DIR") else None
AFDB_DB = AFDB_DIR / "afdb_cluster_2m_0p_careflect" if AFDB_DIR else None
AFDB_IDX = AFDB_DIR / "afdb_cluster_2m_0p_careflect.diag_d256_b1.diagidx" if AFDB_DIR else None

DIAG_BUILD_FLAGS = ["--diag-d", "256", "--diag-bits", "1", "--diag-w", "8", "--diag-tstride", "3",
                    "--diag-seed", "20261204", "--diag-null-n", "10000"]
DIAG_FLAGS = ["--stage1-mode", "diag", "--diag-d", "256", "--diag-bits", "1", "--diag-w", "8",
              "--diag-qstride", "2", "--diag-tstride", "3", "--diag-seed", "20261204",
              "--diag-null-n", "10000", "--diag-top2-band", "32"]
SW_FLAGS = ["--cos-scale", "55", "--cos-shift", "-20", "--gap-open", "21", "--gap-extend", "2.1",
            "--csls", "0", "--aa-weight", "1.4", "--prec", "int8", "--rev", "--comp-bias"]


def run(cmd, **kw):
    return subprocess.run([str(x) for x in cmd], text=True, capture_output=True, env=ENV, **kw)


def require_binaries():
    for b in (GPU_BIN, MMAP_BIN):
        if not b.exists():
            pytest.skip(f"missing {b}; build with cmake --build build_daemon --target sw_fast_0p_gpu sw_fast_0p_mmap")
    probe = run(["nvidia-smi", "-i", GPU, "--query-gpu=name", "--format=csv,noheader"])
    if probe.returncode != 0:
        pytest.skip(f"CUDA device {GPU} unavailable: {probe.stderr.strip()}")


def build_db(prefix: Path, chains: list[tuple[str, object]]):
    """createdb from (name, ChainInput) pairs, without tier0 (diag mode needs none)."""
    from zerop import features as F
    from zerop import io as zio

    entries = [zio.Entry(name=n, ca=ch.bb[:, 1].astype(np.float32), seq=ch.seq,
                         feat=F.featurize(ch.bb, ch.seg), seg=ch.seg, vec=None) for n, ch in chains]
    paths = zio.write_set(prefix.with_name(prefix.name + "_raw"), entries, require_tier0=False)
    r = run([MMAP_BIN, "createdb", paths["coords"], paths["feat"], "none", prefix, "--no-tier0"])
    assert r.returncode == 0, r.stderr[-2000:]
    return prefix


def load_chain(path: Path, name: str):
    from webapp.engine import parse_chain_text

    return parse_chain_text(path.read_text(), path.name, None, name)


def sub_chain(ch, start: int, end: int):
    from webapp.engine import ChainInput

    return ChainInput(name=ch.name, bb=ch.bb[start:end], seq=ch.seq[start:end], seg=ch.seg[start:end],
                      pdb=ch.pdb, labels=ch.labels[start:end])


class Daemon:
    def __init__(self, args: list, log: Path, timeout: float = 900.0):
        self.log = log
        self.t0 = time.monotonic()
        self.errf = open(log, "w")
        self.p = subprocess.Popen([str(GPU_BIN), "serve", *map(str, args)], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=self.errf, text=True, bufsize=1, env=ENV)
        line = self._readline(timeout)
        self.startup_s = time.monotonic() - self.t0
        assert line == "READY", f"expected READY, got {line!r}; stderr:\n{log.read_text()[-3000:]}"

    def _readline(self, timeout: float) -> str:
        ready, _, _ = select.select([self.p.stdout], [], [], timeout)
        if not ready:
            raise TimeoutError(f"daemon reply timed out; stderr:\n{self.log.read_text()[-3000:]}")
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError(f"daemon exited rc={self.p.wait()}; stderr:\n{self.log.read_text()[-3000:]}")
        return line.rstrip("\n")

    def cmd(self, *fields, timeout: float = 600.0) -> str:
        self.p.stdin.write("\t".join(map(str, fields)) + "\n")
        self.p.stdin.flush()
        return self._readline(timeout)

    def search(self, qdb, hits, timing, topk, max_out, r3, timeout: float = 600.0):
        t0 = time.monotonic()
        reply = self.cmd("SEARCH", qdb, hits, timing, topk, max_out, int(r3), timeout=timeout)
        return reply, (time.monotonic() - t0) * 1000.0

    def status_value(self, key: str) -> int:
        for line in Path(f"/proc/{self.p.pid}/status").read_text().splitlines():
            if line.startswith(key + ":"):
                return int(line.split()[1])
        return -1

    def open_fds_matching(self, prefix: str) -> list[str]:
        """Open descriptors whose target path starts with prefix."""
        out = []
        for fd in os.listdir(f"/proc/{self.p.pid}/fd"):
            try:
                target = os.readlink(f"/proc/{self.p.pid}/fd/{fd}")
            except OSError:
                continue
            if target.startswith(prefix):
                out.append(target)
        return out

    def maps_matching(self, prefix: str) -> list[str]:
        return [ln for ln in Path(f"/proc/{self.p.pid}/maps").read_text().splitlines()
                if ln.split(maxsplit=5)[-1].startswith(prefix)]

    def close(self):
        if self.p.poll() is None:
            try:
                assert self.cmd("QUIT", timeout=60) == "OK"
                assert self.p.wait(timeout=120) == 0
            finally:
                if self.p.poll() is None:
                    self.p.kill()
        self.errf.close()


def standalone(tdb, idx, qdb, out: Path, timing: Path, topk, max_out, r3, batch_q, extra=(), binary=GPU_BIN):
    cmd = [binary, "search", qdb, tdb, out, *DIAG_FLAGS, "--diag-load-index", idx, *extra, *SW_FLAGS,
           "--topk", topk, "--max-out", max_out, "--no-exclude-self", "--gpu", GPU, "--batch-q", batch_q,
           "--low-host-ram", "--timing-json", timing]
    if r3:
        cmd.append("--rescore3d")
    t0 = time.monotonic()
    r = run(cmd, timeout=1800)
    assert r.returncode == 0, r.stderr[-3000:]
    return (time.monotonic() - t0) * 1000.0


def serve_args(tdb, idx, batch_q, extra=()):
    return [tdb, *DIAG_FLAGS, "--diag-load-index", idx, *extra, *SW_FLAGS,
            "--no-exclude-self", "--gpu", GPU, "--batch-q", batch_q, "--low-host-ram"]


def assert_same(a: Path, b: Path):
    da, db = a.read_bytes(), b.read_bytes()
    assert da, f"{a} is empty"
    assert da == db, f"{a} and {b} differ ({len(da)} vs {len(db)} bytes)"


def run_parity_suite(tdb: Path, idx: Path, queries: dict[str, Path], work: Path, topk: int, max_out: int,
                     extra=(), batch_q: int = 2, timeout: float = 600.0) -> dict:
    """Standalone vs daemon for every (query set, rescore3d) case, then DETACH / REOPEN."""
    work.mkdir(parents=True, exist_ok=True)
    cases = [(name, r3) for name in queries for r3 in (1, 0)]
    ref, ref_ms = {}, {}
    for name, r3 in cases:
        ref[name, r3] = work / f"ref_{name}_r{r3}.tsv"
        ref_ms[name, r3] = standalone(tdb, idx, queries[name], ref[name, r3], work / f"ref_{name}_r{r3}.json",
                                      topk, max_out, r3, batch_q, extra)
        if BASELINE_BIN:
            base = work / f"base_{name}_r{r3}.tsv"
            standalone(tdb, idx, queries[name], base, work / f"base_{name}_r{r3}.json", topk, max_out, r3,
                       batch_q, extra, binary=BASELINE_BIN)
            assert_same(base, ref[name, r3])

    d = Daemon(serve_args(tdb, idx, batch_q, extra), work / "serve.stderr.log", timeout=timeout)
    rec = {"startup_s": d.startup_s, "rss_after_ready_kb": d.status_value("VmRSS"),
           "hwm_after_ready_kb": d.status_value("VmHWM"), "threads_after_ready": d.status_value("Threads"),
           "standalone_ms": {}, "serve_ms": {}}
    try:
        # Empty lines get no reply, so the next reply belongs to PING.
        d.p.stdin.write("\n\n")
        assert d.cmd("PING") == "PONG"
        assert d.cmd("BOGUS").startswith("ERR\tunknown command")
        assert d.cmd("SEARCH", "only-two-fields").startswith("ERR\t")
        bad = d.cmd("SEARCH", work / "no_such_qdb", work / "x.tsv", "-", topk, max_out, 1)
        assert bad.startswith("ERR\t") and "\n" not in bad
        assert d.cmd("PING") == "PONG"
        # Index file is closed and unmapped once READY.
        idx_path = str(idx.resolve())
        assert d.maps_matching(idx_path) == [] and d.open_fds_matching(idx_path) == []

        rounds = []
        for rnd in range(2):  # second round: warm, and exercises cached group plans
            for name, r3 in cases:
                out = work / f"serve{rnd}_{name}_r{r3}.tsv"
                tj = work / f"serve{rnd}_{name}_r{r3}.json"
                reply, ms = d.search(queries[name], out, tj, topk, max_out, r3, timeout=timeout)
                assert reply == "OK", reply
                assert_same(ref[name, r3], out)
                timing = json.loads(tj.read_text())
                for key in ("stage1_ms_per_query", "stage2_ms_per_query", "internal_ms_per_query", "total_s"):
                    assert key in timing, key
                assert timing["rescore3d"] is bool(r3) and timing["serve"] is True
                rounds.append({"round": rnd, "case": f"{name}_r{r3}", "wall_ms": ms})
        rec["serve_ms"] = rounds
        rec["standalone_ms"] = {f"{n}_r{r}": v for (n, r), v in ref_ms.items()}
        # "-" skips the timing JSON.
        name0 = next(iter(queries))
        out = work / "serve_notiming.tsv"
        assert d.search(queries[name0], out, "-", topk, max_out, 0)[0] == "OK"
        assert_same(ref[name0, 0], out)

        # Target DB files are <prefix>.meta, .feat_u8, .rscale_f32, .aa, .ca/.ca_d16.
        db_files = str(tdb.resolve()) + "."
        rec["fds_before_detach"] = d.open_fds_matching(db_files)
        assert rec["fds_before_detach"], "expected open target DB descriptors before DETACH"
        t0 = time.monotonic()
        assert d.cmd("DETACH") == "OK"
        rec["detach_ms"] = (time.monotonic() - t0) * 1000.0
        assert d.cmd("DETACH") == "OK"  # idempotent
        rec["fds_after_detach"] = d.open_fds_matching(db_files)
        rec["maps_after_detach"] = d.maps_matching(db_files)
        rec["threads_after_detach"] = d.status_value("Threads")
        assert rec["fds_after_detach"] == [], rec["fds_after_detach"]
        assert rec["maps_after_detach"] == [], rec["maps_after_detach"]
        assert rec["threads_after_detach"] == rec["threads_after_ready"] > 0, rec
        rec["rss_detached_kb"] = d.status_value("VmRSS")
        reply, _ = d.search(queries[name0], work / "detached.tsv", "-", topk, max_out, 1)
        assert reply == "ERR\tDB is detached; send REOPEN first"
        assert d.cmd("PING") == "PONG"
        t0 = time.monotonic()
        assert d.cmd("REOPEN") == "OK"
        rec["reopen_ms"] = (time.monotonic() - t0) * 1000.0
        assert d.cmd("REOPEN") == "OK"  # idempotent
        for name, r3 in cases:
            out = work / f"reopen_{name}_r{r3}.tsv"
            reply, ms = d.search(queries[name], out, work / f"reopen_{name}_r{r3}.json", topk, max_out, r3,
                                 timeout=timeout)
            assert reply == "OK", reply
            assert_same(ref[name, r3], out)
            rec.setdefault("reopen_search_ms", {})[f"{name}_r{r3}"] = ms
        rec["rss_end_kb"] = d.status_value("VmRSS")
        rec["hwm_end_kb"] = d.status_value("VmHWM")
        rec["parity_cases"] = len(cases) * 3 + 1
        rec["parity_diffs"] = 0
    finally:
        d.close()
    return rec


@pytest.fixture(scope="module")
def small_db(tmp_path_factory):
    require_binaries()
    work = tmp_path_factory.mktemp("serve_small")
    ents = sorted(DATA.glob("*.ent"))
    assert len(ents) >= 3
    chains = [(p.stem, load_chain(p, p.stem)) for p in ents]
    targets = list(chains)
    # Fragments give the tiny DB a few dozen domains of mixed lengths.
    for name, ch in chains:
        L = len(ch.seq)
        for k, (a, b) in enumerate([(0, L // 2), (L // 4, 3 * L // 4), (L // 3, L)]):
            if b - a >= 20:
                targets.append((f"{name}_f{k}", sub_chain(ch, a, b)))
    # Ensure the 3D gather reaches the parallel path even if unrelated hits score zero.
    targets.extend((f"q1_copy{k}", chains[0][1]) for k in range(16))
    tdb = build_db(work / "tdb", targets)
    # A large jump in the first target exercises the compressed jump table.
    coords = np.memmap(f"{tdb}.ca", dtype="<f4", mode="r+")
    coords[1] += 100
    coords.flush()
    del coords
    idx = work / "tdb.diag_d256_b1.diagidx"
    r = run([GPU_BIN, "build-diag-index", tdb, idx, *DIAG_BUILD_FLAGS, "--gpu", GPU], timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    q1 = build_db(work / "q1", [("q_" + chains[0][0], chains[0][1])])
    q2 = build_db(work / "q2", [("q_" + chains[2][0], chains[2][1])])
    q12 = build_db(work / "q12", [("q_" + chains[0][0], chains[0][1]), ("q_" + chains[2][0], chains[2][1])])
    return work, tdb, idx, {"q1": q1, "q2": q2, "q12": q12}


@pytest.fixture(scope="module", params=("ca", "ca_d16"))
def small_db_layout(request, small_db):
    work, tdb, idx, queries = small_db
    work = work / request.param
    work.mkdir()
    if request.param == "ca_d16":
        compressed = work / "tdb"
        for suffix in (".meta", ".feat_u8", ".rscale_f32", ".aa"):
            os.link(f"{tdb}{suffix}", f"{compressed}{suffix}")
        r = run([MMAP_BIN, "compressca", tdb, f"{compressed}.ca_d16", "--verify"], timeout=60)
        assert r.returncode == 0, r.stderr[-3000:]
        tdb = compressed
    return work, tdb, idx, queries


def test_serve_cli_requires_resident_diag_index(tmp_path):
    if not GPU_BIN.exists():
        pytest.skip(f"missing {GPU_BIN}")
    r = run([GPU_BIN, "serve", tmp_path / "tdb", "--gpu", GPU])
    assert r.returncode != 0 and "requires --stage1-mode diag --diag-load-index" in r.stderr
    assert r.stdout == ""


def test_serve_small_db_parity_and_detach(small_db_layout):
    work, tdb, idx, queries = small_db_layout
    rec = run_parity_suite(tdb, idx, queries, work / "suite", topk=50, max_out=20)
    assert rec["fds_after_detach"] == []
    print(json.dumps({k: v for k, v in rec.items() if k != "serve_ms"}, indent=1))


def test_streaming_gather_thread_parity(small_db_layout, tmp_path, monkeypatch):
    _, tdb, idx, queries = small_db_layout
    # Force the nonresident Stage-2 and 3D gather paths on the mini DB.
    extra = ("--max-block-bytes", 16 << 20)
    for threads in (1, 32):
        monkeypatch.setitem(ENV, "ZEROP_GATHER_IO_THREADS", str(threads))
        timing = tmp_path / f"threads{threads}.json"
        standalone(tdb, idx, queries["q12"], tmp_path / f"threads{threads}.tsv", timing,
                   50, 50, True, 2, extra)
        timings = json.loads(timing.read_text())
        assert timings["residency_mode"] == "streaming"
        assert timings["stage2_gather_chunks"] > 0
        assert timings["pairs3d"] >= 16
    assert_same(tmp_path / "threads1.tsv", tmp_path / "threads32.tsv")
    if BASELINE_BIN:
        baseline = tmp_path / "baseline.tsv"
        standalone(tdb, idx, queries["q12"], baseline, tmp_path / "baseline.json",
                   50, 50, True, 2, extra, binary=BASELINE_BIN)
        assert_same(baseline, tmp_path / "threads32.tsv")


def test_serve_small_db_trust_sidecars(small_db):
    work, tdb, idx, queries = small_db
    rec = run_parity_suite(tdb, idx, {"q12": queries["q12"]}, work / "suite_trust", topk=1000, max_out=1000,
                           extra=("--diag-trust-sidecars",))
    assert rec["parity_diffs"] == 0


def test_serve_weighted_compact_v2_detach(small_db, tmp_path):
    _, tdb, _, queries = small_db
    compact = tmp_path / "compact"
    for suffix in (".meta", ".aa", ".ca"):
        os.link(f"{tdb}{suffix}", f"{compact}{suffix}")
    residues = Path(f"{compact}.aa").stat().st_size
    seg = np.ones(residues, dtype="<i4")
    seg[5:] = 2
    seg.tofile(f"{compact}.seg_i32")
    np.full(residues, 190, dtype=np.uint8).tofile(f"{compact}.conf_u8")
    compressed = run([MMAP_BIN, "compressca", compact, "--verify"], timeout=60)
    assert compressed.returncode == 0, compressed.stderr
    assert Path(f"{compact}.ca_d16").read_bytes()[:12] == b"0PCAD16\x00\x02\x00\x00\x00"
    Path(f"{compact}.ca").unlink()
    Path(f"{compact}.seg_i32").unlink()

    idx = tmp_path / "weighted.diagidx"
    built = run([GPU_BIN, "build-diag-index", compact, idx, *DIAG_BUILD_FLAGS, "--gpu", GPU, "--conf-weight"],
                timeout=600)
    assert built.returncode == 0, built.stderr
    assert idx.read_bytes()[:12] == b"DIAGIDX2\x03\x00\x00\x00"

    query = tmp_path / "query"
    for suffix in (".meta", ".aa", ".ca", ".feat_u8", ".rscale_f32"):
        os.link(f"{queries['q1']}{suffix}", f"{query}{suffix}")
    np.full(Path(f"{query}.aa").stat().st_size, 210, dtype=np.uint8).tofile(f"{query}.conf_u8")
    flags = ("--conf-weight", "--diag-trust-sidecars")
    reference = tmp_path / "reference.tsv"
    standalone(compact, idx, query, reference, tmp_path / "reference.json", 50, 50, False, 2, flags)
    daemon = Daemon(serve_args(compact, idx, 2, flags), tmp_path / "daemon.log")
    out, timing = tmp_path / "daemon.tsv", tmp_path / "timing.json"
    try:
        reply, _ = daemon.search(query, out, timing, 50, 50, True)
        assert reply.startswith("ERR\trescore3d=1 does not support non-unit --conf-weight")
        assert daemon.search(query, out, timing, 50, 50, False)[0] == "OK"
        assert_same(reference, out)
        assert daemon.cmd("DETACH") == "OK"
        assert daemon.cmd("REOPEN") == "OK"
        assert daemon.search(query, out, timing, 50, 50, False)[0] == "OK"
        assert_same(reference, out)
        info = json.loads(timing.read_text())
        assert info["conf_weight"] and info["feat55_device"]
    finally:
        daemon.close()


@pytest.mark.parametrize("change", ["inplace", "rename"])
def test_serve_reopen_rejects_same_size_db_replacement(small_db, tmp_path, change):
    # REOPEN must not silently pair the GPU-resident index with different DB contents of the same size.
    _, src_tdb, _, queries = small_db
    tdb = tmp_path / "tdb"
    for suffix in (".meta", ".feat_u8", ".rscale_f32", ".aa", ".ca"):
        shutil.copy2(f"{src_tdb}{suffix}", f"{tdb}{suffix}")
    idx = tmp_path / "tdb.diagidx"
    r = run([GPU_BIN, "build-diag-index", tdb, idx, *DIAG_BUILD_FLAGS, "--gpu", GPU], timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    daemon = Daemon(serve_args(tdb, idx, 2), tmp_path / "daemon.log")
    out = tmp_path / "hits.tsv"
    try:
        assert daemon.search(queries["q1"], out, "-", 50, 20, 0)[0] == "OK"
        # Unchanged files: DETACH/REOPEN still works.
        assert daemon.cmd("DETACH") == "OK" and daemon.cmd("REOPEN") == "OK"
        assert daemon.search(queries["q1"], out, "-", 50, 20, 0)[0] == "OK"
        assert daemon.cmd("DETACH") == "OK"
        aa = bytearray(Path(f"{tdb}.aa").read_bytes())
        aa[0] = (aa[0] + 1) % 20
        time.sleep(0.01)  # a distinct mtime even on coarse-timestamp filesystems
        if change == "inplace":
            with open(f"{tdb}.aa", "r+b") as fh:
                fh.write(aa)
        else:
            Path(f"{tdb}.aa.new").write_bytes(aa)
            os.replace(f"{tdb}.aa.new", f"{tdb}.aa")
        assert Path(f"{tdb}.aa").stat().st_size == len(aa)
        reply = daemon.cmd("REOPEN")
        assert reply.startswith("ERR") and "modified or replaced since startup" in reply, reply
        assert daemon.cmd("PING") == "PONG"
        reply, _ = daemon.search(queries["q1"], out, "-", 50, 20, 0)
        assert reply.startswith("ERR"), reply
    finally:
        daemon.close()


@pytest.mark.skipif(os.environ.get("ZEROP_SERVE_AFDB") != "1", reason="set ZEROP_SERVE_AFDB=1 for the AFDB-2M gate")
def test_serve_afdb2m_parity_detach_and_latency(tmp_path):
    require_binaries()
    if AFDB_DIR is None or not (AFDB_DB.with_suffix(".meta").exists() and AFDB_IDX.exists()):
        pytest.skip(f"AFDB-2M DB or index absent under {AFDB_DIR}")
    work = tmp_path
    a = load_chain(DATA / "d1abaa_.ent", "q_d1abaa_")
    b = load_chain(DATA / "d1cpza_.ent", "q_d1cpza_")
    queries = {
        "d1abaa": build_db(work / "q_d1abaa", [("q_d1abaa_", a)]),
        "d1cpza": build_db(work / "q_d1cpza", [("q_d1cpza_", b)]),
        "pair": build_db(work / "q_pair", [("q_d1abaa_", a), ("q_d1cpza_", b)]),
        # Short enough to need a different Stage-1 group plan than start-up.
        "short60": build_db(work / "q_short60", [("q_d1abaa_1_60", sub_chain(a, 0, 60))]),
    }
    # A query list naming an AFDB domain is searched from the target DB itself.
    names = work / "afdb_names.txt"
    names.write_text("A0A7C5SD50\n")
    queries["A0A7C5SD50"] = names
    rec = run_parity_suite(AFDB_DB, AFDB_IDX, queries, work / "suite", topk=1000, max_out=201,
                           extra=("--diag-trust-sidecars",), timeout=1800)
    sha = run(["git", "-C", ROOT, "rev-parse", "--short=8", "HEAD"]).stdout.strip() or "nogit000"
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    receipt = RECEIPTS / f"serve_daemon_afdb2m_{date.today():%Y%m%d}_{sha}.json"
    rec.update(gpu=GPU, db=str(AFDB_DB), index=str(AFDB_IDX),
               group_plan_builds=(work / "suite" / "serve.stderr.log").read_text().count("packed target groups"))
    receipt.write_text(json.dumps(rec, indent=1))
    print(f"receipt: {receipt}")
    print(json.dumps(rec, indent=1))
    assert rec["fds_after_detach"] == []
