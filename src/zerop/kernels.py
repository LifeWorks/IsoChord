"""Locating and running the C++ kernels."""
from __future__ import annotations

import functools
import os
import shutil
import subprocess
from pathlib import Path

KERNELS = ("sw_fast_0p_mmap", "sw_fast_0p", "sw_gotoh_t548_aln", "sw_gotoh_mm_aln",
           "sw_gotoh_iter2", "cplx_lddt_rescore")


class KernelNotFound(FileNotFoundError):
    pass


def _candidates():
    env = os.environ.get("ZEROP_BIN")
    if env:
        yield Path(env)
    here = Path(__file__).resolve()
    # editable / source-tree install: <repo>/src/zerop/kernels.py -> <repo>/bin
    yield here.parents[2] / "bin"
    yield here.parent / "bin"


def find_kernel(name: str) -> Path:
    """Path to kernel ``name``: $ZEROP_BIN, then <repo>/bin, then PATH."""
    for d in _candidates():
        p = d / name
        if p.is_file() and os.access(p, os.X_OK):
            return p
    w = shutil.which(name)
    if w:
        return Path(w)
    raise KernelNotFound(
        f"{name} not found. Build the kernels (cmake -S . -B build && cmake --build build) "
        f"or set ZEROP_BIN to the directory that holds them.")


def run(name: str, args, *, capture=True, check=True, **kw):
    cmd = [str(find_kernel(name))] + [str(a) for a in args]
    return subprocess.run(cmd, capture_output=capture, text=True, check=check, **kw)


_SW_KERNELS = ("sw_fast_0p_mmap", "sw_fast_0p", "sw_gotoh_t548_aln", "sw_gotoh_mm_aln", "sw_gotoh_iter2")


@functools.lru_cache(maxsize=64)
def _probe_tmalign(exe_str: str, mtime_ns: int, size: int, name: str) -> bool:
    r = subprocess.run([exe_str, "--has-tmalign"], capture_output=True, text=True)
    out = (r.stdout or "").strip()
    if r.returncode == 0 and out in ("0", "1"):
        return out == "1"
    # Legacy fallback for older binaries lacking --has-tmalign
    if name == "sw_fast_0p_mmap":
        cmd = [exe_str, "search", "/nonexistent", "/nonexistent", "/dev/null", "--rev", "--rescore3d"]
    else:
        cmd = [exe_str, "/nonexistent", "/nonexistent", "/nonexistent", "55", "--rev", "--rescore3d"]
    r2 = subprocess.run(cmd, capture_output=True, text=True)
    err = r2.stderr or ""
    if "built without it" in err:
        return False
    if "Cannot open" in err or "cannot open" in err or r2.returncode == 0:
        return True
    raise RuntimeError(f"could not determine TM-align support for {exe_str}: rc={r2.returncode}, stderr={err!r}")


@functools.lru_cache(maxsize=64)
def _probe_rescore3d(exe_str: str, mtime_ns: int, size: int, name: str) -> bool:
    r = subprocess.run([exe_str, "--has-rescore3d"], capture_output=True, text=True)
    out = (r.stdout or "").strip()
    if r.returncode == 0 and out in ("0", "1"):
        return out == "1"
    # Older binaries without the probe: --rescore3d needed TM-align.
    return _probe_tmalign(exe_str, mtime_ns, size, name)


@functools.lru_cache(maxsize=64)
def _probe_vnni256(exe_str: str, mtime_ns: int, size: int) -> bool:
    r = subprocess.run([exe_str, "--has-vnni256"], capture_output=True, text=True)
    out = (r.stdout or "").strip()
    return r.returncode == 0 and out == "1"


def has_vnni256(name: str = "sw_fast_0p_mmap") -> bool:
    """True if this host can run the kernel's runtime-dispatched VNNI-256 path.

    Other kernels, and older sw_fast_0p_mmap binaries without the probe, return False.
    """
    if name != "sw_fast_0p_mmap":
        return False
    try:
        exe = find_kernel(name).resolve()
    except KernelNotFound:
        return False
    st = exe.stat()
    return _probe_vnni256(str(exe), st.st_mtime_ns, st.st_size)


def has_tmalign(name: str = "sw_fast_0p_mmap") -> bool:
    """True if the kernel was built with Foldseek TM-align (accepts --rescore3d-legacy).

    This is only needed for the paper-v1 legacy 3D score; see :func:`has_rescore3d`.
    """
    if name == "cplx_lddt_rescore":
        return False
    if name not in _SW_KERNELS:
        raise ValueError(f"unknown kernel {name!r}")
    exe = find_kernel(name).resolve()
    st = exe.stat()
    return _probe_tmalign(str(exe), st.st_mtime_ns, st.st_size, name)


def has_rescore3d(name: str = "sw_fast_0p_mmap") -> bool:
    """True if the kernel accepts --rescore3d.

    Current kernels always do: the default 3D score sw * sqrt(TM_ms * lrLDDT) is pure MIT
    and needs no TM-align. Older binaries without the ``--has-rescore3d`` probe fall back to
    :func:`has_tmalign`.
    """
    if name == "cplx_lddt_rescore":
        return False
    if name not in _SW_KERNELS:
        raise ValueError(f"unknown kernel {name!r}")
    exe = find_kernel(name).resolve()
    st = exe.stat()
    return _probe_rescore3d(str(exe), st.st_mtime_ns, st.st_size, name)
