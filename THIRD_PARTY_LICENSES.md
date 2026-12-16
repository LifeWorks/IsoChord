# Third-Party Notices and License Inventory

`zerop` itself is released under the MIT License (see `LICENSE`). The default build contains no
GPL-licensed code. Bundled reference artifacts, some runtime dependencies and one optional build
mode carry third-party terms, listed below.

## 1. 3D rescoring (`--rescore3d`) and the optional legacy TM-align mode

Every CPU and GPU build includes the default 3D rescoring score
`score = (fwd - rev) * sqrt(TM_ms * lrLDDT)` (`cpp/zerop_tm.h`, `cpp/zerop_tm_ms.h`). It is
original MIT code; no third-party source is compiled or linked for it. Release binaries and the
web app image are built with `-DZEROP_WITH_TMALIGN=OFF` (the CMake default).

`--rescore3d-legacy` (the paper-v1 score, Foldseek TM-align x all-pair lDDT) is available only
in an opt-in build with `-DZEROP_WITH_TMALIGN=ON -DFOLDSEEK_SRC_DIR=/path/to/foldseek`. CMake then
compiles selected C++ source and header files from Foldseek
(`https://github.com/steineggerlab/foldseek`, audited revision
`d5b1d3d441aed533a5645699fe1aeb95251765a7`, PR #477):

- `lib/tmalign/TMalign.cpp`, `lib/tmalign/TMalign.h`, `lib/tmalign/basic_fun.h`,
  `lib/tmalign/Kabsch.h`, `lib/tmalign/affineneedlemanwunsch.cpp`,
  `lib/tmalign/affineneedlemanwunsch.h`, `lib/tmalign/Coordinates.h`:
  TM-align by Y. Zhang and J. Skolnick, modified by the Foldseek authors (see upstream
  `lib/tmalign/LICENSE` permission notice and Foldseek's root GPL-3.0 `LICENSE.md`).
- `lib/mmseqs/lib/simd/simd.h` and `lib/mmseqs/lib/simde/*`:
  SIMD abstraction headers from MMseqs2 (`lib/mmseqs/LICENSE.md`, MIT License; redistributed
  under Foldseek's root GPL-3.0 `LICENSE.md`) and SIMDe (`lib/mmseqs/lib/simde/simde/COPYING`,
  MIT License).

The same opt-in build also compiles zerop's own vectorized legacy TM-align search
(`rotate_and_score_avx2`, `tmscore8_search_standard_avx2` and the legacy `MiniTMVec` path in
`cpp/sw_fast_0p_mmap.cpp`) and the GPU legacy search (`tm_search_warp`, `tm_params_fast` and
related device code in `cpp/sw_fast_0p_gpu.cu`). These follow the structure of TM-align's
`TMscore8_search` (Y. Zhang and J. Skolnick, *Nucleic Acids Res.* 33:2302-2309 (2005); TM-align
permission notice in Foldseek's `lib/tmalign/LICENSE`), so they are treated as TM-align-derived and
are compiled only under `#ifdef ZEROP_WITH_TMALIGN`. Default CPU and GPU builds contain none of this
code; their `--rescore3d-legacy` exits with an error and `--has-tmalign` prints `0`.

None of the Foldseek files are checked into this repository, and all code that uses them or derives
from TM-align is behind `#ifdef ZEROP_WITH_TMALIGN`. Any distributed binary or container image built with
`-DZEROP_WITH_TMALIGN=ON` combines MIT code with Foldseek/TM-align GPL-3.0-covered code and must be
distributed under GPL-3.0 terms, together with all upstream notices (`FOLDSEEK_LICENSE.md`,
`TMALIGN_LICENSE`, `MMSEQS_LICENSE.md`, `SIMDE_COPYING`) and corresponding source access.

## 1b. Kernel source provenance (`cpp/`)

The CPU kernels (`cpp/sw_fast_0p_mmap.cpp`, `cpp/sw_fast_0p.cpp`, `cpp/sw_gotoh_t548_aln.cpp`,
`cpp/sw_gotoh_iter2.cpp`, `cpp/sw_gotoh_mm_aln.cpp`, `cpp/cplx_lddt_rescore.cpp`), the shared
headers (`cpp/zerop_tm.h`, `cpp/zerop_tm_ms.h`, `cpp/zerop_feat55.h`, `cpp/zerop_diag_*.h`,
`cpp/zerop_ca_d16.h`) and the GPU kernel (`cpp/sw_fast_0p_gpu.cu`, `cpp/zerop_feat55_cuda.cuh`)
are listed below. Code outside `#ifdef ZEROP_WITH_TMALIGN` blocks is MIT; the default build
(`-DZEROP_WITH_TMALIGN=OFF`) compiles only that code.

**Independent implementations of published algorithms (MIT):**

- `TM_ms`, the TM-score of a fixed alignment normalized by the shorter alignment span
  (`cpp/zerop_tm_ms.h` and `cpp/zerop_tm.h` on CPU, shared seed-window schedule and d0 in
  `cpp/sw_fast_0p_gpu.cu`): each seed window starts a weighted superposition (B. K. P. Horn,
  *J. Opt. Soc. Am. A* 4:629-642 (1987), unit-quaternion closed form solved with cyclic 4x4 Jacobi
  rotations, always a proper rotation), followed by TM-weighted IRLS refits with
  `w = (1 + r^2/d0^2)^-2` and d0(L) from Y. Zhang & J. Skolnick, *Proteins* 57:702-710 (2004).
  It contains no TM-align or Foldseek code.
- `lrLDDT`: CA-only lDDT restricted to long-range query contacts (|i-j| >= 12, d < 15 A).
- Gotoh affine-gap local Smith-Waterman (Gotoh, *J. Mol. Biol.* 1982): scalar `gotohAffineSW` and
  traceback in the `sw_gotoh_*` kernels.
- Farrar striped SIMD Smith-Waterman (Farrar, *Bioinformatics* 2007): the AVX2/VNNI int8/int16
  `farrar_*` passes and traceback in `sw_fast_0p_mmap.cpp` and `sw_fast_0p.cpp`. These are signed
  int16 kernels with their own lazy-F loop and tie-breaking. They share the algorithm, not code,
  with Foldseek's `StructureSmithWaterman` and MMseqs2/SSW's `StripedSmithWaterman`.
- CA-only lDDT (Mariani et al., *Bioinformatics* 2013): `aln_lddt`, `aln_lddt_stock_soa`,
  `aln_lddt_csr_avx2`, the CUDA `lddt3d_warp`, and all of `cplx_lddt_rescore.cpp`. These are
  O(K^2) pair loops (or a CSR neighbor graph). Foldseek's `LDDT.cpp` uses a spatial grid instead.
  The conventions match (15 A inclusion radius, 0.5/1/2/4 A thresholds, per-residue
  normalization).
- Kabsch/Horn superposition for the `--dump-aln` RMSD/TM diagnostics (`kabschPathMetrics`,
  quaternion plus Jacobi eigen-solver) in the `sw_gotoh_*` kernels.
- Stage-1 512D retrieval, the on-disk database format, and in `cpp/sw_fast_0p_gpu.cu` the CUDA
  Stage-1, Stage-2 SW and Stage-3 lDDT/TM_ms (the GPU legacy TM-align search is excluded from
  default builds; see section 1).

**Adapted from MMseqs2 (MIT, compatible):**

- `comp_bias_int8` adapts MMseqs2 `SubstitutionMatrix::calcLocalAaBiasCorrection` (window 40).
- `build_stock_submat` and the `PROBM`/`PBACK_RAW` tables reconstruct BLOSUM62 log-odds following
  MMseqs2 `SubstitutionMatrix`/`BaseMatrix` and the data in MMseqs2's `blosum62.out`
  (lambda = 0.34657).
- These are present in every search/alignment kernel (`sw_fast_0p_mmap.cpp`, `sw_fast_0p.cpp`,
  `sw_gotoh_t548_aln.cpp`, `sw_gotoh_iter2.cpp`, `sw_gotoh_mm_aln.cpp`) and in
  `sw_fast_0p_gpu.cu`. `cplx_lddt_rescore.cpp` contains no MMseqs2-derived code. MMseqs2 notice:

  > The MIT License (MIT). Copyright (c) 2024 The MMseqs2 Development Team.
  > Permission is hereby granted, free of charge, to any person obtaining a copy of this software
  > and associated documentation files (the "Software"), to deal in the Software without
  > restriction, including without limitation the rights to use, copy, modify, merge, publish,
  > distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the
  > Software is furnished to do so, subject to the following conditions: The above copyright
  > notice and this permission notice shall be included in all copies or substantial portions of
  > the Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
  > IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A
  > PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE
  > LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
  > OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
  > DEALINGS IN THE SOFTWARE.

## 2. Substitution Matrix (`cpp/blosum62.inc`)

Contains the standard BLOSUM62 amino-acid substitution matrix (Henikoff & Henikoff, *PNAS* 1992).

## 3. Reference Structures and Classification Metadata

- `tests/data/*.ent`: Five SCOPe/ASTRAL domain coordinate files derived from the Protein Data Bank
  (Chandonia et al., *Nucleic Acids Res.* 2019), used strictly for regression and parity tests.
- Optional web server deployments (`webapp/build_meta.py`) may index SCOPe40 v2.01 (ASTRAL/SCOPe)
  and CATH S40 v4.3.0 and v4.2.0 classification metadata (using v4.2.0 as fallback for legacy
  domain IDs; CATH Protein Structure Classification Database, Sillitoe et al., *Nucleic Acids Res.*
  2021, licensed under CC-BY-4.0; `https://www.cathdb.info/wiki/doku/?id=wiki%3Asite_notice`;
  converted by `webapp/build_meta.py` from official CATH domain/name lists into JSON lookup records).

## 4. Web UI Frontend Dependencies (`webapp/static/`)

The optional web UI loads `3Dmol.js` (`3dmol@2.4.2`, BSD-3-Clause) from jsDelivr CDN at runtime.

The web UI (`webapp/static/index.html`) also loads the Inter, JetBrains Mono and Source Serif 4 typefaces from Google
Fonts (`fonts.googleapis.com` / `fonts.gstatic.com`) at runtime. The fonts are licensed under the
SIL Open Font License 1.1. Browsers that load the page send requests to Google's font servers.
No font files are bundled in this repository.

## 5. Optional LoL-align backends

`zerop lolalign` and the search option `--lolalign` invoke a user-installed
Foldseek executable with `lolalign` (GPL-3.0) strictly as a separate process.
Users may also select `0p-lib` and supply their own separately built shared
library, which zerop loads at runtime. The zerop distribution excludes Foldseek
and LoL-align source. The default MIT build uses neither implementation.
