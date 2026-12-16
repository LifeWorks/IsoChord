# Paper benchmark drivers

These drivers reproduce the paper's tables and historical benchmark arms. Data and executable
roots come from environment variables (see
`_paths.py`). The method math lives in the `zerop` package. These scripts orchestrate data,
baselines (Foldseek, DaliLite, LoL-align where noted) and statistics.

**They require the paper-v1 reproduction bundle (`zerop_zenodo_v1`)** (feature stores, candidate sets, SCOPe/CATH label manifests, per-query matrices, conformal/SVA tables, and receipts). This bundle is separate from Zenodo record `25293491` (DOI [`10.5281/zenodo.25293491`](https://doi.org/10.5281/zenodo.25293491)), which holds only the compact v2 pre-embedded search databases (`databases.json`) and contains neither `zerop_zenodo_v1` nor `env.sh`. Unpack the bundle and source its environment helper:

```bash
source /path/to/zerop_zenodo_v1/env.sh
python3 /path/to/zerop_zenodo_v1/verify_bundle.py
```

**Receipt verification vs. live reruns:** By default, `verify_bundle.py` checks existence of every path in `SHA256SUMS.txt`, SHA-256 hashes all files under `5,000,000` bytes (pass `--full` to hash every listed file), checks SCOPe40 and CATH S40 512D domain vector norms, recomputes held-out SCOPe40 ROC5 from `perq/`, and prints selected 3DComplex all-931 receipt values without external tools. Table rows driven by unbundled upstream helpers (`eval_t365_equalized.py` importing `quat_tm`, `speed_v3/bench_stage2_v3.py` requiring the in-memory `speed_v3` kernel source/binary) are receipt-verified from the deposit rather than live-rerun from this repository alone; other live reruns (`sw_driver.py`, `run_0p_via_scoremultimer.py`, `cas_bench/`) require the matching third-party baselines (Foldseek, DaliLite, LoL-align) noted below.

This sets `ZEROP_DATA`, `ZEROP_MPNN_DATA`, and `ZEROP_PARITY_DATA`. For optional third-party baselines (Foldseek, DaliLite, HOMSTRAD/MALIDUP/MALISAM), also set:

```bash
export FOLDSEEK_SRC_DIR=/path/to/foldseek      # optional baselines
export ZEROP_NSA_DATA=/path/to/nsa_data        # optional SCOPe pdbstyle + HOMSTRAD/MALIDUP/MALISAM
```

The primary CRISPR–Cas, HOMSTRAD, and multi-domain arms use the package's `ca_reflect`
descriptors and `55 cos - 20` scoring. Put the built `sw_gotoh_t548_aln` and `sw_gotoh_iter2`
binaries in `$ZEROP_BIN`, the package checkout's `bin/`, or on `PATH` (built-in MIT 3D
TM+lDDT rescoring is enabled by default).
The Cas13an driver uses the matching SCOPe40 feature and Stage-1 stores from
`$ZEROP_PARITY_DATA`. The CRISPR–Cas drivers use the packaged SVA tables for 3D-rescored SW
and the historical descriptors, scoring, and SVA tables for their calibrated LoL-align control.
Other drivers call kernels by their original names under `$ZEROP_DATA/...` (for example
`speed_v4/sw_fast_0p_mmap_bdw` and `bin/sw_gotoh_t548aln_bdw`). Build the package kernels with
`-DZEROP_STATIC=ON -DZEROP_WITH_TMALIGN=ON` and symlink them to those names. In current kernels
`--rescore3d` is the pure-MIT `sw*sqrt(TM_ms*lrLDDT)` score; the paper binaries' `--rescore3d`
is `--rescore3d-legacy` there. To rerun these drivers on rebuilt kernels, wrap each one so it
maps `--rescore3d` to `--rescore3d-legacy`. With that flag the rebuilt `sw_fast_0p_mmap` gives
byte-identical hits to the paper binary (checked on 64 SCOPe queries × the full SCOPe target). Note that `core/sw_driver.py` pins the
original paper binary's SHA-256 (`SHA_SW` in `core/panel_common.py`), so verifying bundled receipts
works out of the box while live reruns with a locally rebuilt binary require updating or bypassing
that SHA pin. Likewise, legacy conformal arms in `core/conformal_c1c2.py` expect
`tier0_vec512_gallery_*.npz` (not included in the `zerop_zenodo_v1` bundle), and `conformal_c1c2.py` keeps
the frozen paper `ltt_fdr_threshold` implementation (whereas `zerop.calibrate.ltt_fdr_threshold`
returns `lhat=inf, certified=False` on infeasible grids).

| Directory | Paper section | Contents |
| --- | --- | --- |
| `core/` | §2.1–2.3, §2.6 / Fig. 5, §2.7 / Fig. 6 | feature export (`step1_export_and_tier0.py`, `test_zero_std_arms.py`), SW drivers, Foldseek baselines (`fs_*`), conformal (`conformal_c1c2.py`), Venn–Abers (`venn_abers_*.py`, `sva_lookup.py`, `build_sva_lookup_and_monopref_fsmm.py`), HOMSTRAD, multimer (`multimer_0p_direct.py`, `run_0p_via_scoremultimer.py`, `eval_t365_equalized.py`), bootstrap statistics |
| `cas_bench/` | §2.4 / Fig. 3 | CRISPR–Cas evaluations (Cas13an, RuvC/HNH catalytic, RuvC vs HEPN, single vs chimera) |
| `speed_v2/`, `speed_v3/`, `speed_v4/` | §2.5 / Fig. 4 | Stage-1 FAISS and Stage-2 SW speed, mmap CLI vs Foldseek, SW scale audit |
| `emeans_bench/` | §2.5 / Fig. 4 | e-means vs Lloyd / SuperKMeans IVF centroid training |
| `multimer_v2/` | §2.7 / Fig. 6 | matched-subunit rescoring over Foldseek `scoremultimer` assignments |
| `multidomain_bench/` | §2.7 / Fig. 6 | CATH multi-domain and chimera benchmarks (`--iter2`) |
| `lib/` | n/a | helper modules the drivers import (gallery records, scalers, CRC, T365 multimer evaluation) |

Some legacy drivers and research helpers import unbundled modules from upstream research workspaces:
`quat_tm`, `nsa_roots`, `metrics`, `data` (HOMSTRAD and T365 drivers), `t365_cplx_rerank_eval`,
`i22_t387_gallery_stage`, `i4_features`, `i22_tie_f10`, and `t466_common` (`load_mother` raw pool
rebuilds), plus `biopython` (`Bio`) in `lib/backbone_features.py`. Those upstream modules are not
included in this package.
