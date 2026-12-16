# SVA refit for the MIT `--rescore3d` score

Scripts that produced the default SVA tables in `src/zerop/data/sva/*_mit3d_tmms_*` for
`sw * sqrt(TM_ms * lrLDDT)` (held-out checks:
`tests/data/sva_mit_heldout_20261211_97f7ee5f.json`). They need labels (`ZEROP_PANEL_ROOT`, the `0p_paper_panelAB` root with
`scripts/panel_common.py` and `v2_ca_reflect/`, or `ZEROP_SVA_LABELS` from `export_labels.py`), a
scratch directory (`ZEROP_SVA_REFIT_DIR`) and the MIT build in `bin/` plus a TM-align build in
`build_tm/bin/` (or `ZEROP_SVA_BIN_MIT` / `ZEROP_SVA_BIN_TM`). `ZEROP_SVA_REFIT_ID`
(`<YYYYMMDD>_<sha8>`) names the receipts.

1. Copy the m20 matched-k_q candidate lists to `$ZEROP_SVA_REFIT_DIR/cands/` and the m20 legacy
   calibration score TSVs to `$ZEROP_SVA_REFIT_DIR/m20_ref/scores/`.
2. `python make_query_lists.py` (held-out query lists). Optional: `python export_labels.py labels.npz`
   so steps 3-4 can run on a cluster node without the paper panel code.
3. `python run_jobs.py 0 3 12` in 3 shells, or one run per job: `python run_jobs.py tag <tag> 16`
   (one JSON receipt per run).
4. `python fit_and_eval.py fit` writes the 4 CSVs; `python fit_and_eval.py eval` writes the metrics
   receipt: calibration-panel fold splits, held-out 20 group-disjoint splits (SCOPe query fold,
   CATH query topology), shipped-table held-out metrics with conditional ECE/bias at p >= 0.50 and
   p >= 0.70, and scalar vs `--vec3d` |dp|. `ZEROP_SVA_OLD_MIT_DIR` adds the previous MIT tables as a
   misuse control.

`sva_common.build_table` with `zerop.calibrate.venn_abers` reproduces the 4 legacy tables from the m20
legacy scores to 2.2e-16. With `ZEROP_SVA_REFIT_DIR` and `ZEROP_PANEL_ROOT` (or `ZEROP_SVA_LABELS`)
set, `tests/test_sva_mit.py::test_refit_reproduces_shipped_csv` refits the MIT tables from the scores.
