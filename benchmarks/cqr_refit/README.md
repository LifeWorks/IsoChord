# Mondrian CQR refit (`--bnb-cqr`) for the MIT `--rescore3d` score

Scripts that produced `src/zerop/data/cqr/*_tmms_*` (`zerop.calibrate.CQR_MODELS`; held-out checks:
`tests/data/cqr_tmms_20261211_97f7ee5f.json`). Env variables are listed in each script's docstring.

1. `python run_cqr.py dump scope 16` and `python run_cqr.py dump cath 16`: 1,000 queries x 1,000
   Stage-1 candidates with `--dump-pre3d` (aa14, int8, top-1000, `55*cos - 20`, `--rev --comp-bias
   --rescore3d`). Query lists: `data/scope_probe1000.qlist`, `data/cath_q1000.txt`.
2. `python -B mondrian_cqr.py --workers 16`: the paper m-CQR script (10 within-database cluster
   splits per panel, plus SCOPe -> CATH and CATH -> SCOPe transfer, quadratic and GBDT quantile
   regressors, global and Mondrian shifts). Exports `models/cqr_mondrian_{scope,cath}_a00{1,5}.json`.
   Fixed-cutoff taus come from the shipped aa14 SVA tables (`ZEROP_CQR_SVA_MODE=mit` or `legacy`).
   With `legacy` on the paper dumps it rebuilds the 4 paper model JSONs byte for byte.
3. `python run_cqr.py live 16 5`: SCOPe40 / CATH S40 probe250, scalar and `--vec3d`, K = 10/50/100.
   It checks unpruned vs `--bnb-exact` (byte parity) vs `--bnb-cqr` with the cross-database model,
   running 5 interleaved timing rounds (median wall time).
