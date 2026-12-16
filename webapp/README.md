# 0p Web Server (`sw_fast_0p_mmap`)

Portable, CPU-only, public protein structure search server powered by `sw_fast_0p_mmap` (`fp16` Stage-1 512D, `int8` gallery descriptors, `int16` striped SW, AVX2+FMA+F16C, zero RAM preload of gallery coordinates).

## Features
- **Fast interactive latency:** Powered by `sw_fast_0p_mmap` (conformal Stage-1 admission, tracebacks for displayed hits). Pure-MIT builds (no TM-align) run the MIT 3D score `sw * sqrt(TM_ms * lrLDDT)` (`--rescore3d`) and serve Simplified Venn-Abers (`SVA`) probabilities from the MIT tables, with or without `ZEROP_VEC3D=1` (scalar vs vectorized probabilities differ by at most 0.0032; `ZEROP_TM_FAST1` does not affect the MIT score). TM-align builds run the paper's scalar 2-pass TM+LDDT score (`--rescore3d-legacy`, ~22.8 ms/query warm batch mean on 16 Xeon Silver 4210 threads in paper Supplementary Table S8b) with the legacy SVA tables; there, probabilities are omitted under `ZEROP_VEC3D=1` or `ZEROP_TM_FAST1=1`. The vectorized 3D profile (`ZEROP_VEC3D=1`) accelerates single-query 3D rescoring (~38 ms on 8 threads to ~104 ms on 2 threads kernel time).
- **Multi-database support:** Supports SCOPe40 (11,202 domains, 152 MB), CATH S40 (30,744 domains, 374 MB), and larger `mmap` galleries (such as AFDB-SwissProt v6) via `databases.json`.
- **Public + hardened:** Open public API by default (optional `ZEROP_TOKEN_SHA256`), outermost CORS middleware (`ZEROP_CORS_ORIGINS=*`, supporting `OPTIONS` preflights on token-protected deployments), streaming HTTP request body limits (`22 MB` search/chains, `44 MB` align), bounded admission control before decompression/parsing/featurization, chain length cap (`ZEROP_MAX_RESIDUES`, default 2,500 for 2 GiB deployments), and per-IP sliding-window rate limiting (`ZEROP_RATE_LIMIT_RPM`, default 30/min; defaults to direct peer IP `ZEROP_TRUST_PROXY=0`, with rightmost `X-Forwarded-For` enabled only when `ZEROP_TRUST_PROXY=1` behind a trusted reverse proxy).
- **Inputs:** One box for a PDB or AlphaFold ID, or a file upload (`.pdb`, `.ent`, `.cif`, `.mmcif`, and `.gz` compressed files). The ID box auto-detects:
  - RCSB PDB IDs with an optional chain: `5XWY`, `5xwy`, `6E9E:A`, `6E9E_A`, `6E9E A` (mmCIF download with PDB-format fallback; multi-chain entries show a chain picker that defaults to the first protein chain).
  - UniProt / AlphaFold DB accessions: `A0A7C5SD50`, `P02185`, `AF-A0A7C5SD50-F1`, `AF-A0A7C5SD50-F1-model_v4` (resolved through the EBI prediction API, with v6/v4 file fallback).
- **Conformal recall control instead of a fixed hit count:** Stage 1 admits every domain whose whole-chain cosine passes the paper's conformal risk-control cutoff (Boger & Doudna 2026, Supplementary Table S4c; e.g. λ = 0.640 for SCOPe40 Fold at α = 0.10, λ = 0.636 for CATH S40 Topology). In expectation this drops at most α of true same-fold (same-topology) relatives. The UI offers α = 0.10 (90% recall, default) and α = 0.20 (80% recall). All admitted domains are aligned and 3D-rescored, and the table lists those with calibrated P(Fold) / P(Topology) ≥ 0.50, best first, up to 200 rows. If fewer than 50 reach 0.50, the next best conformal candidates ("borderline", `high_confidence: false`) fill the list to 50 rows below a divider; if none reach 0.50, the top 50 conformal candidates are shown with a banner. Stage 1 always runs at the wider α = 0.10 cutoff and both hit lists are derived from that one run, so switching **Standard (90%)** ↔ **Focused (80%)** in the browser needs no new search; finished searches are also kept in a 32-entry LRU cache (`ZEROP_SEARCH_CACHE_SIZE`). The cutoffs are in `webapp/engine.py` (`CONFORMAL_STAGE1_LAMBDA`).
- **Calibrated probabilities:** Reports SVA Fold / Superfamily (SCOPe40) or Topology / Homology (CATH S40) probabilities from the table fit on the server's 3D score (MIT tables on pure-MIT builds, legacy tables on TM-align builds; `/api/info` `has_sva`).

## HTTP API

| Endpoint | Form fields | Notes |
| --- | --- | --- |
| `POST /api/chains` | `structure_id` or `file`, optional `chain` | lists protein chains and the default chain |
| `POST /api/search` | `structure_id` or `file`, `db`, `alpha` (`0.10` or `0.20`), `mode` (`3d`/`1d`), optional `chain` | result includes a `conformal` object: `stage1_lambda`, `n_conformal`, `n_confident`, `selection` (`confident`, `confident_borderline`, `conformal_top`, `uncalibrated`, `nearest`), `n_shown`, `n_high_confidence`, `alpha_cutoffs`, `n_passing_by_alpha`, `by_alpha` (ordered hit ids per alpha); hits carry `stage1_score` and `high_confidence`; `extra_hits` holds rows only the other alpha shows; `cached` |
| `POST /api/align` | `structure_id_a`/`file_a`, `structure_id_b`/`file_b`, optional `chain_a`/`chain_b` | pairwise alignment and superposition |

The older `pdb_id`, `af_id`, `sid` (gallery domain), `top`, and `topk` fields are still accepted. `top` is only a row cap (at most 200); it no longer sets the number of hits.

## Local run (any AVX2 Linux box)

```bash
# 1. Install zerop and web server dependencies
pip install -e . -r webapp/requirements.txt

# 2. Build sw_fast_0p_mmap (pure-MIT build with MIT 3D rescoring; the release default)
cmake -S . -B build -DZEROP_WITH_TMALIGN=OFF
# Optional GPL-3.0 legacy build for --rescore3d-legacy (paper-v1 TM-align score):
#   cmake -S . -B build -DZEROP_WITH_TMALIGN=ON -DFOLDSEEK_SRC_DIR=/path/to/foldseek
cmake --build build --target sw_fast_0p_mmap -j   # writes ./bin/sw_fast_0p_mmap

# 3. Generate databases.json pointing at your SCOPe40 + CATH S40 mmap DBs
python webapp/build_meta.py --dbs-dir /path/to/0p_dbs --out-dir webapp/data_local

# 4. Serve locally (ZEROP_TRUST_PROXY defaults to 0; --no-proxy-headers keeps direct peer IP intact)
ZEROP_DB_CONFIG=webapp/data_local/databases.json \
  uvicorn webapp.server:app --host 0.0.0.0 --port 8080 --no-proxy-headers
```

## Deploy to Google Cloud Run

```bash
# Stage databases into webapp/data_docker
python webapp/build_meta.py --dbs-dir /path/to/0p_dbs --copy-dbs --out-dir webapp/data_docker

# Deploy (default MIN_INSTANCES=1 for zero cold start; pass MIN_INSTANCES=0 to scale to zero)
PROJECT_ID=my-project-id MIN_INSTANCES=1 ./webapp/deploy_cloudrun.sh
```

## Deploy always-warm on a VPS (0 ms cold start, NVMe-ready)

```bash
# First stage webapp/data_docker via webapp/build_meta.py (see above), then:
DOMAIN=search.example.org docker compose -f webapp/docker-compose.yml up -d
```

## Split static frontend and remote API

Host `webapp/static/` on any static host (e.g., GitHub Pages) and set the API endpoint before `app.js` loads:

```html
<script>
  window.ZEROP_API_BASE = "https://api.example.org";
  window.ZEROP_ALLOWED_API_ORIGINS = ["https://api.example.org"];
</script>
```

For security, `?api=` query-string overrides only accept same-origin, `localhost`, or origins explicitly listed in `window.ZEROP_ALLOWED_API_ORIGINS`, and optional access tokens are stored per API origin.

## Remote databases (proxy to another backend)

A `databases.json` entry with `remote_url` instead of `prefix` is served by another 0p-compatible HTTP backend (for example, a large gallery on a GPU host). The server forwards searches to it and returns the same JSON to the browser. Users see one database list.

```json
{
  "id": "big_db",
  "label": "Big DB (2.0M)",
  "kind": "afdb",
  "description": "Large gallery served by a remote backend",
  "remote_url": "https://backend.example.org",
  "remote_token_env": "BIG_DB_TOKEN",
  "n_domains": 2000000,
  "remote_timeout_s": 300
}
```

- `remote_token_env` names an environment variable that holds the backend's bearer token. The token is never read from `databases.json`. If the variable is unset, searches on that database return 503.
- Optional keys: `remote_db` (the database id on the backend; default `id`), `default_topk`, `has_sva`, `remote_max_parallel` (default 4 in-flight requests), `remote_short_timeout_s` (structure and ID lookups; default 60).
- `/api/info` and `/api/databases` list remote databases with `"backend": "remote"`. `remote_url` is not exposed.
- The local CPU slot is released before the remote call, so a slow or cold backend does not block local searches.
- Backend errors map to: 400/404 passed through, auth failures to 502, busy to 503, timeouts to 504.

The backend must implement (all with `Authorization: Bearer <token>`):

| Endpoint | Request | Response |
| --- | --- | --- |
| `POST /api/search` | JSON `{"db", "query": {"name", "pdb"}, "top", "topk", "alpha", "mode", "exclude"}`; `pdb` is the selected chain as PDB text; `alpha` is the conformal risk level; `top` caps returned rows | same object as a local `/api/search` result (a `conformal` object is optional; more than 200 hits are truncated) |
| `GET /api/structure/{db}/{sid}` | | PDB text |
| `GET /api/domains?db=&q=&limit=` | | `[{"sid", "sccs", "protein", "L"}]` |
