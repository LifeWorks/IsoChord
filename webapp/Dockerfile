# Portable CPU-only 0p structure search server (Google Cloud Run / VPS / any Docker host)
#
# Multi-stage build compiles sw_fast_0p_mmap natively inside Debian Bookworm (zero glibc mismatch).
#
# Build from the repo root:
#   1. Stage SCOPe40 + CATH S40 mmap DBs (~530 MB total):
#        python webapp/build_meta.py --dbs-dir /path/to/0p_dbs --copy-dbs --out-dir webapp/data_docker
#   2. Build container (pure-MIT build: -DZEROP_WITH_TMALIGN=OFF; MIT TM_ms x lrLDDT 3D rescoring is built in):
#        docker build -f webapp/Dockerfile -t zerop-web .
#   3. Run locally:
#        docker run --rm -p 8080:8080 zerop-web

FROM python:3.12-slim AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY CMakeLists.txt /src/CMakeLists.txt
COPY cpp /src/cpp

# Release images are MIT-only: never link the optional GPL-3.0 Foldseek TM-align, even if a
# Foldseek checkout happens to be present in the build context. tests/ is not copied (see
# .dockerignore), so CTest targets are disabled.
RUN cmake -S /src -B /src/build_out -DZEROP_WITH_TMALIGN=OFF -DZEROP_WITH_CUDA=OFF -DBUILD_TESTING=OFF \
    && cmake --build /src/build_out --target sw_fast_0p_mmap -j \
    && /src/bin/sw_fast_0p_mmap --self-test \
    && test "$(/src/bin/sw_fast_0p_mmap --has-tmalign)" = "0" \
    && test "$(/src/bin/sw_fast_0p_mmap --has-rescore3d)" = "1"

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080 \
    ZEROP_BINARY=/app/bin/sw_fast_0p_mmap \
    ZEROP_DB_CONFIG=/app/data/databases.json \
    ZEROP_THREADS=4 \
    ZEROP_MAX_PARALLEL=2 \
    ZEROP_VEC3D=0 \
    ZEROP_TM_FAST1=0 \
    ZEROP_MAX_RESIDUES=2500 \
    ZEROP_TRUST_PROXY=0 \
    ZEROP_RATE_LIMIT_RPM=30 \
    ZEROP_CORS_ORIGINS=*

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY webapp/requirements.txt /app/webapp/requirements.txt
RUN pip install --no-cache-dir -r /app/webapp/requirements.txt \
    && python -c "import gemmi, importlib.metadata as md; v=md.version('gemmi'); parts=tuple(int(x) for x in v.split('.')[:2]); assert parts >= (0, 7), v"

# Install zerop Python package and ship license + third-party notices in the runtime image
COPY pyproject.toml README.md LICENSE THIRD_PARTY_LICENSES.md /app/
COPY src /app/src
RUN pip install --no-cache-dir --no-deps .

# Compiled AVX2+FMA+F16C sw_fast_0p_mmap binary
COPY --from=builder /src/bin/sw_fast_0p_mmap /app/bin/sw_fast_0p_mmap
RUN chmod +x /app/bin/sw_fast_0p_mmap

# Web server code + static UI
COPY webapp/__init__.py webapp/engine.py webapp/server.py /app/webapp/
COPY webapp/static /app/webapp/static

# Stage-1 + Stage-2 mmap databases (SCOPe40 + CATH S40; mount larger DBs like AFDB at /nvme)
COPY webapp/data_docker /app/data

# Rewrite host paths inside databases.json to container /app/data paths
RUN python -c "import json, pathlib; p = pathlib.Path('/app/data/databases.json'); \
    cfg = json.loads(p.read_text()); \
    [d.update({k: '/app/data/' + pathlib.Path(d[k]).name for k in ('prefix', 'meta_json', 'structures_zip') if k in d}) for d in cfg]; \
    p.write_text(json.dumps(cfg, indent=2) + '\n')"

EXPOSE 8080

CMD ["sh", "-c", "exec uvicorn webapp.server:app --host 0.0.0.0 --port ${PORT:-8080} --workers 1 --no-proxy-headers"]
