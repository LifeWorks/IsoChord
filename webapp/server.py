"""Public, rate-limited, CORS-enabled FastAPI server for 0p structure search.

Run locally or in Docker (Google Cloud Run / VPS / any container host):
    ZEROP_DB_CONFIG=/path/to/databases.json ZEROP_BINARY=/path/to/sw_fast_0p_mmap \
        uvicorn webapp.server:app --host 0.0.0.0 --port 8080 --no-proxy-headers
"""
from __future__ import annotations

import asyncio
import collections
import datetime
import gzip
import hashlib
import hmac
import io
import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.formparsers import MultiPartException

from .engine import (
    CONFORMAL_ALPHAS,
    DEFAULT_ALPHA,
    DISPLAY_CAP,
    ChainInput,
    FastZeroPEngine,
    RemoteError,
    classify_structure_id,
    conformal_operating_point,
    list_chains_from_text,
    normalize_structure_id,
    parse_chain_text,
    split_afdb_model_id,
)

MAX_UPLOAD = 20 * 1024 * 1024
MAX_BODY_SINGLE = 22 * 1024 * 1024
MAX_BODY_ALIGN = 44 * 1024 * 1024
_ID_SAFE = re.compile(r"^[A-Za-z0-9._-]{2,64}$")
_PDB_INPUT_RE = re.compile(r"^([A-Za-z0-9]{4})(?:[:_]([A-Za-z0-9]{1,2}))?$")


def split_pdb_input(raw: str) -> tuple[str, str | None]:
    """Split a PDB accession with an optional `:A` or `_A` chain suffix."""
    value = (raw or "").strip()
    m = _PDB_INPUT_RE.fullmatch(value)
    if not m:
        raise ValueError("PDB ID must be 4 letters or digits, optionally followed by :A or _A for a chain")
    return m.group(1).lower(), (m.group(2) or None)


def _public_search_key(
    structure_id: str,
    pdb_id: str,
    af_id: str,
    chain: str,
    mode: str,
    exclude_self: bool,
    topk: int,
) -> tuple | None:
    """Normalize a public PDB / AlphaFold input into the remote alias key, or return None."""
    chain_str = (chain or "").strip()
    embedded = None
    source_value = ""
    if structure_id.strip():
        source_value = structure_id
        try:
            kind, ident, embedded = classify_structure_id(structure_id)
        except ValueError:
            return None
    elif pdb_id.strip():
        try:
            ident, embedded = split_pdb_input(pdb_id)
        except ValueError:
            return None
        kind = "pdb"
    elif af_id.strip():
        source_value = af_id
        try:
            kind, ident, _ = classify_structure_id(af_id)
        except ValueError:
            return None
        if kind != "afdb":
            return None
    else:
        return None
    if kind == "afdb":
        try:
            acc, frag = split_afdb_model_id(source_value)
        except ValueError:
            return None
        ident = acc if frag == 1 else f"{acc}-F{frag}"
    if not chain_str and embedded:
        chain_str = embedded
    return (kind, ident.upper(), chain_str, mode, bool(exclude_self), int(topk))


def resolve_chain_id(chain: str | None, chains: list[tuple[str, int]]) -> str | None:
    """Resolve exact or case-insensitive chain IDs against chains present in the structure."""
    if chain is None:
        return None
    ids = [c for c, _ in chains]
    if chain in ids:
        return chain
    ci = [c for c in ids if c.lower() == chain.lower()]
    return ci[0] if len(ci) == 1 else chain


def default_chain(chains: list[tuple[str, int]]) -> str | None:
    """Pick the longest protein chain; ties go to the first one in file order."""
    if not chains:
        return None
    return max(chains, key=lambda c: c[1])[0]


def public_structure_error(exc: Exception, chain: str | None = None, chains: list[tuple[str, int]] | None = None) -> str:
    """Convert parser failures into stable user-facing text (no paths, tracebacks, or install commands)."""
    msg = str(exc)
    low = msg.lower()
    if chain and "not found" in low:
        available = ""
        if chains:
            ids = [c for c, _ in chains]
            available = " Available chain" + ("s" if len(ids) != 1 else "") + ": " + ", ".join(ids[:10])
            if len(ids) > 10:
                available += ", ..."
        return f"Chain {chain} was not found in this structure.{available}"
    if "mmcif input needs gemmi" in low or isinstance(exc, ImportError):
        return "mmCIF support is temporarily unavailable on this server. Please try a PDB file instead."
    if "no residues with ca" in low:
        return "No protein alpha-carbon residues were found in that structure."
    if "ca residues" in low and "minimum" in low:
        return "The selected protein chain is too short to align (minimum 5 alpha-carbon residues)."
    return "Could not parse that structure. Use a valid PDB or mmCIF file with protein backbone atoms."


def rcsb_fetch_error(pdb_id: str, exc: Exception) -> str:
    code = pdb_id.strip().upper()
    if isinstance(exc, urllib.error.HTTPError) and exc.code == 404:
        return f"PDB ID {code} was not found in the RCSB PDB. Check the four-character ID."
    return f"Could not download {code} from the RCSB PDB right now. Check the ID or try again shortly."


def parse_alpha(raw) -> float:
    """Validate the conformal risk level against the paper's operating points."""
    try:
        a = float(raw)
    except (TypeError, ValueError):
        a = float("nan")
    for ok in CONFORMAL_ALPHAS:
        if abs(a - ok) < 1e-6:
            return ok
    raise HTTPException(400, "alpha must be one of " + ", ".join(f"{x:.2f}" for x in CONFORMAL_ALPHAS))


IMMUTABLE_CACHE = "public, max-age=31536000, immutable"
HASHED_ASSETS = {"style.css": "text/css; charset=utf-8", "app.js": "text/javascript; charset=utf-8"}


def load_hashed_assets(static_dir: Path) -> dict[str, tuple[bytes, str, str]]:
    """Read the front-end assets once and return {name: (bytes, media type, sha256[:8])}."""
    out = {}
    for name, media_type in HASHED_ASSETS.items():
        body = (Path(static_dir) / name).read_bytes()
        out[name] = (body, media_type, hashlib.sha256(body).hexdigest()[:8])
    return out


_CF_TOKEN_RE = re.compile(r"^[A-Za-z0-9]{16,64}$")


def render_index_html(
    html: str,
    assets: dict[str, tuple[bytes, str, str]],
    cf_analytics_token: str = "",
) -> str:
    """Point index.html at content-hashed assets and optionally inject Cloudflare Web Analytics."""
    html = html.replace('href="style.css"', f'href="style.css?v={assets["style.css"][2]}"')
    html = html.replace('src="app.js"', f'src="app.js?v={assets["app.js"][2]}"')
    tok = (cf_analytics_token or "").strip()
    if tok and _CF_TOKEN_RE.match(tok):
        tag = (
            '<script defer src="https://static.cloudflareinsights.com/beacon.min.js" '
            f'data-cf-beacon=\'{{"token": "{tok}"}}\'></script>\n</head>'
        )
        html = html.replace("</head>", tag, 1)
    return html


class UsageStats:
    """Privacy-preserving aggregate load and traffic counters (zero query IDs, sequences, or IPs)."""

    def __init__(self, max_latencies: int = 500, max_hours: int = 72, max_referrers: int = 64):
        self._lock = threading.Lock()
        self._started_wall = time.time()
        self._started_mono = time.monotonic()
        self._max_lat = max_latencies
        self._max_hours = max_hours
        self._max_refs = max_referrers
        self._totals = {
            "page_views": 0,
            "searches": 0,
            "alignments": 0,
            "structure_views": 0,
            "errors_4xx": 0,
            "errors_5xx": 0,
        }
        self._in_flight = {"searches": 0, "alignments": 0}
        self._by_db: dict[str, dict] = {}
        self._align_lat: collections.deque[float] = collections.deque(maxlen=max_latencies)
        self._by_hour: collections.OrderedDict[str, dict[str, int]] = collections.OrderedDict()
        self._referrers: dict[str, int] = {}

    @staticmethod
    def _hour_key() -> str:
        return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:00Z")

    def _bump_hour(self, field: str) -> None:
        hk = self._hour_key()
        row = self._by_hour.get(hk)
        if row is None:
            row = {"page_views": 0, "searches": 0, "alignments": 0}
            self._by_hour[hk] = row
            while len(self._by_hour) > self._max_hours:
                self._by_hour.popitem(last=False)
        row[field] += 1

    def _db_bucket(self, db_id: str) -> dict:
        key = (db_id or "unknown")[:48]
        b = self._by_db.get(key)
        if b is None:
            b = {
                "searches": 0,
                "errors": 0,
                "structure_views": 0,
                "latencies": collections.deque(maxlen=self._max_lat),
            }
            self._by_db[key] = b
        return b

    @staticmethod
    def _ref_host(referer: str | None) -> str:
        if not referer:
            return "direct"
        try:
            host = (urllib.parse.urlparse(referer).hostname or "").lower().strip()
        except Exception:
            host = ""
        return host[:80] if host else "direct"

    def record_page_view(self, referer: str | None) -> None:
        host = self._ref_host(referer)
        with self._lock:
            self._totals["page_views"] += 1
            self._bump_hour("page_views")
            if host in self._referrers or len(self._referrers) < self._max_refs:
                self._referrers[host] = self._referrers.get(host, 0) + 1
            else:
                self._referrers["other"] = self._referrers.get("other", 0) + 1

    def start_op(self, op: str) -> float:
        with self._lock:
            self._in_flight[op] = self._in_flight.get(op, 0) + 1
        return time.monotonic()

    def finish_search(self, db_id: str, t0: float, status: int) -> None:
        dt_ms = round((time.monotonic() - t0) * 1000.0, 1)
        with self._lock:
            self._in_flight["searches"] = max(0, self._in_flight["searches"] - 1)
            b = self._db_bucket(db_id)
            if 200 <= status < 400:
                self._totals["searches"] += 1
                self._bump_hour("searches")
                b["searches"] += 1
                b["latencies"].append(dt_ms)
            else:
                b["errors"] += 1
                if status >= 500:
                    self._totals["errors_5xx"] += 1
                else:
                    self._totals["errors_4xx"] += 1

    def finish_align(self, t0: float, status: int) -> None:
        dt_ms = round((time.monotonic() - t0) * 1000.0, 1)
        with self._lock:
            self._in_flight["alignments"] = max(0, self._in_flight["alignments"] - 1)
            if 200 <= status < 400:
                self._totals["alignments"] += 1
                self._bump_hour("alignments")
                self._align_lat.append(dt_ms)
            elif status >= 500:
                self._totals["errors_5xx"] += 1
            else:
                self._totals["errors_4xx"] += 1

    def record_structure_view(self, db_id: str) -> None:
        with self._lock:
            self._totals["structure_views"] += 1
            self._db_bucket(db_id)["structure_views"] += 1

    @staticmethod
    def _summarize_lat(vals: collections.deque[float]) -> dict:
        if not vals:
            return {"n": 0, "p50_ms": None, "p95_ms": None, "max_ms": None}
        s = sorted(vals)
        n = len(s)
        return {
            "n": n,
            "p50_ms": s[int(0.50 * (n - 1))],
            "p95_ms": s[int(0.95 * (n - 1))],
            "max_ms": s[-1],
        }

    def snapshot(self) -> dict:
        with self._lock:
            by_db = {
                k: {
                    "searches": v["searches"],
                    "errors": v["errors"],
                    "structure_views": v["structure_views"],
                    "latency": self._summarize_lat(v["latencies"]),
                }
                for k, v in sorted(self._by_db.items())
            }
            refs = sorted(self._referrers.items(), key=lambda kv: (-kv[1], kv[0]))[:20]
            return {
                "started_at_utc": datetime.datetime.fromtimestamp(
                    self._started_wall, tz=datetime.timezone.utc
                ).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "uptime_s": round(time.monotonic() - self._started_mono, 1),
                "in_flight": dict(self._in_flight),
                "totals": dict(self._totals),
                "by_db": by_db,
                "align_latency": self._summarize_lat(self._align_lat),
                "by_hour_utc": [{"hour": h, **c} for h, c in self._by_hour.items()],
                "referrer_hosts": dict(refs),
            }


def afdb_fetch_error(af_id: str, exc: Exception) -> str:
    acc = af_id.strip().upper()
    if isinstance(exc, urllib.error.HTTPError) and exc.code == 404:
        return f"No AlphaFold DB model was found for UniProt accession {acc}. Check the accession."
    return f"Could not download the AlphaFold DB model for {acc} right now. Check the accession or try again shortly."


class SlidingWindowLimiter:
    """Thread-safe per-IP sliding-window rate limiter (no external Redis needed)."""

    def __init__(self, max_requests: int, window_seconds: float = 60.0):
        self.max_requests = max_requests
        self.window = window_seconds
        self._hits: dict[str, collections.deque[float]] = {}
        self._lock = threading.Lock()

    def check(self, key: str) -> tuple[bool, int]:
        if self.max_requests <= 0:
            return True, 0
        now = time.monotonic()
        cutoff = now - self.window
        with self._lock:
            dq = self._hits.get(key)
            if dq is None:
                dq = collections.deque()
                self._hits[key] = dq
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= self.max_requests:
                retry = max(1, int(self.window - (now - dq[0])) + 1)
                return False, retry
            dq.append(now)
            if len(self._hits) > 10_000:
                stale = [k for k, v in self._hits.items() if not v or v[-1] <= cutoff]
                for k in stale:
                    del self._hits[k]
            return True, 0


def _client_ip(request: Request, trust_proxy: bool = False, trusted_proxies: set[str] | None = None) -> str:
    direct = request.client.host if request.client else "unknown"
    if trust_proxy and (not trusted_proxies or direct in trusted_proxies):
        xff = request.headers.get("x-forwarded-for", "")
        if xff:
            parts = [p.strip() for p in xff.split(",") if p.strip()]
            if parts:
                return parts[-1]
    return direct


def _decode_upload(data: bytes, filename: str) -> tuple[str, str]:
    """Decode raw or gzipped (.pdb.gz / .cif.gz) upload with bounded decompressed size."""
    fname = filename or "upload.pdb"
    is_gz = fname.lower().endswith(".gz") or (len(data) >= 2 and data[:2] == b"\x1f\x8b")
    if is_gz:
        try:
            with gzip.GzipFile(fileobj=io.BytesIO(data), mode="rb") as gz:
                raw = gz.read(MAX_UPLOAD + 1)
        except Exception as e:
            raise HTTPException(400, f"could not decompress gzip file: {e}")
        if len(raw) > MAX_UPLOAD:
            raise HTTPException(413, "decompressed structure file is larger than 20 MB")
        if fname.lower().endswith(".gz"):
            fname = fname[:-3] or "upload.pdb"
        data = raw
    return data.decode("utf-8", "replace"), fname


class _BodyTooLarge(MultiPartException):
    """Raised when a streaming HTTP body exceeds its configured cap.

    Inheriting from MultiPartException ensures Starlette's MultiPartParser
    closes all partially spooled temporary upload files across Starlette
    0.38.x through 1.x before propagating the error.
    """


class BodyLimitMiddleware:
    """Enforce a streaming HTTP body byte cap before FastAPI spools multipart uploads."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("method") != "POST":
            await self.app(scope, receive, send)
            return
        path = scope.get("path", "")
        limit = MAX_BODY_ALIGN if path == "/api/align" else MAX_BODY_SINGLE
        for k, v in scope.get("headers", []):
            if k.lower() == b"content-length":
                try:
                    if int(v.decode()) > limit:
                        resp = JSONResponse({"detail": "request body exceeds maximum upload limit"}, status_code=413)
                        await resp(scope, receive, send)
                        return
                except ValueError:
                    pass
        seen = 0
        overflowed = False
        response_started = False

        async def limited_receive():
            nonlocal seen, overflowed
            msg = await receive()
            if msg["type"] == "http.request":
                seen += len(msg.get("body", b""))
                if seen > limit:
                    overflowed = True
                    raise _BodyTooLarge("request body exceeds maximum upload limit")
            return msg

        async def guarded_send(message):
            nonlocal response_started
            if overflowed:
                return
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, limited_receive, guarded_send)
        except _BodyTooLarge:
            overflowed = True

        if overflowed and not response_started:
            resp = JSONResponse({"detail": "request body exceeds maximum upload limit"}, status_code=413)
            await resp(scope, receive, send)


class _SlotToken:
    """Release-once wrapper around a held engine slot."""

    def __init__(self, sem: threading.BoundedSemaphore):
        self._sem = sem
        self._held = True

    def release(self) -> None:
        if self._held:
            self._held = False
            self._sem.release()


def _release_local_slot(request: Request) -> None:
    """Free the local CPU slot while waiting on a remote backend, so remote latency cannot starve local searches."""
    tok = request.scope.get("state", {}).get("zerop_slot")
    if tok is not None:
        tok.release()


class GuardMiddleware:
    """Pure ASGI auth, per-IP rate limiting, and pre-parse upload slot admission."""

    def __init__(
        self,
        app,
        *,
        engine: FastZeroPEngine,
        hashes: set[str],
        limiter: SlidingWindowLimiter,
        rpm: int,
        trust_proxy: bool,
        trusted_proxies: set[str],
        guarded_paths: set[str],
        slot_paths: set[str] | None = None,
    ):
        self.app = app
        self.engine = engine
        self.hashes = hashes
        self.limiter = limiter
        self.rpm = rpm
        self.trust_proxy = trust_proxy
        self.trusted_proxies = trusted_proxies
        self.guarded_paths = guarded_paths
        # Paths that also need a heavy engine slot. /api/chains only downloads and lists chains, so it
        # is rate-limited but never competes with searches for the bounded engine slots.
        self.slot_paths = guarded_paths if slot_paths is None else slot_paths

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        method = scope.get("method", "")
        if method == "OPTIONS":
            await self.app(scope, receive, send)
            return
        path = scope.get("path", "")
        request = Request(scope)
        if self.hashes and path.startswith("/api/") and path not in ("/api/info", "/api/databases"):
            tok = request.headers.get("x-access-token", "")
            digest = hashlib.sha256(tok.encode()).hexdigest()
            if not any(hmac.compare_digest(digest, h) for h in self.hashes):
                resp = JSONResponse({"detail": "This server needs an access key. Enter it in the header and retry."}, status_code=401)
                await resp(scope, receive, send)
                return
        if path in self.guarded_paths and method == "POST":
            ip = _client_ip(request, trust_proxy=self.trust_proxy, trusted_proxies=self.trusted_proxies)
            ok, retry = self.limiter.check(ip)
            if not ok:
                resp = JSONResponse(
                    {"detail": f"Too many requests from your network ({self.rpm} per minute). Please retry in {retry} s."},
                    status_code=429,
                    headers={"Retry-After": str(retry)},
                )
                await resp(scope, receive, send)
                return
            if path not in self.slot_paths:
                await self.app(scope, receive, send)
                return
            # Acquire bounded engine slot non-blockingly BEFORE FastAPI parses/spools multipart uploads
            # (non-blocking acquire is cancellation-safe and avoids stalling worker threads)
            acquired = self.engine.slots.acquire(blocking=False)
            if not acquired:
                resp = JSONResponse({"detail": "The server is busy with other searches. Please retry in a few seconds."}, status_code=503)
                await resp(scope, receive, send)
                return
            # Handlers that forward to a remote backend release the local slot early (see _release_local_slot)
            scope.setdefault("state", {})["zerop_slot"] = _SlotToken(self.engine.slots)
            try:
                await self.app(scope, receive, send)
            finally:
                scope["state"]["zerop_slot"].release()
            return
        await self.app(scope, receive, send)


def create_app(engine: FastZeroPEngine, static_dir: str | Path) -> FastAPI:
    app = FastAPI(title="0p Structure Search", docs_url=None, redoc_url=None, openapi_url=None)

    # Strictly optional auth (unset by default -> open public web server)
    hashes = {h.strip().lower() for h in os.environ.get("ZEROP_TOKEN_SHA256", "").split(",") if h.strip()}
    rpm = int(os.environ.get("ZEROP_RATE_LIMIT_RPM", "120"))
    # Default to direct peer IP; enable ZEROP_TRUST_PROXY=1 only behind a trusted reverse proxy
    trust_proxy = os.environ.get("ZEROP_TRUST_PROXY", "0").strip().lower() in ("1", "true", "yes")
    trusted_proxies = {p.strip() for p in os.environ.get("ZEROP_TRUSTED_PROXIES", "").split(",") if p.strip()}
    limiter = SlidingWindowLimiter(max_requests=rpm, window_seconds=60.0)
    rate_limited_paths = {"/api/search", "/api/align", "/api/chains"}
    slot_paths = {"/api/search", "/api/align"}

    # Middleware order (added inner -> outer):
    # 1. BodyLimitMiddleware (innermost, runs after auth/rate/slot admission and streams 413 on overflow)
    # 2. GuardMiddleware (auth -> rate limit -> bounded slot admission BEFORE multipart parsing)
    # 3. CORSMiddleware (outermost: handles OPTIONS preflights and adds CORS headers to 401/413/429/503)
    app.add_middleware(BodyLimitMiddleware)
    app.add_middleware(
        GuardMiddleware,
        engine=engine,
        hashes=hashes,
        limiter=limiter,
        rpm=rpm,
        trust_proxy=trust_proxy,
        trusted_proxies=trusted_proxies,
        guarded_paths=rate_limited_paths,
        slot_paths=slot_paths,
    )

    cors_raw = os.environ.get("ZEROP_CORS_ORIGINS", "*").strip()
    origins = ["*"] if cors_raw == "*" else [o.strip() for o in cors_raw.split(",") if o.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    async def fetch_text(
        file: UploadFile | None, structure_id: str, pdb_id: str, af_id: str
    ) -> tuple[str, str, str, str, str | None] | None:
        """Resolve an upload or a PDB / AlphaFold ID to (text, filename, kind, label, embedded_chain).

        ``structure_id`` is the unified input box (auto-detected); ``pdb_id`` and ``af_id`` are the
        older explicit fields, still accepted. Returns None when no structure was given.
        """
        if file is not None and file.filename:
            data = await file.read(MAX_UPLOAD + 1)
            if len(data) > MAX_UPLOAD:
                raise HTTPException(413, "file is larger than 20 MB")
            text, fname = _decode_upload(data, file.filename)
            return text, fname, "file", file.filename, None
        kind = ident = None
        embedded = None
        if structure_id.strip():
            try:
                kind, ident, embedded = classify_structure_id(structure_id)
            except ValueError as e:
                raise HTTPException(400, str(e))
            if kind == "afdb":
                ident = normalize_structure_id(structure_id)
        elif af_id.strip():
            kind, ident = "afdb", af_id.strip()
        elif pdb_id.strip():
            try:
                ident, embedded = split_pdb_input(pdb_id)
            except ValueError as e:
                raise HTTPException(400, str(e))
            kind = "pdb"
        if kind == "afdb":
            try:
                text, fname, acc = await asyncio.to_thread(engine.fetch_alphafold, ident)
            except ValueError as e:
                raise HTTPException(400, str(e))
            except Exception as e:
                raise HTTPException(400, afdb_fetch_error(ident, e))
            return text, fname, "afdb", f"AF-{acc}", None
        if kind == "pdb":
            try:
                text, fname = await asyncio.to_thread(engine.fetch_pdb, ident)
            except ValueError as e:
                raise HTTPException(400, str(e))
            except Exception as e:
                raise HTTPException(400, rcsb_fetch_error(ident, e))
            return text, fname, "pdb", ident.upper(), embedded
        return None

    async def load_slot(
        file: UploadFile | None,
        pdb_id: str,
        af_id: str,
        sid: str,
        db_id: str,
        chain: str,
        name: str,
        structure_id: str = "",
    ) -> tuple[ChainInput, dict]:
        chain = chain.strip() or None
        rdb = engine.get_remote(db_id)
        if sid.strip() and rdb is not None:
            sid_clean = sid.strip()
            if not _ID_SAFE.match(sid_clean):
                raise HTTPException(400, "invalid domain id")
            try:
                pdb_text = await asyncio.to_thread(rdb.structure_pdb, sid_clean)
                ch = await asyncio.to_thread(
                    parse_chain_text,
                    pdb_text,
                    f"{sid_clean}.pdb",
                    None,
                    name,
                    bfactor_is_plddt=(rdb.kind in ("afdb", "bfvd", "esm")),
                )
            except RemoteError as e:
                raise HTTPException(400 if e.status == 404 else e.status, e.detail)
            except ValueError as e:
                raise HTTPException(400, str(e))
            return ch, dict(kind="gallery", db=rdb.id, id=sid_clean, label=sid_clean, chain=None)
        if sid.strip():
            sid_clean = sid.strip()
            try:
                g = engine.get_gallery(db_id or None)
            except KeyError as e:
                raise HTTPException(400, str(e))
            if sid_clean not in g.records and sid_clean.lower() in g.records:
                sid_clean = sid_clean.lower()
            if sid_clean not in g.records:
                raise HTTPException(400, f"{sid_clean} is not in {g.label}")
            pdb_text = await asyncio.to_thread(g.structure_pdb, sid_clean)
            ch = await asyncio.to_thread(
                parse_chain_text, pdb_text, f"{sid_clean}.pdb", None, name, bfactor_is_plddt=False
            )
            return ch, dict(kind="gallery", db=g.id, id=sid_clean, label=sid_clean, chain=None)

        got = await fetch_text(file, structure_id, pdb_id, af_id)
        if got is None:
            raise HTTPException(400, "Provide a structure file, a PDB ID, or an AlphaFold / UniProt ID.")
        text, fname, kind, label, embedded_chain = got
        if chain is None:
            chain = embedded_chain

        chains: list[tuple[str, int]] = []
        requested_chain = chain
        try:
            chains = await asyncio.to_thread(list_chains_from_text, text, fname)
            chain = resolve_chain_id(chain, chains)
            if chain is None and len(chains) > 1:
                chain = default_chain(chains)
            bfactor_is_plddt = True if kind == "afdb" else (False if kind == "pdb" else None)
            ch = await asyncio.to_thread(
                parse_chain_text, text, fname, chain, name, bfactor_is_plddt=bfactor_is_plddt
            )
        except Exception as e:
            raise HTTPException(400, public_structure_error(e, requested_chain, chains))

        return ch, dict(
            kind=kind,
            id=label,
            label=label + (f" chain {chain}" if chain and len(chains) > 1 else ""),
            chain=chain,
            chains=[dict(id=c, n=n) for c, n in chains],
        )

    def shown(ch: ChainInput, src: dict) -> dict:
        return dict(src, pdb=ch.pdb, L=len(ch.seq))

    stats = UsageStats()
    stats_token = os.environ.get("ZEROP_STATS_TOKEN", "").strip()
    cf_token = os.environ.get("ZEROP_CF_ANALYTICS_TOKEN", "").strip()

    @app.get("/healthz")
    def healthz():
        return {"ok": True, "databases": list(engine.galleries.keys()) + list(engine.remotes.keys())}

    @app.get("/api/stats")
    def api_stats(request: Request):
        if not stats_token:
            raise HTTPException(404, "Not Found")
        auth = request.headers.get("authorization", "")
        cand = auth[7:].strip() if auth.lower().startswith("bearer ") else request.query_params.get("token", "").strip()
        if not cand or not hmac.compare_digest(cand, stats_token):
            raise HTTPException(401, "Invalid stats token")
        snap = stats.snapshot()
        snap["cf_analytics_enabled"] = bool(cf_token and _CF_TOKEN_RE.match(cf_token))
        return JSONResponse(snap, headers={"Cache-Control": "no-store"})

    def database_list() -> list[dict]:
        dbs = [
            dict(
                id=g.id,
                label=g.label,
                kind=g.kind,
                description=g.description,
                n_domains=g.n_alignable,
                default_topk=g.default_topk,
                stage1_max_k=g.stage1_max_k,
                has_sva=engine.sva_for(g) is not None,
                backend="local",
                conformal={f"{a:.2f}": conformal_operating_point(g.kind, a) for a in CONFORMAL_ALPHAS},
            )
            for g in engine.galleries.values()
        ]
        dbs += [
            dict(
                id=r.id,
                label=r.label,
                kind=r.kind,
                description=r.description,
                n_domains=r.n_alignable,
                default_topk=r.default_topk,
                has_sva=r.has_sva,
                backend="remote",
            )
            for r in engine.remotes.values()
        ]
        return dbs

    @app.get("/api/databases")
    def databases():
        return dict(default_db=engine.get_gallery(None).id, databases=database_list())

    @app.get("/api/info")
    def info():
        dbs = database_list()
        default_g = engine.get_gallery(None)
        return dict(
            engine="sw_fast_0p_mmap (int8 AVX2, zero-parameter)",
            has_tmalign=engine.has_tmalign,
            has_rescore3d=engine.has_rescore3d,
            scoring_profile=dict(vec3d=engine.vec3d, tm_fast1=engine.tm_fast1),
            max_residues=engine.max_residues,
            threads=engine.threads,
            default_db=default_g.id,
            n_domains=default_g.n_alignable,
            databases=dbs,
            auth=bool(hashes),
            rate_limit_rpm=rpm,
            conformal=dict(
                alphas=list(CONFORMAL_ALPHAS),
                default_alpha=DEFAULT_ALPHA,
                display_cap=DISPLAY_CAP,
                reference="Boger & Doudna, bioRxiv 2026, Supplementary Table S4c",
            ),
        )

    @app.post("/api/chains")
    async def chains(
        file: UploadFile | None = File(None),
        structure_id: str = Form(""),
        pdb_id: str = Form(""),
        af_id: str = Form(""),
        chain: str = Form(""),
    ):
        requested_chain = chain.strip() or None
        got = await fetch_text(file, structure_id, pdb_id, af_id)
        if got is None:
            raise HTTPException(400, "No structure provided. Enter an ID or upload a file.")
        text, fname, kind, label, embedded_chain = got
        if requested_chain is None:
            requested_chain = embedded_chain
        try:
            cs = await asyncio.to_thread(list_chains_from_text, text, fname)
        except Exception as e:
            raise HTTPException(400, public_structure_error(e))
        selected = resolve_chain_id(requested_chain, cs) if requested_chain else default_chain(cs)
        if requested_chain and selected not in [c for c, _ in cs]:
            raise HTTPException(400, public_structure_error(ValueError(f"chain {requested_chain!r} not found"), requested_chain, cs))
        return dict(chains=[dict(id=c, n=n) for c, n in cs], selected_chain=selected, kind=kind, label=label)

    @app.post("/api/search")
    async def search(
        request: Request,
        file: UploadFile | None = File(None),
        structure_id: str = Form(""),
        pdb_id: str = Form(""),
        af_id: str = Form(""),
        sid: str = Form(""),
        db: str = Form(""),
        chain: str = Form(""),
        alpha: str = Form(str(DEFAULT_ALPHA)),
        top: int = Form(DISPLAY_CAP),
        topk: int = Form(1000),
        mode: str = Form("3d"),
        exclude_self: bool = Form(True),
    ):
        # Hit count is set by conformal recall control (alpha); `top` is only a safety cap on rows
        t0 = stats.start_op("searches")
        db_name = db or (engine.get_gallery(None).id if engine.galleries else "unknown")
        status_code = 500
        try:
            alpha_v = parse_alpha(alpha)
            rdb = engine.get_remote(db)
            if rdb is not None:
                db_name = rdb.id
                top = max(1, min(int(top), DISPLAY_CAP))
                topk = max(top, min(int(topk), 2000))
                public_key = None
                if (file is None or not file.filename) and not sid.strip():
                    public_key = _public_search_key(structure_id, pdb_id, af_id, chain, mode, exclude_self, topk)
                if public_key is not None:
                    hit = await asyncio.to_thread(rdb.lookup_public_id, public_key, alpha_v, top)
                    if hit is not None:
                        _release_local_slot(request)
                        status_code = 200
                        return hit
                ch, src = await load_slot(file, pdb_id, af_id, sid, rdb.id, chain, "query", structure_id)
                exclude = src["id"] if src.get("kind") == "gallery" and src.get("db") == rdb.id and exclude_self else None
                if len(ch.seq) > engine.max_residues:
                    raise HTTPException(
                        400,
                        f"This chain has {len(ch.seq):,} residues; the limit is {engine.max_residues:,}. "
                        "Pick another chain or upload a single domain.",
                    )
                _release_local_slot(request)
                try:
                    res = await asyncio.to_thread(
                        rdb.search, ch, top, topk, exclude, mode, alpha_v, cache=(src["kind"] != "file"),
                    )
                except RemoteError as e:
                    raise HTTPException(e.status, e.detail)
                res["query"].update(shown(ch, src))
                if public_key is not None and src["kind"] != "file":
                    cache_key = rdb.search_cache_key(ch, topk, exclude, mode)
                    rdb.bind_public_id(public_key, cache_key, query=res["query"])
                status_code = 200
                return res
            try:
                g = engine.get_gallery(db or None)
                db_name = g.id
            except KeyError as e:
                raise HTTPException(400, str(e))
            top = max(1, min(int(top), DISPLAY_CAP))
            public_key = None
            if (file is None or not file.filename) and not sid.strip():
                public_key = _public_search_key(structure_id, pdb_id, af_id, chain, mode, exclude_self, topk)
            if public_key is not None:
                hit = await asyncio.to_thread(engine.lookup_public_id, g.id, public_key, alpha_v, top)
                if hit is not None:
                    _release_local_slot(request)
                    status_code = 200
                    return hit
            ch, src = await load_slot(file, pdb_id, af_id, sid, g.id, chain, "query", structure_id)
            exclude = src["id"] if src.get("kind") == "gallery" and src.get("db") == g.id and exclude_self else None
            try:
                res = await asyncio.to_thread(
                    engine.search, ch, g.id, top, None, exclude, mode, False, alpha_v, cache=(src["kind"] != "file"),
                )
            except ValueError as e:
                raise HTTPException(400, str(e))
            res["query"].update(shown(ch, src))
            if public_key is not None and src["kind"] != "file":
                cache_key = engine.search_cache_key(ch, g.id, top, exclude, mode)
                engine.bind_public_id(g.id, public_key, cache_key, query=res["query"])
            status_code = 200
            return res
        except HTTPException as e:
            status_code = e.status_code
            raise
        finally:
            stats.finish_search(db_name, t0, status_code)

    @app.post("/api/align")
    async def align(
        file_a: UploadFile | None = File(None),
        structure_id_a: str = Form(""),
        pdb_id_a: str = Form(""),
        af_id_a: str = Form(""),
        sid_a: str = Form(""),
        db_a: str = Form(""),
        chain_a: str = Form(""),
        file_b: UploadFile | None = File(None),
        structure_id_b: str = Form(""),
        pdb_id_b: str = Form(""),
        af_id_b: str = Form(""),
        sid_b: str = Form(""),
        db_b: str = Form(""),
        chain_b: str = Form(""),
        mode: str = Form("3d"),
    ):
        t0 = stats.start_op("alignments")
        status_code = 500
        try:
            a, sa = await load_slot(file_a, pdb_id_a, af_id_a, sid_a, db_a, chain_a, "A", structure_id_a)
            b, sb = await load_slot(file_b, pdb_id_b, af_id_b, sid_b, db_b, chain_b, "B", structure_id_b)
            try:
                res = await asyncio.to_thread(engine.align, a, b, mode, False)
            except ValueError as e:
                raise HTTPException(400, str(e))
            res["query"].update(shown(a, sa))
            res["target"].update(shown(b, sb))
            status_code = 200
            return res
        except HTTPException as e:
            status_code = e.status_code
            raise
        finally:
            stats.finish_align(t0, status_code)

    @app.get("/api/structure/{db_id}/{sid}")
    async def structure(db_id: str, sid: str):
        if not _ID_SAFE.match(sid):
            raise HTTPException(400, "invalid domain id")
        rdb = engine.get_remote(db_id)
        if rdb is not None:
            try:
                pdb = await asyncio.to_thread(rdb.structure_pdb, sid)
                stats.record_structure_view(rdb.id)
                return PlainTextResponse(pdb)
            except RemoteError as e:
                raise HTTPException(e.status, "unknown domain" if e.status == 404 else e.detail)
        try:
            g = engine.get_gallery(db_id)
            pdb = await asyncio.to_thread(g.structure_pdb, sid)
            stats.record_structure_view(g.id)
            return PlainTextResponse(pdb)
        except KeyError:
            raise HTTPException(404, "unknown domain")

    @app.get("/api/autocomplete")
    @app.get("/api/domains")
    async def domains(db: str = "", q: str = "", limit: int = 12):
        rdb = engine.get_remote(db)
        if rdb is not None:
            try:
                return await asyncio.to_thread(rdb.search_domains, q, min(max(1, limit), 50))
            except RemoteError as e:
                raise HTTPException(e.status, e.detail)
        try:
            g = engine.get_gallery(db or None)
        except KeyError as e:
            raise HTTPException(400, str(e))
        return await asyncio.to_thread(g.search_domains, q, min(max(1, limit), 50))

    static_dir = Path(static_dir)
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    # Content-hashed cache busting: index.html is never cached and points at style.css?v=<sha8> /
    # app.js?v=<sha8>, so browsers keep each asset version forever and pick up a new one at once.
    assets = load_hashed_assets(static_dir)
    index_html = render_index_html((static_dir / "index.html").read_text(), assets, cf_analytics_token=cf_token)

    def asset_response(name: str, request: Request) -> Response:
        body, media_type, sha8 = assets[name]
        cache = IMMUTABLE_CACHE if request.query_params.get("v") == sha8 else "no-cache"
        return Response(body, media_type=media_type, headers={"Cache-Control": cache, "ETag": f'"{sha8}"'})

    @app.get("/style.css")
    def root_css(request: Request):
        return asset_response("style.css", request)

    @app.get("/app.js")
    def root_js(request: Request):
        return asset_response("app.js", request)

    @app.get("/")
    def index(request: Request):
        stats.record_page_view(request.headers.get("referer"))
        return HTMLResponse(index_html, headers={"Cache-Control": "no-cache"})

    return app


def create_app_from_env() -> FastAPI:
    here = Path(__file__).resolve().parent
    cfg_path = Path(os.environ.get("ZEROP_DB_CONFIG", str(here / "databases.json")))
    if not cfg_path.exists():
        raise RuntimeError(f"Database config not found: {cfg_path}. Run webapp/build_meta.py or set ZEROP_DB_CONFIG.")
    specs = json.loads(cfg_path.read_text())
    def resolve_config_path(value: str | None, key: str) -> str | None:
        if not value or Path(value).is_absolute():
            return value
        rel = Path(value)
        repoish_root = cfg_path.parent.parent.parent
        candidates = [Path.cwd() / rel, cfg_path.parent / rel, repoish_root / rel]
        for cand in candidates:
            if key == "prefix" and Path(str(cand) + ".meta").exists():
                return str(cand)
            if key != "prefix" and cand.exists():
                return str(cand)
        return str(candidates[0])

    for spec in specs:
        for key in ("prefix", "meta_json", "structures_zip"):
            if key in spec:
                spec[key] = resolve_config_path(spec[key], key)

    binary = Path(os.environ.get("ZEROP_BINARY", str(here.parent / "bin" / "sw_fast_0p_mmap")))
    if not binary.exists():
        binary = here.parent / "bin" / "sw_fast_0p_mmap"
    threads = int(os.environ.get("ZEROP_THREADS", str(min(os.cpu_count() or 4, 8))))
    max_par = int(os.environ.get("ZEROP_MAX_PARALLEL", "2"))
    # Scalar 3D by default. MIT builds serve SVA probabilities with or without ZEROP_VEC3D;
    # legacy TM-align builds serve them only for the paper scalar 2-pass profile.
    vec3d = os.environ.get("ZEROP_VEC3D", "0").strip().lower() in ("1", "true", "yes")
    tm_fast1 = os.environ.get("ZEROP_TM_FAST1", "0").strip().lower() in ("1", "true", "yes")
    max_res = int(os.environ.get("ZEROP_MAX_RESIDUES", "2500"))
    engine = FastZeroPEngine(
        specs,
        binary,
        threads=threads,
        max_parallel=max_par,
        vec3d=vec3d,
        tm_fast1=tm_fast1,
        max_residues=max_res,
    )
    return create_app(engine, here / "static")


# Lazy ASGI entrypoint for `uvicorn webapp.server:app`
def __getattr__(name: str):
    if name == "app":
        return create_app_from_env()
    raise AttributeError(name)
