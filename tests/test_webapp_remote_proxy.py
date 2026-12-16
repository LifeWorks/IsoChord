"""Remote-database proxy in webapp/server.py, tested against an in-process HTTP upstream.

Local searches run on a mini gallery built from tests/data/*.ent, so the test needs the
sw_fast_0p_mmap binary ($ZEROP_BINARY, build_tm/bin/ or bin/). Set ZEROP_TEST_DB_CONFIG to a
real databases.json (SCOPe40 / CATH S40) to also check full-size local searches.
"""
from __future__ import annotations

import asyncio
import gzip
import json
import os
import random
import subprocess
import threading
import time
import zlib
from concurrent.futures import Future
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

fastapi = pytest.importorskip("fastapi")
httpx = pytest.importorskip("httpx")

from fastapi import FastAPI, Request  # noqa: E402
from fastapi.responses import JSONResponse, PlainTextResponse  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from zerop import io as zio  # noqa: E402
from zerop.search import featurize_files  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).resolve().parent / "data"
PDBS = sorted(DATA.glob("*.ent"))
TOKEN = "test-remote-token-123"


def _find_binary() -> Path | None:
    for cand in (os.environ.get("ZEROP_BINARY"), ROOT / "build_tm" / "bin" / "sw_fast_0p_mmap",
                 ROOT / "bin" / "sw_fast_0p_mmap"):
        if cand and Path(cand).is_file():
            return Path(cand)
    return None


BINARY = _find_binary()


# --------------------------------------------------------------------------- mock upstream
class Upstream:
    url = "http://backend.example.test"

    def __init__(self):
        self.calls: list[dict] = []
        self.mode = "ok"            # ok | unauthorized | slow | block | bad_json
        self.release = threading.Event()
        self.entered = threading.Event()
        app = FastAPI()

        def auth_ok(request: Request) -> bool:
            return request.headers.get("authorization") == f"Bearer {TOKEN}"

        @app.post("/api/search")
        async def search(request: Request):
            body = await request.json()
            self.calls.append(dict(path="/api/search", auth=request.headers.get("authorization"), body=body))
            if self.mode == "unauthorized" or not auth_ok(request):
                return JSONResponse({"detail": "bad token"}, status_code=401)
            if self.mode == "slow":
                await asyncio.sleep(3.0)
            if self.mode == "block":
                self.entered.set()
                while not self.release.is_set():
                    await asyncio.sleep(0.02)
            if self.mode == "bad_json":
                return PlainTextResponse("not json")
            return {
                "db": body["db"],
                "db_label": "upstream label",
                "db_kind": "afdb",
                "hits": [{
                    "rank": 1, "sid": "AF-P00001-F1", "L": 120, "score": 42.0, "lddt": 0.8,
                    "approx_tm": 0.7, "aligned": 100, "identity": 0.3, "path": [[0, 0], [1, 1]],
                    "aln": {"q": "AA", "m": "||", "t": "AA"}, "superposition": None,
                    "sccs": "", "pdb": "", "region": "", "cl": "", "fold": "", "superfamily": "",
                    "family": "", "protein": "AF-P00001-F1", "species": "",
                }],
                "searched": 2026453,
                "stage1_topk": body["topk"],
                "mode": body["mode"],
                "scoring_profile": {"vec3d": False, "tm_fast1": False, "sva_applied": False},
                "seconds": 0.1,
                "timing_ms": {"featurize": 1.0, "stage1": 1.0, "stage2": 1.0, "kernel": 1.0, "total": 3.0},
                "query": {"L": 5, "seq": "AAAAA", "labels": ["1"]},
                "conformal": {
                    "alpha": body["alpha"],
                    "by_alpha": {
                        a: {
                            "alpha": float(a), "sids": ["AF-P00001-F1"], "n_stage1": 1,
                            "n_high_confidence": 1, "selection": "confident",
                        }
                        for a in ("0.10", "0.20")
                    },
                },
            }

        @app.get("/api/structure/{db}/{sid}")
        def structure(db: str, sid: str, request: Request):
            self.calls.append(dict(path=f"/api/structure/{db}/{sid}", auth=request.headers.get("authorization")))
            if not auth_ok(request):
                return JSONResponse({"detail": "bad token"}, status_code=401)
            if sid == "missing":
                return JSONResponse({"detail": "unknown domain"}, status_code=404)
            return PlainTextResponse(PDBS[0].read_text())

        @app.get("/api/domains")
        def domains(db: str, q: str, limit: int, request: Request):
            self.calls.append(dict(path="/api/domains", auth=request.headers.get("authorization"), q=q, db=db))
            if not auth_ok(request):
                return JSONResponse({"detail": "bad token"}, status_code=401)
            return [{"sid": f"AF-{q.upper()}-F1", "sccs": "", "protein": "x", "L": 99}]

        self.app = app

    def pool_request(self, pool, method: str, path: str, *, headers: dict, body: bytes | None = None,
                     timeout: float, max_wire_bytes: int):
        from webapp.engine import _WireResponse

        if pool.base_url != self.url:
            raise ConnectionRefusedError("connection refused")

        async def send():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app)) as client:
                return await asyncio.wait_for(
                    client.request(method, self.url + path, headers=headers, content=body),
                    timeout,
                )

        try:
            res = asyncio.run(send())
        except asyncio.TimeoutError as exc:
            raise TimeoutError("upstream timed out") from exc
        return _WireResponse(res.status_code, res.reason_phrase, list(res.headers.items()), res.content)


# --------------------------------------------------------------------------- wire-level HTTP server
class _WireHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def setup(self):
        super().setup()
        with self.server.lock:
            self.server.connections += 1

    def log_message(self, fmt, *args):
        pass

    def do_GET(self):
        with self.server.lock:
            self.server.requests.append((self.path, self.headers.get("Accept-Encoding")))
            count = len(self.server.requests)
        payload = {"ok": True, "path": self.path, "request_n": count, "blob": "abcdef" * 512}
        raw = json.dumps(payload, separators=(",", ":")).encode()
        gzipped = self.path == "/gzip"
        if gzipped:
            raw = gzip.compress(raw)
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        if gzipped:
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)
        if self.path == "/drop":
            # Close without advertising Connection: close, emulating an idle-timeout race.
            self.close_connection = True


@pytest.fixture()
def wire_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _WireHandler)
    server.daemon_threads = True
    server.lock = threading.Lock()
    server.requests = []
    server.connections = 0
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


# --------------------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def mini_db(tmp_path_factory) -> Path:
    if BINARY is None:
        pytest.skip("sw_fast_0p_mmap not built")
    td = tmp_path_factory.mktemp("minidb")
    entries = featurize_files(PDBS, workers=1)
    raw = zio.write_set(td / "src", entries, require_tier0=True)
    prefix = td / "mini"
    subprocess.run([str(BINARY), "createdb", str(raw["coords"]), str(raw["feat"]), str(raw["tier0"]), str(prefix)],
                   check=True, capture_output=True)
    return prefix


@pytest.fixture()
def upstream(monkeypatch):
    from webapp import engine as web_engine

    u = Upstream()

    def request(pool, method, path, **kwargs):
        return u.pool_request(pool, method, path, **kwargs)

    monkeypatch.setattr(web_engine._KeepAliveHTTPPool, "request", request)
    yield u
    u.release.set()


def _make_client(mini_db: Path, upstream: Upstream, *, timeout: float = 30, max_parallel: int = 2,
                 remote_url: str | None = None) -> TestClient:
    from webapp.engine import FastZeroPEngine
    from webapp.server import create_app

    specs = [
        dict(id="mini", label="Mini (5)", kind="scope", default=True, prefix=str(mini_db), default_topk=5),
        dict(id="remote_db", label="Remote DB (2.0M)", kind="afdb", remote_url=remote_url or upstream.url,
             remote_token_env="ZEROP_TEST_REMOTE_TOKEN", remote_db="upstream_db", n_domains=2026453,
             remote_timeout_s=timeout),
    ]
    engine = FastZeroPEngine(specs, BINARY, threads=2, max_parallel=max_parallel)
    return TestClient(create_app(engine, ROOT / "webapp" / "static"))


@pytest.fixture()
def client(mini_db, upstream, monkeypatch):
    monkeypatch.setenv("ZEROP_TEST_REMOTE_TOKEN", TOKEN)
    monkeypatch.setenv("ZEROP_RATE_LIMIT_RPM", "0")
    upstream.mode = "ok"
    upstream.calls.clear()
    return _make_client(mini_db, upstream)


def _upload(path: Path):
    return {"file": (path.name, path.read_bytes(), "chemical/x-pdb")}


def _direct_remote_chain(pdb: str | None = None):
    import numpy as np
    from webapp.engine import ChainInput

    text = pdb or "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 50.00           C  \nEND\n"
    seq = "AAAAA"
    return ChainInput(
        name="query",
        bb=np.zeros((len(seq), 3, 3), dtype=np.float32),
        seq=seq,
        seg=np.zeros(len(seq), dtype=np.int32),
        pdb=text,
        labels=[str(i) for i in range(1, len(seq) + 1)],
    )


def _remote_search_payload() -> dict:
    return dict(
        db="upstream_db",
        db_label="upstream label",
        db_kind="afdb",
        hits=[dict(rank=1, sid="AF-P00001-F1", score=42.0, p_fold=0.9)],
        searched=1,
        stage1_topk=20,
        mode="3d",
        seconds=2.5,
        timing_ms={"kernel": 2400.0, "total": 2500.0},
        query={},
    )


def _direct_remote_db(monkeypatch, side_effect=None, **spec):
    from unittest.mock import Mock
    from webapp.engine import RemoteDatabase

    rdb = RemoteDatabase(dict(
        id="remote_db",
        label="Remote DB",
        kind="afdb",
        remote_url="http://127.0.0.1:9",
        remote_db="upstream_db",
        **spec,
    ))
    request = Mock(side_effect=side_effect)
    if side_effect is not None:
        monkeypatch.setattr(rdb, "_request", request)
    return rdb, request


# --------------------------------------------------------------------------- tests
def test_remote_search_memory_cache_repeated_query(monkeypatch):
    def ok(*args, **kwargs):
        return _remote_search_payload()

    rdb, request = _direct_remote_db(monkeypatch, ok)
    ch = _direct_remote_chain()
    res1 = rdb.search(ch, 10, 20, None, "3d", alpha=0.10)
    assert request.call_count == 1
    assert res1["cached"] is False

    res1["query"].update(kind="file", pdb="mutated")
    res2 = rdb.search(ch, 10, 20, None, "3d", alpha=0.10)
    assert request.call_count == 1
    assert res2 is not res1
    assert res2["cached"] is True
    assert res2["seconds"] == 0.0
    assert 0.0 <= res2["timing_ms"]["total"] < 2500.0
    assert "kind" not in res2["query"] and "pdb" not in res2["query"]

    res2["query"]["kind"] = "file"
    res3 = rdb.search(ch, 10, 20, None, "3d", alpha=0.10)
    assert request.call_count == 1
    assert res3["cached"] is True and "kind" not in res3["query"]


@pytest.mark.parametrize("change", ["alpha", "query", "name", "mode", "exclude", "topk"])
def test_remote_search_memory_cache_key_bypasses(monkeypatch, change):
    def ok(*args, **kwargs):
        return _remote_search_payload()

    rdb, request = _direct_remote_db(monkeypatch, ok)
    ch = _direct_remote_chain()
    kwargs = dict(qchain=ch, top=10, topk=20, exclude=None, mode="3d", alpha=0.10)
    rdb.search(**kwargs)
    assert request.call_count == 1
    if change == "alpha":
        kwargs["alpha"] = 0.20
    elif change == "query":
        kwargs["qchain"] = _direct_remote_chain(ch.pdb.replace("0.000", "1.000", 1))
    elif change == "name":
        ch.name = "other"
    else:
        kwargs[change] = {"mode": "1d", "exclude": "AF-P00001-F1", "topk": 21}[change]
    rdb.search(**kwargs)
    assert request.call_count == 2
    assert rdb.search(**kwargs)["cached"] is True
    assert request.call_count == 2


def test_remote_search_memory_cache_never_stores_errors(monkeypatch):
    from webapp.engine import RemoteError

    errors = [RemoteError(502, "backend error (HTTP 500)"), RemoteError(400, "rejected the request")]

    def flaky(*args, **kwargs):
        if errors:
            raise errors.pop(0)
        return _remote_search_payload()

    rdb, request = _direct_remote_db(monkeypatch, flaky)
    ch = _direct_remote_chain()
    with pytest.raises(RemoteError) as e500:
        rdb.search(ch, 10, 20, None, "3d", alpha=0.10)
    assert e500.value.status == 502 and request.call_count == 1
    with pytest.raises(RemoteError) as e400:
        rdb.search(ch, 10, 20, None, "3d", alpha=0.10)
    assert e400.value.status == 400 and request.call_count == 2

    res = rdb.search(ch, 10, 20, None, "3d", alpha=0.10)
    assert request.call_count == 3 and res["cached"] is False
    again = rdb.search(ch, 10, 20, None, "3d", alpha=0.10)
    assert request.call_count == 3 and again["cached"] is True


def test_remote_structure_pdb_memory_cache(monkeypatch):
    text = "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 50.00           C  \nEND\n"

    def ok(*args, **kwargs):
        return text

    rdb, request = _direct_remote_db(monkeypatch, ok)
    assert rdb.structure_pdb("AF-P00001-F1") == text
    assert rdb.structure_pdb("AF-P00001-F1") == text
    assert request.call_count == 1


def test_remote_structure_pdb_memory_cache_never_stores_errors(monkeypatch):
    from webapp.engine import RemoteError

    text = "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 50.00           C  \nEND\n"
    errors = [RemoteError(404, "unknown domain")]

    def flaky(*args, **kwargs):
        if errors:
            raise errors.pop(0)
        return text

    rdb, request = _direct_remote_db(monkeypatch, flaky)
    with pytest.raises(RemoteError):
        rdb.structure_pdb("missing")
    assert request.call_count == 1
    assert rdb.structure_pdb("missing") == text
    assert request.call_count == 2
    assert rdb.structure_pdb("missing") == text
    assert request.call_count == 2


def _observe_followers(monkeypatch, count):
    from webapp import engine

    ready = threading.Event()
    lock = threading.Lock()

    class ObservedFuture(Future):
        def result(self, timeout=None):
            nonlocal count
            with lock:
                count -= 1
                if count == 0:
                    ready.set()
            return super().result(timeout=5)

    monkeypatch.setattr(engine, "Future", ObservedFuture)
    return ready


def _start_requests(count, call):
    barrier = threading.Barrier(count)
    results = [Future() for _ in range(count)]

    def run(index):
        try:
            barrier.wait(timeout=5)
            results[index].set_result(call(index))
        except BaseException as exc:
            results[index].set_exception(exc)

    for index in range(count):
        threading.Thread(target=run, args=(index,), daemon=True).start()
    return results


def _wire_response(payload, *, status: int = 200, reason: str = "OK"):
    from webapp.engine import _WireResponse

    if isinstance(payload, bytes):
        body = payload
        content_type = "text/plain"
    else:
        body = json.dumps(payload).encode()
        content_type = "application/json"
    return _WireResponse(status, reason, [("content-type", content_type)], body)


def _mock_remote_http(monkeypatch, handler):
    from unittest.mock import Mock
    from webapp import engine as web_engine

    def call(method, path, *, headers, body=None, timeout, max_wire_bytes):
        return handler(method, path, headers=headers, body=body, timeout=timeout)

    request = Mock(side_effect=call)
    monkeypatch.setattr(web_engine._KeepAliveHTTPPool, "request", request)
    return request


def test_remote_gzip_response_is_decoded(wire_server):
    from webapp.engine import RemoteDatabase

    rdb = RemoteDatabase(dict(
        id="remote_db", label="Remote DB", kind="afdb",
        remote_url=f"http://127.0.0.1:{wire_server.server_port}", remote_db="upstream_db",
    ))
    expected = {"ok": True, "path": "/gzip", "request_n": 1, "blob": "abcdef" * 512}
    assert rdb._request("GET", "/gzip", timeout=2) == expected
    assert wire_server.requests == [("/gzip", "gzip")]


def test_remote_gzip_response_cap_is_applied_after_decompression(monkeypatch):
    from webapp.engine import RemoteDatabase, RemoteError, _WireResponse

    rdb = RemoteDatabase(dict(
        id="remote_db", label="Remote DB", kind="afdb",
        remote_url="http://127.0.0.1:9", remote_db="upstream_db",
    ))
    payload = json.dumps({"blob": "x" * 8192}, separators=(",", ":")).encode()
    wire = _WireResponse(
        200, "OK", [("content-type", "application/json"), ("content-encoding", "gzip")], gzip.compress(payload),
    )

    def request(method, path, **kwargs):
        return wire

    monkeypatch.setattr(rdb._http, "request", request)
    monkeypatch.setattr(rdb, "MAX_RESPONSE_BYTES", 1024)
    with pytest.raises(RemoteError, match="response is too large") as exc:
        rdb._request("GET", "/api/search", timeout=2)
    assert exc.value.status == 502


def test_remote_keep_alive_reuses_connection_and_retries_stale_socket(wire_server):
    from webapp.engine import RemoteDatabase

    rdb = RemoteDatabase(dict(
        id="remote_db", label="Remote DB", kind="afdb",
        remote_url=f"http://127.0.0.1:{wire_server.server_port}", remote_db="upstream_db",
    ))
    assert rdb._request("GET", "/one", timeout=2)["path"] == "/one"
    assert rdb._request("GET", "/two", timeout=2)["path"] == "/two"
    assert wire_server.connections == 1
    assert wire_server.requests == [("/one", "gzip"), ("/two", "gzip")]

    assert rdb._request("GET", "/drop", timeout=2)["path"] == "/drop"
    assert wire_server.connections == 1
    assert rdb._request("GET", "/after-drop", timeout=2)["path"] == "/after-drop"
    assert wire_server.connections == 2
    assert [path for path, _ in wire_server.requests] == ["/one", "/two", "/drop", "/after-drop"]

    assert rdb._request("GET", "/after-drop-2", timeout=2)["path"] == "/after-drop-2"
    assert wire_server.connections == 2


@pytest.mark.parametrize(("limit", "alpha"), [("0", 0.10), ("128", 0.10), ("128", 0.20)])
def test_remote_search_single_flight(monkeypatch, limit, alpha):
    monkeypatch.setenv("ZEROP_REMOTE_SEARCH_CACHE_MB", limit)
    followers = _observe_followers(monkeypatch, 7)

    def respond(method, path, *, body, **kwargs):
        assert method == "POST" and path == "/api/search"
        assert json.loads(body)["alpha"] == alpha
        assert followers.wait(5)
        time.sleep(0.1)
        return _wire_response(_remote_search_payload())

    post = _mock_remote_http(monkeypatch, respond)
    rdb, _ = _direct_remote_db(monkeypatch)
    ch = _direct_remote_chain()

    def search(_):
        return rdb.search(ch, 10, 20, None, "3d", alpha)

    results = [future.result(timeout=10) for future in _start_requests(8, search)]
    assert post.call_count == 1
    assert sum(result["cached"] for result in results) == 7
    for result in results:
        assert result["hits"][0]["sid"] == "AF-P00001-F1"
        assert result["query"]["labels"][0] == "1"
        assert result["timing_ms"]["kernel"] == 2400.0
        result["hits"][0]["sid"] = "changed"
        result["query"]["labels"][0] = "changed"
        result["timing_ms"]["kernel"] = -1
    again = search(0)
    assert again["cached"] == (limit != "0")
    assert again["hits"][0]["sid"] == "AF-P00001-F1"
    assert again["query"]["labels"][0] == "1"
    assert again["timing_ms"]["kernel"] == 2400.0
    assert post.call_count == (2 if limit == "0" else 1)


def test_remote_uncached_searches_bypass_retention_and_single_flight(monkeypatch):
    entered = threading.Barrier(2)

    def respond(method, path, *, body, timeout):
        payload = _remote_search_payload()
        if body.get("no_cache") is True:
            entered.wait(timeout=5)
            payload["hits"][0]["sid"] = "upload-hit"
        return payload

    rdb, request = _direct_remote_db(monkeypatch, respond)
    ch = _direct_remote_chain()

    def search(cache):
        return rdb.search(ch, 10, 20, None, "3d", cache=cache)

    for public_cached in (False, True):
        uploads = _start_requests(2, lambda _: search(False))
        for future in uploads:
            result = future.result(timeout=10)
            assert result["hits"][0]["sid"] == "upload-hit"
            assert result["cached"] is False
        public = search(True)
        assert public["hits"][0]["sid"] == "AF-P00001-F1"
        assert public["cached"] is public_cached

    assert ["no_cache" in call.kwargs["body"] for call in request.call_args_list] == [True, True, False, True, True]


def test_remote_search_single_flight_reselects_alpha_and_top(monkeypatch):
    followers = _observe_followers(monkeypatch, 7)
    wide = ["first", "borderline"]
    focused = ["focused", "first"]

    def respond(method, path, *, body, timeout):
        from webapp.engine import DISPLAY_CAP

        assert followers.wait(5)
        assert body["alpha"] in (0.10, 0.20) and body["top"] == DISPLAY_CAP and body["topk"] == 20
        payload = _remote_search_payload()
        payload.update(
            hits=[
                dict(sid="first", rank=1, p_fold=0.9, conformal_pass_by_alpha={"0.10": True, "0.20": True}),
                dict(sid="borderline", rank=2, p_fold=0.3, conformal_pass_by_alpha={"0.10": True, "0.20": False}),
            ],
            extra_hits=[dict(sid="focused", p_fold=0.8, conformal_pass_by_alpha={"0.10": False, "0.20": True})],
            conformal=dict(alpha=0.10, by_alpha={
                "0.10": dict(alpha=0.10, sids=wide, n_stage1=25, n_high_confidence=1, selection="confident_borderline"),
                "0.20": dict(alpha=0.20, sids=focused, n_stage1=12, n_high_confidence=2, selection="confident"),
            }),
        )
        if body["alpha"] == 0.20:
            first, borderline = payload["hits"]
            focus, = payload["extra_hits"]
            payload.update(hits=[dict(focus, rank=1), dict(first, rank=2)], extra_hits=[borderline])
            payload["conformal"]["alpha"] = 0.20
        return payload

    rdb, post = _direct_remote_db(monkeypatch, respond)
    ch = _direct_remote_chain()
    settings = [(1, 0.10), (2, 0.10), (1, 0.20), (2, 0.20)] * 2

    def search(index):
        top, alpha = settings[index]
        return rdb.search(ch, top, "20", "" if index % 2 else None, "3d", alpha)

    results = [future.result(timeout=10) for future in _start_requests(8, search)]
    for (top, alpha), result in zip(settings, results):
        sids, alternate, stage1 = (wide, focused, 25) if alpha == 0.10 else (focused, wide, 12)
        assert [h["sid"] for h in result["hits"]] == sids[:top]
        assert [h["rank"] for h in result["hits"]] == list(range(1, top + 1))
        assert [h["sid"] for h in result["extra_hits"]] == [sid for sid in alternate[:top] if sid not in sids[:top]]
        assert all(h["conformal_pass"] for h in result["hits"])
        cp = result["conformal"]
        assert (cp["alpha"], cp["n_shown"], cp["display_cap"], result["stage1_topk"]) == (alpha, top, top, stage1)
        assert cp["n_high_confidence"] == (1 if alpha == 0.10 else top)
        assert cp["selection"] == ("confident_borderline" if alpha == 0.10 and top == 2 else "confident")
        assert cp["by_alpha"]["0.10"]["sids"] == wide[:top]
        assert cp["by_alpha"]["0.20"]["sids"] == focused[:top]
    assert sum(result["cached"] for result in results) == 7
    assert search(1)["cached"] and search(3)["cached"]
    assert post.call_count == 1


@pytest.mark.parametrize("limit", ["0", "32"])
def test_remote_structure_single_flight(monkeypatch, limit):
    monkeypatch.setenv("ZEROP_REMOTE_STRUCT_CACHE_MB", limit)
    followers = _observe_followers(monkeypatch, 4)
    text = _direct_remote_chain().pdb

    def respond(method, path, **kwargs):
        assert method == "GET" and path == "/api/structure/upstream_db/AF-P00001-F1"
        assert followers.wait(5)
        time.sleep(0.1)
        return _wire_response(text.encode())

    get = _mock_remote_http(monkeypatch, respond)
    rdb, _ = _direct_remote_db(monkeypatch)

    def structure(_):
        return rdb.structure_pdb("AF-P00001-F1")

    assert [future.result(timeout=10) for future in _start_requests(5, structure)] == [text] * 5
    assert get.call_count == 1
    assert structure(0) == text
    assert get.call_count == (2 if limit == "0" else 1)


@pytest.mark.parametrize("operation", ["search", "structure"])
def test_remote_single_flight_propagates_http_error_and_retries(monkeypatch, operation):
    from webapp.engine import RemoteError

    followers = _observe_followers(monkeypatch, 4)
    ch = _direct_remote_chain()
    payload = json.dumps(_remote_search_payload()).encode() if operation == "search" else ch.pdb.encode()

    def flaky(method, path, **kwargs):
        if upstream.call_count == 1:
            assert followers.wait(5)
            return _wire_response(b"{}", status=503, reason="busy")
        return _wire_response(payload)

    upstream = _mock_remote_http(monkeypatch, flaky)
    rdb, _ = _direct_remote_db(monkeypatch)

    def call(_):
        if operation == "search":
            return rdb.search(ch, 10, 20, None, "3d")["hits"][0]["sid"]
        return rdb.structure_pdb("AF-P00001-F1")

    for future in _start_requests(5, call):
        with pytest.raises(RemoteError, match="backend is busy") as exc:
            future.result(timeout=10)
        assert exc.value.status == 503
    assert upstream.call_count == 1
    expected = "AF-P00001-F1" if operation == "search" else ch.pdb
    assert call(0) == expected
    assert upstream.call_count == 2
    assert call(0) == expected
    assert upstream.call_count == 2


@pytest.mark.parametrize(("values", "expected"), [
    ((None, None), (128, 32)),
    ((" 3 ", "1.5"), (3, 1.5)),
    (("0", "0"), (0, 0)),
    (("-10", "-1"), (128, 32)),
    (("invalid", "nan"), (128, 32)),
    (("inf", "1e3000"), (128, 32)),
])
def test_remote_cache_env_limits(monkeypatch, values, expected):
    for name, value in zip(("ZEROP_REMOTE_SEARCH_CACHE_MB", "ZEROP_REMOTE_STRUCT_CACHE_MB"), values):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    rdb, _ = _direct_remote_db(monkeypatch)
    assert (rdb._search_cache.max_bytes, rdb._struct_cache.max_bytes) == tuple(
        int(mb * 1024 * 1024) for mb in expected
    )


@pytest.mark.parametrize("operation", ["search", "structure"])
def test_remote_cache_charges_compressed_bytes_and_skips_oversized_entries(monkeypatch, operation):
    ch = _direct_remote_chain()
    small = ch.pdb * 32
    oversized = random.Random(0).randbytes(4096).hex()
    payload = _remote_search_payload()
    payload["query"]["pdb"] = small

    def respond(method, path, *, body=None, **kwargs):
        if method == "POST":
            result = _remote_search_payload()
            result["query"]["pdb"] = oversized if body["exclude"] == "large" else small
            return result
        return oversized if path.endswith("/large") else small

    if operation == "search":
        payload.update(db="remote_db", db_label="Remote DB", backend="remote")
        payload["hits"][0]["high_confidence"] = True
        raw = json.dumps((0.10, payload), separators=(",", ":")).encode("utf-8")
        env = "ZEROP_REMOTE_SEARCH_CACHE_MB"
    else:
        raw = small.encode("utf-8")
        env = "ZEROP_REMOTE_STRUCT_CACHE_MB"
    blob = zlib.compress(raw, level=1)
    monkeypatch.setenv(env, str(2 * len(blob) / (1024 * 1024)))

    rdb, request = _direct_remote_db(monkeypatch, respond)
    cache = rdb._search_cache if operation == "search" else rdb._struct_cache

    def call(sid):
        if operation == "search":
            return rdb.search(ch, 10, 20, sid, "3d")["query"]["pdb"]
        return rdb.structure_pdb(sid)

    assert [call(sid) for sid in ("a", "b", "a")] == [small] * 3
    assert request.call_count == 2
    assert [entry[1] for entry in cache._data.values()] == [blob, blob]
    assert cache._bytes == cache.max_bytes == 2 * len(blob)
    assert call("large") == call("large") == oversized
    assert cache._bytes == 2 * len(blob)
    assert [call(sid) for sid in ("c", "a")] == [small] * 2
    assert request.call_count == 5
    assert call("b") == small
    assert request.call_count == 6
    assert cache._bytes == 2 * len(blob)


def test_remote_search_and_structure_caches_expire_after_24_hours(monkeypatch):
    from types import SimpleNamespace
    from webapp import engine

    now = 100.0
    monkeypatch.setattr(engine, "time", SimpleNamespace(monotonic=lambda: now))
    ch = _direct_remote_chain()

    def respond(method, path, **kwargs):
        return _remote_search_payload() if method == "POST" else ch.pdb

    rdb, request = _direct_remote_db(monkeypatch, respond)

    def search():
        return rdb.search(ch, 10, 20, None, "3d")

    assert search()["cached"] is False
    assert rdb.structure_pdb("domain") == ch.pdb
    now += 86399.0
    assert search()["cached"] is True
    assert rdb.structure_pdb("domain") == ch.pdb
    assert request.call_count == 2
    now += 1.0
    assert search()["cached"] is False
    assert rdb.structure_pdb("domain") == ch.pdb
    assert request.call_count == 4
    for cache in (rdb._search_cache, rdb._struct_cache):
        assert cache.ttl_s == 86400.0
        assert len(cache._data) == 1
        assert cache._bytes == len(next(iter(cache._data.values()))[1])


@pytest.mark.parametrize("cache", [True, False])
def test_remote_index_version_change_clears_both_caches(monkeypatch, cache):
    version = None
    ch = _direct_remote_chain()

    def respond(method, path, **kwargs):
        if method == "POST":
            return dict(_remote_search_payload(), index_version=version)
        return f"structure at {version}"

    rdb, request = _direct_remote_db(monkeypatch, respond)

    def search(key, **kwargs):
        return rdb.search(ch, 10, 20, key, "3d", **kwargs)

    assert rdb.structure_pdb("domain") == "structure at None"
    assert search("first")["cached"] is False
    for version in ("v1", "", 123):
        assert search(f"key-{version}")["index_version"] == version
        assert rdb._index_version == "v1"
        assert search("first")["cached"] is True
        assert rdb.structure_pdb("domain") == "structure at None"
    assert request.call_count == 5
    version = "v2"
    assert search("new", cache=cache)["index_version"] == version
    assert rdb._index_version == version
    assert rdb._struct_cache._bytes == 0
    assert search("new")["cached"] is cache
    assert search("first")["cached"] is False
    assert rdb.structure_pdb("domain") == "structure at v2"
    assert request.call_count == (8 if cache else 9)


def test_remote_index_version_change_clears_public_id_alias(monkeypatch):
    version = "v1"
    ch = _direct_remote_chain()

    def respond(method, path, **kwargs):
        return dict(_remote_search_payload(), index_version=version)

    rdb, request = _direct_remote_db(monkeypatch, respond)
    first = rdb.search(ch, 10, 20, "first", "3d", alpha=0.10)
    public_key = ("pdb", "5XWY", "", "3d", True, 20)
    cache_key = rdb.search_cache_key(ch, 20, "first", "3d")
    rdb.bind_public_id(public_key, cache_key, query=first["query"])
    assert rdb.lookup_public_id(public_key, 0.10, 10)["cached"] is True
    assert len(rdb._public_aliases._data) == 1

    version = "v2"
    assert rdb.search(ch, 10, 20, "other", "3d", alpha=0.10)["index_version"] == "v2"
    assert len(rdb._public_aliases._data) == 0
    assert rdb.lookup_public_id(public_key, 0.10, 10) is None


def test_remote_any_cache_clear_clears_public_id_alias():
    from webapp.engine import RemoteDatabase

    rdb = RemoteDatabase(dict(
        id="remote_db", label="Remote DB", kind="afdb",
        remote_url="http://127.0.0.1:9", remote_db="upstream_db",
    ))
    public_key = ("pdb", "5XWY", "", "3d", True, 20)
    for cache_name in ("_search_cache", "_struct_cache", "_public_query_cache"):
        rdb.bind_public_id(public_key, ("cache-key",), query={"pdb": "ATOM", "kind": "pdb"})
        assert len(rdb._public_aliases._data) == 1
        getattr(rdb, cache_name).clear()
        assert len(rdb._public_aliases._data) == 0


def test_remote_public_id_alias_expires_after_24_hours(monkeypatch):
    from types import SimpleNamespace
    from webapp import engine

    now = 100.0
    monkeypatch.setattr(engine, "time", SimpleNamespace(monotonic=lambda: now))
    ch = _direct_remote_chain()

    def respond(method, path, **kwargs):
        return _remote_search_payload()

    rdb, request = _direct_remote_db(monkeypatch, respond)
    first = rdb.search(ch, 10, 20, None, "3d", alpha=0.10)
    public_key = ("pdb", "5XWY", "", "3d", True, 20)
    cache_key = rdb.search_cache_key(ch, 20, None, "3d")
    rdb.bind_public_id(public_key, cache_key, query=first["query"])
    assert rdb._public_aliases.ttl_s == 86400.0

    now += 86399.0
    assert rdb._public_aliases.get(public_key) is not None
    assert rdb.lookup_public_id(public_key, 0.10, 10) is not None
    now += 1.0
    assert rdb._public_aliases.get(public_key) is None
    assert rdb.lookup_public_id(public_key, 0.10, 10) is None


@pytest.mark.parametrize("operation", ["search", "structure"])
def test_remote_index_change_prevents_older_flights_from_refilling_cache(monkeypatch, operation):
    ch = _direct_remote_chain()
    version = "v1"
    entered, release = threading.Event(), threading.Event()

    def respond(method, path, *, body=None, **kwargs):
        current_version = version
        if (method == "GET" or body["exclude"] == "older") and current_version == "v1":
            entered.set()
            assert release.wait(5)
        if method == "GET":
            return current_version
        return dict(_remote_search_payload(), index_version=current_version)

    rdb, request = _direct_remote_db(monkeypatch, respond)

    def search(key):
        return rdb.search(ch, 10, 20, key, "3d")["index_version"]

    def call(_):
        return search("older") if operation == "search" else rdb.structure_pdb("domain")

    assert search("first") == "v1"
    older, = _start_requests(1, call)
    try:
        assert entered.wait(5)
        version = "v2"
        assert search("refresh") == "v2"
        assert call(0) == "v2"
    finally:
        release.set()
    assert older.result(timeout=5) == "v1"
    assert call(0) == "v2"
    assert search("refresh") == "v2"
    assert request.call_count == 4


def test_info_and_databases_list_remote(client):
    info = client.get("/api/info").json()
    by_id = {d["id"]: d for d in info["databases"]}
    assert by_id["mini"]["backend"] == "local"
    assert by_id["remote_db"]["backend"] == "remote"
    assert by_id["remote_db"]["n_domains"] == 2026453
    assert by_id["remote_db"]["label"] == "Remote DB (2.0M)"
    assert info["default_db"] == "mini"
    dbs = client.get("/api/databases").json()
    assert [d["id"] for d in dbs["databases"]] == ["mini", "remote_db"]
    assert "remote_url" not in json.dumps(dbs) and "upstream_db" not in json.dumps(dbs)
    assert client.get("/healthz").json()["databases"] == ["mini", "remote_db"]


def test_remote_search_is_forwarded(client, upstream):
    r = client.post("/api/search", files=_upload(PDBS[0]), data=dict(db="remote_db", top="500", topk="5", mode="3d"))
    assert r.status_code == 200, r.text
    res = r.json()
    call = upstream.calls[-1]
    assert call["auth"] == f"Bearer {TOKEN}"
    body = call["body"]
    assert body["db"] == "upstream_db"
    assert body["top"] == 200 and body["topk"] == 200          # same clamping as local search
    assert body["alpha"] == pytest.approx(0.10)                # conformal risk level (default)
    assert body["mode"] == "3d" and body["exclude"] is None
    assert body["no_cache"] is True
    assert "ATOM" in body["query"]["pdb"] and body["query"]["name"] == "query"
    # Response presented under the local id/label so /api/structure/{db}/... routes back here
    assert res["db"] == "remote_db" and res["db_label"] == "Remote DB (2.0M)" and res["db_kind"] == "afdb"
    assert res["hits"][0]["sid"] == "AF-P00001-F1"
    assert res["query"]["kind"] == "file" and res["query"]["pdb"].count("ATOM") > 10
    assert res["query"]["L"] > 50


@pytest.mark.parametrize("db", ["mini", "remote_db"])
def test_search_endpoint_cache_policy(client, monkeypatch, db):
    from unittest.mock import Mock
    from webapp.server import GuardMiddleware

    engine = next(m.kwargs["engine"] for m in client.app.user_middleware if m.cls is GuardMiddleware)
    text = PDBS[0].read_text()
    monkeypatch.setattr(engine, "fetch_pdb", lambda _: (text, "5xwy.pdb"))
    monkeypatch.setattr(engine, "fetch_alphafold", lambda _: (text, "AF-P02185.pdb", "P02185"))
    backend = engine if db == "mini" else engine.get_remote(db)
    search = Mock(wraps=backend.search)
    monkeypatch.setattr(backend, "search", search)

    for kind, structure_id in (("file", ""), ("pdb", "5XWY"), ("afdb", "P02185")):
        files = _upload(PDBS[0]) if kind == "file" else None
        response = client.post("/api/search", data=dict(db=db, structure_id=structure_id), files=files)
        assert response.status_code == 200, response.text
        assert response.json()["query"]["kind"] == kind
        assert search.call_args.kwargs["cache"] is (kind != "file")


def test_public_search_key_normalizes_pdb_afdb_and_chains():
    from webapp.server import _public_search_key

    def key(structure_id="", pdb_id="", af_id="", chain=""):
        return _public_search_key(structure_id, pdb_id, af_id, chain, "3d", True, 200)

    assert key(structure_id=" 5xwy ") == ("pdb", "5XWY", "", "3d", True, 200)
    assert key(structure_id="https://www.rcsb.org/structure/6E9E") == ("pdb", "6E9E", "", "3d", True, 200)
    assert key(structure_id="6E9E:a") == ("pdb", "6E9E", "a", "3d", True, 200)
    assert key(structure_id="6E9E:A", chain="B") == ("pdb", "6E9E", "B", "3d", True, 200)
    assert key(pdb_id="4oo8_D") == ("pdb", "4OO8", "D", "3d", True, 200)
    for raw in ("A0A7C5SD50", "af-a0a7c5sd50-f1-model_v4", "https://alphafold.ebi.ac.uk/entry/A0A7C5SD50"):
        assert key(structure_id=raw) == ("afdb", "A0A7C5SD50", "", "3d", True, 200)
        assert key(af_id=raw) == ("afdb", "A0A7C5SD50", "", "3d", True, 200)
    assert key(structure_id="AF-A0A7C5SD50-F2-model_v4") == ("afdb", "A0A7C5SD50-F2", "", "3d", True, 200)
    assert key(structure_id="not an id") is None
    assert key() is None


def test_remote_public_id_alias_prefetch_skips_source_fetch_and_backend(client, upstream, monkeypatch):
    from unittest.mock import Mock
    from webapp.engine import FastZeroPEngine
    from webapp.server import GuardMiddleware

    engine = next(m.kwargs["engine"] for m in client.app.user_middleware if m.cls is GuardMiddleware)
    rdb = engine.get_remote("remote_db")
    text = PDBS[0].read_text()
    fetch_pdb = Mock(side_effect=lambda _: (text, "5xwy.pdb"))
    monkeypatch.setattr(FastZeroPEngine, "fetch_pdb", staticmethod(fetch_pdb))
    upstream.calls.clear()

    def search_calls():
        return [c for c in upstream.calls if c["path"] == "/api/search"]

    first = client.post("/api/search", data=dict(db="remote_db", structure_id="5XWY", alpha="0.10"))
    assert first.status_code == 200, first.text
    assert first.json()["cached"] is False
    assert fetch_pdb.call_count == 1
    assert len(search_calls()) == 1
    assert len(rdb._public_aliases._data) == 1

    second = client.post("/api/search", data=dict(db="remote_db", structure_id="5XWY", alpha="0.10"))
    assert second.status_code == 200, second.text
    assert second.json()["cached"] is True
    assert second.json()["query"]["kind"] == "pdb"
    assert second.json()["query"]["id"] == "5XWY"
    assert "ATOM" in second.json()["query"]["pdb"] and second.json()["query"]["L"] > 50
    assert fetch_pdb.call_count == 1 and len(search_calls()) == 1

    narrower = client.post("/api/search", data=dict(db="remote_db", structure_id="5XWY", alpha="0.20"))
    assert narrower.status_code == 200, narrower.text
    assert narrower.json()["cached"] is True
    assert narrower.json()["conformal"]["alpha"] == pytest.approx(0.20)
    assert [h["sid"] for h in narrower.json()["hits"]] == [h["sid"] for h in second.json()["hits"]]
    assert fetch_pdb.call_count == 1 and len(search_calls()) == 1

    upload = client.post("/api/search", files=_upload(PDBS[0]), data=dict(db="remote_db", alpha="0.10"))
    assert upload.status_code == 200, upload.text
    assert upload.json()["cached"] is False
    assert len(search_calls()) == 2
    assert search_calls()[-1]["body"]["no_cache"] is True
    assert len(rdb._public_aliases._data) == 1
    assert fetch_pdb.call_count == 1

    again = client.post("/api/search", data=dict(db="remote_db", structure_id="5XWY", alpha="0.20"))
    assert again.status_code == 200 and again.json()["cached"] is True
    assert len(search_calls()) == 2 and fetch_pdb.call_count == 1


def test_remote_public_id_alias_normalizes_afdb_spellings(client, upstream, monkeypatch):
    from unittest.mock import Mock
    from webapp.engine import FastZeroPEngine

    text = PDBS[1].read_text()
    fetch_af = Mock(side_effect=lambda _: (text, "AF-P02185.pdb", "P02185"))
    monkeypatch.setattr(FastZeroPEngine, "fetch_alphafold", staticmethod(fetch_af))
    upstream.calls.clear()

    first = client.post(
        "/api/search",
        data=dict(db="remote_db", structure_id="AF-P02185-F1-model_v4", alpha="0.10"),
    )
    assert first.status_code == 200, first.text
    assert first.json()["cached"] is False
    assert fetch_af.call_count == 1
    assert len(upstream.calls) == 1

    second = client.post("/api/search", data=dict(db="remote_db", af_id="p02185", alpha="0.20"))
    assert second.status_code == 200, second.text
    assert second.json()["cached"] is True
    assert second.json()["query"]["kind"] == "afdb"
    assert second.json()["query"]["id"] == "AF-P02185"
    assert fetch_af.call_count == 1
    assert len(upstream.calls) == 1


def test_local_public_id_alias_prefetch_skips_fetch_and_kernel(client, monkeypatch):
    from unittest.mock import Mock
    from webapp.engine import FastZeroPEngine
    from webapp.server import GuardMiddleware

    engine = next(m.kwargs["engine"] for m in client.app.user_middleware if m.cls is GuardMiddleware)
    text = PDBS[0].read_text()
    fetch_pdb = Mock(side_effect=lambda _: (text, "5xwy.pdb"))
    monkeypatch.setattr(FastZeroPEngine, "fetch_pdb", staticmethod(fetch_pdb))
    search = Mock(wraps=engine.search)
    monkeypatch.setattr(engine, "search", search)

    first = client.post("/api/search", data=dict(db="mini", structure_id="5XWY", alpha="0.10"))
    assert first.status_code == 200, first.text
    assert first.json()["cached"] is False
    assert fetch_pdb.call_count == 1
    assert search.call_count == 1
    assert len(engine._public_aliases._data) == 1

    second = client.post("/api/search", data=dict(db="mini", structure_id="5XWY", alpha="0.10"))
    assert second.status_code == 200, second.text
    assert second.json()["cached"] is True
    assert second.json()["seconds"] == 0.0
    assert second.json()["query"]["kind"] == "pdb"
    assert second.json()["query"]["id"] == "5XWY"
    assert "ATOM" in second.json()["query"]["pdb"] and second.json()["query"]["L"] > 50
    assert [h["sid"] for h in second.json()["hits"]] == [h["sid"] for h in first.json()["hits"]]
    assert fetch_pdb.call_count == 1 and search.call_count == 1

    narrower = client.post("/api/search", data=dict(db="mini", structure_id="5XWY", alpha="0.20"))
    assert narrower.status_code == 200, narrower.text
    assert narrower.json()["cached"] is True
    assert narrower.json()["conformal"]["alpha"] == pytest.approx(0.20)
    assert narrower.json()["conformal"]["by_alpha"]["0.20"]["sids"]
    assert fetch_pdb.call_count == 1 and search.call_count == 1

    smaller = client.post("/api/search", data=dict(db="mini", structure_id="5XWY", alpha="0.10", top="1"))
    assert smaller.status_code == 200, smaller.text
    assert smaller.json()["cached"] is True
    assert len(smaller.json()["hits"]) == 1
    assert smaller.json()["conformal"]["display_cap"] == 1
    assert fetch_pdb.call_count == 1 and search.call_count == 1

    upload = client.post("/api/search", files=_upload(PDBS[0]), data=dict(db="mini", alpha="0.10"))
    assert upload.status_code == 200, upload.text
    assert upload.json()["cached"] is False
    assert upload.json()["query"]["kind"] == "file"
    assert fetch_pdb.call_count == 1 and search.call_count == 2
    assert len(engine._public_aliases._data) == 1

    again = client.post("/api/search", data=dict(db="mini", structure_id="5XWY", alpha="0.10"))
    assert again.status_code == 200 and again.json()["cached"] is True
    assert fetch_pdb.call_count == 1 and search.call_count == 2


@pytest.mark.parametrize("stage1_max_k", [0, 1, 5000])
def test_local_stage1_max_k_forwarded_only_when_positive(mini_db, tmp_path, stage1_max_k):
    from webapp.engine import FastZeroPEngine, parse_chain_text

    log = tmp_path / "argv.jsonl"
    wrapper = tmp_path / "wrap_kernel.py"
    wrapper.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        f"with open({str(log)!r}, 'a') as fh:\n"
        "    fh.write(json.dumps(sys.argv[1:]) + '\\n')\n"
        f"os.execv({str(BINARY)!r}, [{str(BINARY)!r}] + sys.argv[1:])\n"
    )
    wrapper.chmod(0o755)
    spec = dict(id="mini", label="Mini", kind="scope", prefix=str(mini_db), default=True)
    if stage1_max_k:
        spec["stage1_max_k"] = stage1_max_k
    engine = FastZeroPEngine([spec], wrapper, threads=1)
    assert engine.get_gallery("mini").stage1_max_k == stage1_max_k

    log.write_text("")
    ch = parse_chain_text(PDBS[0].read_text(), PDBS[0].name, None, "query")
    res = engine.search(ch, "mini", top=5, cache=False)
    assert res["hits"]
    commands = [json.loads(line) for line in log.read_text().splitlines()]
    search_commands = [args for args in commands if args[:1] == ["search"]]
    assert len(search_commands) == 1
    cmd = search_commands[0]
    if stage1_max_k:
        assert "--stage1-max-k" in cmd
        assert cmd[cmd.index("--stage1-max-k") + 1] == str(stage1_max_k)
        assert int(cmd[cmd.index("--stage1-min-k") + 1]) <= stage1_max_k
    else:
        assert "--stage1-max-k" not in cmd


def test_local_search_still_works(client, upstream):
    r = client.post("/api/search", files=_upload(PDBS[0]), data=dict(db="mini", top="5", topk="5"))
    assert r.status_code == 200, r.text
    res = r.json()
    assert res["db"] == "mini" and res["hits"]
    assert res["hits"][0]["sid"] == PDBS[0].stem         # self-hit ranks first
    assert all(c["path"] != "/api/search" for c in upstream.calls)
    # gallery-id query against local db excludes self
    r = client.post("/api/search", data=dict(db="mini", sid=PDBS[0].stem, top="5", topk="5"))
    assert r.status_code == 200
    assert PDBS[0].stem not in [h["sid"] for h in r.json()["hits"]]
    # default db (no db field) is the local one
    r = client.post("/api/search", files=_upload(PDBS[1]), data=dict(top="3", topk="5"))
    assert r.status_code == 200 and r.json()["db"] == "mini"


def test_remote_structure_domains_and_gallery_query(client, upstream):
    r = client.get("/api/structure/remote_db/AF-P00001-F1")
    assert r.status_code == 200 and "ATOM" in r.text
    assert upstream.calls[-1]["path"] == "/api/structure/upstream_db/AF-P00001-F1"
    assert client.get("/api/structure/remote_db/missing").status_code == 404
    assert client.get("/api/structure/remote_db/..%2Fetc").status_code in (400, 404)
    d = client.get("/api/domains", params=dict(db="remote_db", q="p001")).json()
    assert d[0]["sid"] == "AF-P001-F1" and upstream.calls[-1]["db"] == "upstream_db"
    # gallery-id query on the remote db: structure fetched from upstream, self excluded upstream
    r = client.post("/api/search", data=dict(db="remote_db", sid="AF-P00001-F1"))
    assert r.status_code == 200, r.text
    assert upstream.calls[-1]["body"]["exclude"] == "AF-P00001-F1"
    assert r.json()["query"]["kind"] == "gallery"


def test_remote_errors_are_mapped(mini_db, upstream, monkeypatch, client):
    upstream.mode = "unauthorized"
    r = client.post("/api/search", files=_upload(PDBS[0]), data=dict(db="remote_db"))
    assert r.status_code == 502 and "credentials" in r.json()["detail"]
    upstream.mode = "bad_json"
    r = client.post("/api/search", files=_upload(PDBS[0]), data=dict(db="remote_db"))
    assert r.status_code == 502
    upstream.mode = "slow"
    c = _make_client(mini_db, upstream, timeout=0.5)
    r = c.post("/api/search", files=_upload(PDBS[0]), data=dict(db="remote_db"))
    assert r.status_code == 504
    upstream.mode = "ok"
    c = _make_client(mini_db, upstream, remote_url="http://127.0.0.1:9")    # nothing listens on port 9
    r = c.post("/api/search", files=_upload(PDBS[0]), data=dict(db="remote_db"))
    assert r.status_code == 502 and "unreachable" in r.json()["detail"]
    monkeypatch.delenv("ZEROP_TEST_REMOTE_TOKEN")
    r = client.post("/api/search", files=_upload(PDBS[0]), data=dict(db="remote_db"))
    assert r.status_code == 503 and "not configured" in r.json()["detail"]
    # local search unaffected by a broken remote
    r = client.post("/api/search", files=_upload(PDBS[0]), data=dict(db="mini", top="3", topk="5"))
    assert r.status_code == 200


def test_slow_remote_does_not_hold_local_slot(mini_db, upstream, monkeypatch):
    monkeypatch.setenv("ZEROP_TEST_REMOTE_TOKEN", TOKEN)
    monkeypatch.setenv("ZEROP_RATE_LIMIT_RPM", "0")
    c = _make_client(mini_db, upstream, max_parallel=1)
    upstream.mode = "block"
    upstream.entered.clear()
    upstream.release.clear()
    out = {}
    t = threading.Thread(target=lambda: out.update(
        r=c.post("/api/search", files=_upload(PDBS[0]), data=dict(db="remote_db"))))
    t.start()
    try:
        assert upstream.entered.wait(30)
        r = c.post("/api/search", files=_upload(PDBS[1]), data=dict(db="mini", top="3", topk="5"))
        assert r.status_code == 200, r.text
    finally:
        upstream.release.set()
        t.join(30)
        upstream.mode = "ok"
    assert out["r"].status_code == 200


@pytest.mark.skipif(BINARY is None, reason="sw_fast_0p_mmap not built")
@pytest.mark.skipif(not os.environ.get("ZEROP_TEST_DB_CONFIG"), reason="set ZEROP_TEST_DB_CONFIG for full-size DBs")
def test_full_size_local_dbs_with_remote_entry(upstream, monkeypatch):
    from webapp.engine import FastZeroPEngine
    from webapp.server import create_app

    monkeypatch.setenv("ZEROP_TEST_REMOTE_TOKEN", TOKEN)
    monkeypatch.setenv("ZEROP_RATE_LIMIT_RPM", "0")
    upstream.mode = "ok"
    specs = json.loads(Path(os.environ["ZEROP_TEST_DB_CONFIG"]).read_text())
    specs.append(dict(id="remote_db", label="Remote", kind="afdb", remote_url=upstream.url,
                      remote_token_env="ZEROP_TEST_REMOTE_TOKEN", n_domains=1))
    c = TestClient(create_app(FastZeroPEngine(specs, BINARY, threads=4), ROOT / "webapp" / "static"))
    for spec in specs[:-1]:
        r = c.post("/api/search", files=_upload(PDBS[0]), data=dict(db=spec["id"], top="10"))
        assert r.status_code == 200, r.text
        res = r.json()
        assert res["db"] == spec["id"] and 0 < len(res["hits"]) <= 10 and res["mode"] == "3d"
        assert res["conformal"]["n_conformal"] > 0
    r = c.post("/api/search", files=_upload(PDBS[0]), data=dict(db="remote_db"))
    assert r.status_code == 200 and r.json()["db"] == "remote_db"


# --------------------------------------------------------------------------- conformal recall control + unified IDs
def test_remote_search_forwards_alpha_and_caps_rows(client, upstream):
    r = client.post("/api/search", files=_upload(PDBS[0]), data=dict(db="remote_db", alpha="0.20"))
    assert r.status_code == 200, r.text
    assert len(upstream.calls) == 1
    assert upstream.calls[-1]["body"]["alpha"] == pytest.approx(0.20)
    assert upstream.calls[-1]["body"]["top"] == 200             # default safety cap, not a hit count
    r = client.post("/api/search", files=_upload(PDBS[0]), data=dict(db="remote_db", alpha="0.5"))
    assert r.status_code == 400 and "alpha" in r.json()["detail"]


def test_local_search_is_conformal(client):
    from webapp.engine import CONFORMAL_STAGE1_LAMBDA, DISPLAY_CAP

    for alpha in ("0.10", "0.20"):
        r = client.post("/api/search", files=_upload(PDBS[0]), data=dict(db="mini", alpha=alpha))
        assert r.status_code == 200, r.text
        res = r.json()
        cp = res["conformal"]
        lam = CONFORMAL_STAGE1_LAMBDA["scope"]["Fold"][float(alpha)]
        assert cp["alpha"] == pytest.approx(float(alpha)) and cp["stage1_lambda"] == pytest.approx(lam, abs=1e-4)
        assert cp["level"] == "Fold" and cp["calibrated_on"] == "SCOPe40" and not cp["transferred"]
        assert cp["selection"] in ("confident", "conformal_top", "uncalibrated", "nearest")
        assert 0 < cp["n_shown"] == len(res["hits"]) <= DISPLAY_CAP
        assert cp["n_conformal"] <= cp["n_stage1"] <= len(PDBS)
        assert res["hits"][0]["sid"] == PDBS[0].stem and res["hits"][0]["conformal_pass"]
        assert res["hits"][0]["stage1_cos"] > 0.99
        scores = [h["score"] for h in res["hits"]]
        assert scores == sorted(scores, reverse=True)
        if cp["selection"] == "confident":
            assert cp["n_confident"] >= len(res["hits"]) and all(h["p_fold"] >= 0.5 for h in res["hits"])
    r = client.post("/api/search", files=_upload(PDBS[0]), data=dict(db="mini", alpha="0.05"))
    assert r.status_code == 400
    info = client.get("/api/info").json()
    assert info["conformal"]["default_alpha"] == pytest.approx(0.10)
    mini = next(d for d in info["databases"] if d["id"] == "mini")
    assert set(mini["conformal"]) == {"0.10", "0.20"}


def test_classify_structure_id():
    from webapp.engine import classify_structure_id

    assert classify_structure_id("5XWY") == ("pdb", "5xwy", None)
    assert classify_structure_id(" 5xwy ") == ("pdb", "5xwy", None)
    assert classify_structure_id("6E9E:A") == ("pdb", "6e9e", "A")
    assert classify_structure_id("6E9E_B") == ("pdb", "6e9e", "B")
    assert classify_structure_id("4OO8 D") == ("pdb", "4oo8", "D")
    for raw in ("A0A7C5SD50", "a0a7c5sd50", "AF-A0A7C5SD50-F1", "AF-A0A7C5SD50-F1-model_v4"):
        assert classify_structure_id(raw) == ("afdb", "A0A7C5SD50", None)
    assert classify_structure_id("P02185") == ("afdb", "P02185", None)
    for bad in ("", "abc", "5XW", "hello world", "d1mbaa_", "12345678901"):
        with pytest.raises(ValueError):
            classify_structure_id(bad)


def test_unified_structure_id_field(client, monkeypatch):
    """structure_id auto-detects PDB vs AlphaFold and works for /api/chains, /api/search, /api/align."""
    from webapp.engine import FastZeroPEngine

    seen = []

    def fake_pdb(pdb_id):
        seen.append(("pdb", pdb_id))
        return PDBS[0].read_text(), f"{pdb_id}.pdb"

    def fake_af(af_id):
        seen.append(("afdb", af_id))
        return PDBS[1].read_text(), "AF-P02185.pdb", "P02185"

    monkeypatch.setattr(FastZeroPEngine, "fetch_pdb", staticmethod(fake_pdb))
    monkeypatch.setattr(FastZeroPEngine, "fetch_alphafold", staticmethod(fake_af))
    r = client.post("/api/chains", data=dict(structure_id="5XWY"))
    assert r.status_code == 200, r.text
    assert r.json()["kind"] == "pdb" and r.json()["label"] == "5XWY" and r.json()["selected_chain"]
    r = client.post("/api/chains", data=dict(structure_id="AF-P02185-F1-model_v4"))
    assert r.status_code == 200 and r.json()["kind"] == "afdb" and r.json()["label"] == "AF-P02185"
    assert seen == [("pdb", "5xwy"), ("afdb", "AF-P02185-F1-model_v4")]
    r = client.post("/api/search", data=dict(structure_id="5xwy", db="mini"))
    assert r.status_code == 200, r.text
    assert r.json()["query"]["label"] == "5XWY" and r.json()["hits"]
    r = client.post("/api/align", data=dict(structure_id_a="5XWY", structure_id_b="P02185"))
    assert r.status_code == 200, r.text
    assert r.json()["query"]["label"] == "5XWY" and r.json()["target"]["label"] == "AF-P02185"
    r = client.post("/api/search", data=dict(structure_id="not an id", db="mini"))
    assert r.status_code == 400 and "PDB ID" in r.json()["detail"]


def test_classify_structure_id_links_and_dash_chain():
    from webapp.engine import classify_structure_id, normalize_structure_id

    assert classify_structure_id("https://www.rcsb.org/structure/5XWY") == ("pdb", "5xwy", None)
    assert classify_structure_id("https://www.rcsb.org/structure/1MBA?tab=x#top") == ("pdb", "1mba", None)
    assert classify_structure_id("https://files.rcsb.org/download/4oo8.cif") == ("pdb", "4oo8", None)
    assert classify_structure_id("5XWY-A") == ("pdb", "5xwy", "A")
    assert classify_structure_id("5xwy:A") == ("pdb", "5xwy", "A")
    assert classify_structure_id("https://alphafold.ebi.ac.uk/entry/A0A7C5SD50") == ("afdb", "A0A7C5SD50", None)
    assert classify_structure_id("https://www.uniprot.org/uniprotkb/P02185/entry") == ("afdb", "P02185", None)
    assert classify_structure_id(
        "https://alphafold.ebi.ac.uk/files/AF-P02185-F1-model_v4.cif") == ("afdb", "P02185", None)
    assert normalize_structure_id("AF-P02185-F1-model_v4") == "AF-P02185-F1-model_v4"
    for bad in ("https://www.rcsb.org/", "https://example.com/hello", "x" * 500):
        with pytest.raises(ValueError):
            classify_structure_id(bad)


def test_default_chain_is_longest():
    from webapp.server import default_chain

    assert default_chain([]) is None
    assert default_chain([("A", 50), ("B", 300), ("C", 120)]) == "B"
    assert default_chain([("A", 300), ("B", 300)]) == "A"   # ties go to the first chain


def test_fetch_cache_ttl_and_bound():
    from webapp.engine import _TTLCache

    c = _TTLCache(maxsize=2, ttl_s=60)
    c.put(("pdb", "a"), 1); c.put(("pdb", "b"), 2); c.put(("pdb", "c"), 3)
    assert c.get(("pdb", "a")) is None and c.get(("pdb", "c")) == 3
    c.ttl_s = -1
    assert c.get(("pdb", "c")) is None


def test_fetch_pdb_uses_cache(monkeypatch):
    from webapp.engine import FETCH_CACHE, FastZeroPEngine

    FETCH_CACHE.clear()
    calls = []

    def fake_download(url, timeout=20):
        calls.append(url)
        return PDBS[0].read_bytes()

    monkeypatch.setattr(FastZeroPEngine, "_download", staticmethod(fake_download))
    a = FastZeroPEngine.fetch_pdb("9ZZZ")
    b = FastZeroPEngine.fetch_pdb("9zzz")
    assert a == b and len(calls) == 1
    FETCH_CACHE.clear()


def test_chains_skips_engine_slots_and_default_rpm(mini_db, upstream, monkeypatch):
    monkeypatch.setenv("ZEROP_TEST_REMOTE_TOKEN", TOKEN)
    monkeypatch.delenv("ZEROP_RATE_LIMIT_RPM", raising=False)
    client = _make_client(mini_db, upstream)
    assert client.get("/api/info").json()["rate_limit_rpm"] == 120

    class _BusySlots:
        def acquire(self, blocking=True, timeout=-1):
            return False

        def release(self):
            pass

    from webapp import server as ws
    engines = [m.kwargs["engine"] for m in client.app.user_middleware if m.cls is ws.GuardMiddleware]
    engines[0].slots = _BusySlots()
    r = client.post("/api/chains", files=_upload(PDBS[0]))
    assert r.status_code == 200, r.text
    r = client.post("/api/search", files=_upload(PDBS[0]), data=dict(db="mini"))
    assert r.status_code == 503 and "busy" in r.json()["detail"]


# --------------------------------------------------------------------------- launch polish
def test_index_content_hash_and_cache_headers(client):
    import hashlib
    import re as _re

    static = ROOT / "webapp" / "static"
    css8 = hashlib.sha256((static / "style.css").read_bytes()).hexdigest()[:8]
    js8 = hashlib.sha256((static / "app.js").read_bytes()).hexdigest()[:8]
    r = client.get("/")
    assert r.status_code == 200 and r.headers["cache-control"] == "no-cache"
    assert f'href="style.css?v={css8}"' in r.text and f'src="app.js?v={js8}"' in r.text
    assert not _re.search(r'(href="style\.css"|src="app\.js")', r.text)
    for name, sha8, ctype in (("style.css", css8, "text/css"), ("app.js", js8, "javascript")):
        hashed = client.get(f"/{name}?v={sha8}")
        assert hashed.status_code == 200 and ctype in hashed.headers["content-type"]
        assert hashed.headers["cache-control"] == "public, max-age=31536000, immutable"
        assert hashed.content == (static / name).read_bytes()
        assert client.get(f"/{name}").headers["cache-control"] == "no-cache"
        assert client.get(f"/{name}?v=deadbeef").headers["cache-control"] == "no-cache"


def test_index_svgs_have_explicit_size():
    import re as _re

    html = (ROOT / "webapp" / "static" / "index.html").read_text()
    tags = _re.findall(r"<svg\b[^>]*>", html)
    assert tags, "expected inline SVG icons"
    for tag in tags:
        assert _re.search(r'\swidth="\d+"', tag) and _re.search(r'\sheight="\d+"', tag), tag
    # Conformal FNR control, Min P(Fold) filter and 3D legend toggles are present
    assert "FNR ≤ 0.10 (90% recall)" in html and "FNR ≤ 0.20 (80% recall)" in html and "Conformal FNR" in html
    assert 'id="pmin-seg"' in html and "Min P(Fold)" in html and "borderline-divider" not in html
    assert 'id="fs-view"' in html and 'id="png-view"' in html
    assert 'id="lg-q-btn"' in html and 'id="lg-t-btn"' in html and html.count('aria-pressed="true"') >= 2


def test_search_cache_and_alpha_cutoffs(client, monkeypatch):
    from webapp.engine import CONFORMAL_STAGE1_LAMBDA, FastZeroPEngine

    monkeypatch.setattr(FastZeroPEngine, "fetch_pdb", staticmethod(lambda _: (PDBS[2].read_text(), "5xwy.pdb")))

    lam = CONFORMAL_STAGE1_LAMBDA["scope"]["Fold"]
    r1 = client.post("/api/search", files=_upload(PDBS[2]), data=dict(db="mini", alpha="0.10")).json()
    assert r1["cached"] is False
    cp = r1["conformal"]
    assert cp["alpha_cutoffs"] == {"0.10": pytest.approx(lam[0.10], abs=1e-4), "0.20": pytest.approx(lam[0.20], abs=1e-4)}
    assert set(cp["n_passing_by_alpha"]) == {"0.10", "0.20"}
    assert cp["n_passing_by_alpha"]["0.20"] <= cp["n_passing_by_alpha"]["0.10"] == cp["n_conformal"]
    assert all("stage1_score" in h for h in r1["hits"])
    r2 = client.post("/api/search", data=dict(db="mini", structure_id="5XWY", alpha="0.10")).json()
    assert r2["cached"] is False and [h["sid"] for h in r2["hits"]] == [h["sid"] for h in r1["hits"]]
    r3 = client.post("/api/search", data=dict(db="mini", structure_id="5XWY", alpha="0.20")).json()
    assert r3["cached"] is True and r3["conformal"]["alpha"] == pytest.approx(0.20)
    assert [h["sid"] for h in r3["hits"]] == cp["by_alpha"]["0.20"]["sids"]
    pool = {h["sid"] for h in r1["hits"] + r1["extra_hits"]}
    assert set(cp["by_alpha"]["0.20"]["sids"]) <= pool
    for h in r3["hits"]:
        assert h["conformal_pass"] == h["conformal_pass_by_alpha"]["0.20"]
    r4 = client.post("/api/search", files=_upload(PDBS[2]), data=dict(db="mini", alpha="0.20")).json()
    assert r4["cached"] is False
    for key in ("hits", "extra_hits", "conformal"):
        assert r4[key] == r3[key]


def test_local_uncached_searches_run_independently_with_or_without_a_cache_hit(mini_db, monkeypatch):
    from webapp.engine import FastZeroPEngine, parse_chain_text

    engine = FastZeroPEngine([dict(id="mini", label="Mini", kind="scope", prefix=str(mini_db))], BINARY, threads=1)
    ch = parse_chain_text(PDBS[0].read_text(), PDBS[0].name, None, "query")
    run = engine._search_wide
    entered = threading.Barrier(2)
    concurrent = False

    def search_wide(*args):
        if concurrent:
            entered.wait(timeout=5)
        return run(*args)

    monkeypatch.setattr(engine, "_search_wide", search_wide)
    for public_cached in (False, True):
        concurrent = True
        uploads = _start_requests(2, lambda _: engine.search(ch, "mini", cache=False))
        assert all(future.result(timeout=10)["cached"] is False for future in uploads)
        concurrent = False
        assert engine.search(ch, "mini")["cached"] is public_cached


def test_select_conformal_hits_borderline():
    from webapp.engine import FALLBACK_SHOW, P_CONFIDENT, select_conformal_hits

    # 120 candidates, best score first; cosine falls with rank, P(Fold) falls with rank
    rows = [(f"d{i:03d}", dict(score=100.0 - i)) for i in range(120)]
    stage1 = {sid: 0.95 - 0.004 * i for i, (sid, _) in enumerate(rows)}
    probs = {sid: (0.0, 0.0, 0.895 - 0.02 * i) for i, (sid, _) in enumerate(rows)}   # 20 rows >= 0.50
    sel = select_conformal_hits(rows, stage1, probs, lam=0.64, cap=200, min_k=50)
    n_hi = sum(1 for sid in sel["sids"] if probs[sid][2] >= P_CONFIDENT)
    assert sel["selection"] == "confident_borderline" and sel["n_confident"] == n_hi == 20
    assert len(sel["sids"]) == FALLBACK_SHOW and sel["n_high_confidence"] == 20
    assert sel["sids"] == [sid for sid, _ in rows[:FALLBACK_SHOW]]
    assert all(stage1[sid] >= 0.64 for sid in sel["sids"])
    # Many confident hits -> no borderline rows, capped
    probs_hi = {sid: (0.0, 0.0, 0.99) for sid, _ in rows}
    sel = select_conformal_hits(rows, stage1, probs_hi, lam=0.64, cap=60, min_k=50)
    assert sel["selection"] == "confident" and len(sel["sids"]) == 60
    # Tighter cutoff is a subset; the min_k nearest still define the pool for the fallback
    sel20 = select_conformal_hits(rows, stage1, probs, lam=0.70, cap=200, min_k=50)
    assert sel20["n_conformal"] < 78 and all(stage1[sid] >= 0.70 for sid in sel20["sids"])
    none = select_conformal_hits(rows, stage1, probs, lam=0.99, cap=200, min_k=50)
    assert none["selection"] == "nearest" and none["n_stage1"] == 50 and len(none["sids"]) == 50
    unc = select_conformal_hits(rows, stage1, None, lam=0.64, cap=200, min_k=50)
    assert unc["selection"] == "uncalibrated" and unc["n_high_confidence"] is None


def test_engine_borderline_flags_with_sva(mini_db, monkeypatch):
    """Local engine tags high_confidence per hit and n_high_confidence when SVA probabilities exist."""
    import numpy as _np
    from webapp.engine import FastZeroPEngine

    eng = FastZeroPEngine([dict(id="mini", label="Mini", kind="scope", prefix=str(mini_db))], BINARY, threads=2)
    if not eng.has_rescore3d:
        pytest.skip("binary built without 3D rescoring")
    g = eng.get_gallery("mini")

    class FakeSVA:   # P(Fold) = 0.9 for the best row, 0.2 for the rest
        def predict(self, scores):
            n = len(scores)
            fold = _np.array([0.9] + [0.2] * (n - 1))
            return dict(fam_p=fold, sfam_p=fold, fold_p=fold)

    table_attr = "sva_legacy" if eng.rescore3d_flag == "--rescore3d-legacy" else "sva"
    monkeypatch.setattr(g, table_attr, FakeSVA())
    from webapp.engine import parse_chain_text

    ch = parse_chain_text(PDBS[0].read_text(), PDBS[0].name, None, "query")
    res = eng.search(ch, "mini", alpha=0.10)
    cp = res["conformal"]
    flags = [h["high_confidence"] for h in res["hits"]]
    assert flags[0] is True and cp["n_high_confidence"] == flags.count(True)
    if False in flags:
        assert cp["selection"] == "confident_borderline" and flags == sorted(flags, reverse=True)
    again = eng.search(ch, "mini", alpha=0.20)
    assert again["cached"] is True and again["timing_ms"]["total"] < 50


def test_stats_endpoint_and_cf_analytics(mini_db, monkeypatch):
    """Verify privacy-safe /api/stats auth + counters and optional Cloudflare beacon injection."""
    from fastapi.testclient import TestClient
    from webapp.engine import FastZeroPEngine
    from webapp.server import create_app

    static_dir = Path(__file__).resolve().parents[1] / "webapp" / "static"
    eng = FastZeroPEngine([dict(id="mini", label="Mini", kind="scope", prefix=str(mini_db))], BINARY, threads=2)

    # Disabled by default when env vars are unset
    monkeypatch.delenv("ZEROP_STATS_TOKEN", raising=False)
    monkeypatch.delenv("ZEROP_CF_ANALYTICS_TOKEN", raising=False)
    c0 = TestClient(create_app(eng, static_dir))
    assert c0.get("/api/stats").status_code == 404
    assert "cloudflareinsights.com" not in c0.get("/").text

    # Enabled when tokens are configured
    monkeypatch.setenv("ZEROP_STATS_TOKEN", "test-stats-secret-123")
    monkeypatch.setenv("ZEROP_CF_ANALYTICS_TOKEN", "abcdef1234567890abcdef1234567890")
    c = TestClient(create_app(eng, static_dir))
    r_home = c.get("/", headers={"Referer": "https://t.co/xyz123"})
    assert r_home.status_code == 200
    assert "static.cloudflareinsights.com/beacon.min.js" in r_home.text
    assert "abcdef1234567890abcdef1234567890" in r_home.text

    assert c.get("/api/stats").status_code == 401
    assert c.get("/api/stats", headers={"Authorization": "Bearer wrong"}).status_code == 401
    r_st = c.get("/api/stats", headers={"Authorization": "Bearer test-stats-secret-123"})
    assert r_st.status_code == 200
    body = r_st.json()
    assert body["totals"]["page_views"] == 1
    assert body["referrer_hosts"].get("t.co") == 1
    assert body["cf_analytics_enabled"] is True
