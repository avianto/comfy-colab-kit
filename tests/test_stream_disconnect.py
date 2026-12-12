import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestServer, make_mocked_request

from gate.app import STORE, archive_asset_route
from gate.db import DB_KEY
from gate.gdrive import _GDriveByteStream
from gate.proxy import Proxy


class _FakeDB:
    def get_asset(self, asset_id: str) -> dict:
        return {
            "id": asset_id,
            "kind": "output",
            "filename": "clip.mp4",
            "mime": "video/mp4",
            "storage_key": "outputs/clip.mp4",
            "remote_id": "",
        }


class _TrackingStream:
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = iter(chunks)
        self.closed = False

    def __aiter__(self):
        return self

    async def __anext__(self) -> bytes:
        try:
            return next(self._chunks)
        except StopIteration as e:
            raise StopAsyncIteration from e

    async def aclose(self) -> None:
        self.closed = True


class _FakeStore:
    def __init__(self, stream: _TrackingStream) -> None:
        self._stream = stream

    async def open_output_stream(self, storage_key: str, remote_id: str, range_header: str | None = None):
        del storage_key, remote_id, range_header
        return 200, {"Content-Length": "12"}, self._stream


def _make_asset_request(stream: _TrackingStream) -> web.Request:
    app = web.Application()
    app[DB_KEY] = _FakeDB()
    app[STORE] = _FakeStore(stream)
    return make_mocked_request("GET", "/_gate/archive/assets/ast_1", match_info={"asset_id": "ast_1"}, app=app)


async def test_archive_asset_disconnect_on_prepare_closes_stream(monkeypatch):
    stream = _TrackingStream([b"hello ", b"world!"])

    async def boom_prepare(self, request):
        del self, request
        raise aiohttp.ClientConnectionResetError("Cannot write to closing transport")

    monkeypatch.setattr(web.StreamResponse, "prepare", boom_prepare)
    resp = await archive_asset_route(_make_asset_request(stream))
    assert isinstance(resp, web.StreamResponse)
    assert stream.closed is True


async def test_archive_asset_disconnect_on_write_closes_stream(monkeypatch):
    stream = _TrackingStream([b"chunk1", b"chunk2"])

    async def ok_prepare(self, request):
        del self, request
        return None

    async def boom_write(self, data):
        del self, data
        raise aiohttp.ClientConnectionResetError("Cannot write to closing transport")

    monkeypatch.setattr(web.StreamResponse, "prepare", ok_prepare)
    monkeypatch.setattr(web.StreamResponse, "write", boom_write)
    resp = await archive_asset_route(_make_asset_request(stream))
    assert isinstance(resp, web.StreamResponse)
    assert stream.closed is True


async def test_proxy_disconnect_on_prepare_and_write(monkeypatch):
    backend = web.Application()

    async def handle_view(req: web.Request) -> web.Response:
        del req
        return web.Response(body=b"video-bytes", content_type="video/mp4")

    backend.router.add_get("/view", handle_view)
    server = TestServer(backend)
    await server.start_server()
    proxy = Proxy(f"http://127.0.0.1:{server.port}", "/nonexistent", lambda: None, lambda: None, lambda: None)

    try:
        orig_prepare = web.StreamResponse.prepare

        async def boom_prepare(self, request):
            if isinstance(self, web.Response):
                return await orig_prepare(self, request)
            raise aiohttp.ClientConnectionResetError("Cannot write to closing transport")

        monkeypatch.setattr(web.StreamResponse, "prepare", boom_prepare)
        req1 = make_mocked_request("GET", "/view", headers={"Host": "127.0.0.1"})
        resp1 = await proxy.handle(req1)
        assert isinstance(resp1, web.StreamResponse)

        orig_write = web.StreamResponse.write

        async def ok_prepare(self, request):
            if isinstance(self, web.Response):
                return await orig_prepare(self, request)
            return None

        async def boom_write(self, data):
            if isinstance(self, web.Response):
                return await orig_write(self, data)
            raise aiohttp.ClientConnectionResetError("Cannot write to closing transport")

        monkeypatch.setattr(web.StreamResponse, "prepare", ok_prepare)
        monkeypatch.setattr(web.StreamResponse, "write", boom_write)
        req2 = make_mocked_request("GET", "/view", headers={"Host": "127.0.0.1"})
        resp2 = await proxy.handle(req2)
        assert isinstance(resp2, web.StreamResponse)
    finally:
        await proxy.close()
        await server.close()


async def test_gdrive_byte_stream_releases_on_pre_iteration_aclose():
    class _FakeContent:
        def iter_chunked(self, size: int):
            del size

            async def _gen():
                yield b"data"

            return _gen()

    class _FakeResponse:
        def __init__(self) -> None:
            self.content = _FakeContent()
            self.release_calls = 0

        async def release(self) -> None:
            self.release_calls += 1

    fake_resp = _FakeResponse()
    stream = _GDriveByteStream(fake_resp)
    await stream.aclose()
    await stream.aclose()
    assert fake_resp.release_calls == 1
