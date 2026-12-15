from __future__ import annotations

import asyncio
import io
import json
import zipfile
from pathlib import Path

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gate.app import JOBS, SESSION, build_app
from gate.config import Settings
from gate.db import GateDB
from gate.gdrive import GoogleDriveStore
from gate.profiles import load_profile
from gate.queue import JobManager
from gate.storage import LocalArchiveStore
from tests.fake_gdrive import FakeGDriveServer
from tests.fakes import FakeColab
from tests.test_archive_delete import ROOT, _local_job_manager


def _make_job(db: GateDB, job_id: str, *, profile: str = "tiny", status: str = "completed",
              prompt_text: str = "", pinned: bool = False, created_at: float = 1000.0) -> dict:
    return db.create_job(
        f"client-{job_id}", profile, {}, job_id=job_id, status=status,
        prompt_text=prompt_text, pinned=pinned, created_at=created_at,
    )


def _add_output(db: GateDB, job_id: str, filename: str) -> dict:
    asset = db.add_output_asset(f"sha-{job_id}-{filename}", filename, "image/png", 10, "local",
                                f"archive/tiny/2026-12/{job_id}/{filename}")
    db.link_job_asset(job_id, asset["id"], "output")
    return asset


def test_db_get_jobs_by_ids_and_list_matching_job_ids(tmp_path: Path) -> None:
    db = GateDB(tmp_path / "gate.db")
    _make_job(db, "old", created_at=1000.0, prompt_text="a red fox")
    _make_job(db, "mid", status="failed", created_at=2000.0)
    _make_job(db, "new", profile="other", pinned=True, created_at=3000.0, prompt_text="blue fox")
    _add_output(db, "old", "a.png")
    _add_output(db, "old", "b.png")

    jobs = db.get_jobs_by_ids(["old", "new", "old", "missing"])
    assert [j["id"] for j in jobs] == ["new", "old"]
    assert sorted(o["filename"] for o in jobs[1]["outputs"]) == ["a.png", "b.png"]
    assert jobs[0]["outputs"] == []
    assert "prompt_json" not in jobs[0]
    assert db.get_jobs_by_ids([]) == []

    assert db.list_matching_job_ids() == ["new", "mid", "old"]
    assert db.list_matching_job_ids(profile="tiny") == ["mid", "old"]
    assert db.list_matching_job_ids(status="failed") == ["mid"]
    assert db.list_matching_job_ids(status="completed,failed") == ["new", "mid", "old"]
    assert db.list_matching_job_ids(q="fox") == ["new", "old"]
    assert db.list_matching_job_ids(pinned=True) == ["new"]
    assert db.list_matching_job_ids(pinned=False) == ["mid", "old"]
    assert db.list_matching_job_ids(limit=2) == ["new", "mid"]


async def _bytes_stream(payload: bytes):
    yield payload


async def _store_output(jm: JobManager, job_id: str, filename: str, payload: bytes) -> dict:
    meta = await jm.store.put_output_stream("tiny", "2025-12", job_id, filename, _bytes_stream(payload),
                                            len(payload), "image/png")
    asset = jm.db.add_output_asset(meta.sha256, filename, "image/png", meta.size_bytes,
                                   meta.storage_backend, meta.storage_key, meta.remote_id)
    jm.db.link_job_asset(job_id, asset["id"], "output")
    return asset


def _job_events(queue: asyncio.Queue) -> list[dict]:
    events = []
    while not queue.empty():
        kind, data = queue.get_nowait()
        if kind == "job":
            events.append(data)
    return events


async def test_bulk_delete_skips_non_terminal_and_pinned_and_keeps_shared_assets(tmp_path: Path) -> None:
    jm = _local_job_manager(tmp_path)
    december = 1765382400.0
    for job_id, status, pinned in [
        ("queued1", "queued", False), ("running1", "running", False), ("archiving1", "archiving", False),
        ("active1", "completed", False), ("pinned1", "completed", True), ("done1", "completed", False),
        ("failed1", "failed", False), ("keep1", "completed", False),
    ]:
        jm.db.create_job(f"cp-{job_id}", "tiny", {}, job_id=job_id, status=status, pinned=pinned,
                         created_at=december)
    jm._active_job_id = "active1"
    own = await _store_output(jm, "done1", "own.png", b"own-bytes")
    shared = await _store_output(jm, "done1", "shared.png", b"shared-bytes")
    jm.db.link_job_asset("keep1", shared["id"], "output")
    archive_root = tmp_path / "archive"
    assert (archive_root / own["storage_key"]).is_file()

    selection = ["queued1", "running1", "archiving1", "active1", "pinned1", "done1", "failed1", "missing"]
    events = jm.session.bus.subscribe()

    dry = await jm.bulk_delete_jobs(selection, dry_run=True)
    assert sorted(dry["ids"]) == ["done1", "failed1"]
    assert dry["pinned_ids"] == ["pinned1"]
    assert dry["skipped_active"] == 4 and dry["not_found"] == 1
    assert jm.db.get_job("done1", include_prompt=False) is not None
    assert _job_events(events) == []

    result = await jm.bulk_delete_jobs(selection)
    await jm.wait_cleanup()
    assert result["deleted"] == 2 and sorted(result["ids"]) == ["done1", "failed1"]
    assert result["skipped_pinned"] == 1 and result["skipped_active"] == 4 and result["not_found"] == 1
    for job_id in ("done1", "failed1"):
        assert jm.db.get_job(job_id, include_prompt=False) is None
        assert jm.db.is_prompt_deleted(f"cp-{job_id}")
    for job_id in ("queued1", "running1", "archiving1", "active1", "pinned1", "keep1"):
        assert jm.db.get_job(job_id, include_prompt=False) is not None
    assert not (archive_root / own["storage_key"]).exists()
    assert (archive_root / shared["storage_key"]).is_file()
    assert jm.db.get_asset(shared["id"]) is not None

    job_events = _job_events(events)
    assert [e["event"] for e in job_events] == ["bulk_deleted"]
    assert sorted(job_events[0]["ids"]) == ["done1", "failed1"] and job_events[0]["count"] == 2

    pinned = await jm.bulk_delete_jobs(["pinned1"], include_pinned=True)
    assert pinned["deleted"] == 1 and jm.db.get_job("pinned1", include_prompt=False) is None


async def test_bulk_delete_gdrive_throttled_cleanup(tmp_path: Path) -> None:
    async with FakeGDriveServer(tmp_path / "gdrive_srv") as gd:
        oauth_file = tmp_path / "oauth.json"
        gd.write_oauth_file(oauth_file)
        store = GoogleDriveStore(oauth_file, cache_dir=tmp_path / "cache")
        settings = Settings.from_env({"AUTH_DISABLED": "true", "STATE_DIR": str(tmp_path / "state"),
                                      "AGENT_TOKEN_FILE": ""})
        app = build_app(settings, FakeColab(), {"tiny": load_profile(ROOT / "tests/fixtures/profiles/tiny")},
                        run_background=False, run_dispatcher=False)
        db = GateDB(tmp_path / "state" / "gate.db")
        jm = JobManager(settings, app[SESSION], app[JOBS].proxy, db, store, thumbs_dir=tmp_path / "thumbs")
        try:
            job_ids = [f"job{i}" for i in range(8)]
            for job_id in job_ids:
                db.create_job(f"cp-{job_id}", "tiny", {}, job_id=job_id, status="completed",
                              created_at=1765382400.0)
                await _store_output(jm, job_id, f"{job_id}.png", job_id.encode())
                await store.put_job_manifest("tiny", "2025-12", job_id, {"id": job_id})

            dirty_calls = 0
            real_mark_db_dirty = jm.mark_db_dirty

            def counting_mark_db_dirty() -> None:
                nonlocal dirty_calls
                dirty_calls += 1
                real_mark_db_dirty()

            jm.mark_db_dirty = counting_mark_db_dirty
            in_flight = max_in_flight = 0
            real_delete_blob = store.delete_blob

            async def tracking_delete_blob(storage_key: str, remote_id: str = "") -> bool:
                nonlocal in_flight, max_in_flight
                in_flight += 1
                max_in_flight = max(max_in_flight, in_flight)
                try:
                    await asyncio.sleep(0.01)
                    return await real_delete_blob(storage_key, remote_id)
                finally:
                    in_flight -= 1

            store.delete_blob = tracking_delete_blob

            result = await jm.bulk_delete_jobs(job_ids)
            await jm.wait_cleanup()

            assert result["deleted"] == 8
            assert dirty_calls == 1
            assert 1 < max_in_flight <= 4
            active_names = {item["name"] for item in gd._files.values() if not item.get("trashed")}
            for job_id in job_ids:
                assert f"{job_id}.png" not in active_names
                assert job_id not in active_names
            assert "job.json" not in active_names
        finally:
            await jm.wait_cleanup()
            await store.close()
            await app[JOBS].store.close()


def _route_settings(tmp_path: Path) -> Settings:
    return Settings.from_env({
        "AUTH_DISABLED": "true",
        "STATE_DIR": str(tmp_path / "state"),
        "ARCHIVE_DIR": str(tmp_path / "archive"),
        "THUMBS_DIR": str(tmp_path / "thumbs"),
        "ARCHIVE_BACKEND": "local",
        "AGENT_TOKEN_FILE": "",
    })


async def _route_client(tmp_path: Path, store=None) -> tuple[web.Application, TestClient]:
    app = build_app(_route_settings(tmp_path), FakeColab(),
                    {"tiny": load_profile(ROOT / "tests/fixtures/profiles/tiny")},
                    run_background=False, run_dispatcher=False, store=store)
    app[JOBS].db.ensure_initialized()
    client = TestClient(TestServer(app))
    await client.start_server()
    return app, client


def _create_completed_job(jm: JobManager, job_id: str, **kwargs) -> dict:
    return jm.db.create_job(f"cp-{job_id}", "tiny", {}, job_id=job_id, status="completed",
                            created_at=1765382400.0, **kwargs)


async def test_archive_download_json_and_form_payload_valid_zip_with_manifest(tmp_path: Path) -> None:
    app, client = await _route_client(tmp_path)
    try:
        jm = app[JOBS]
        _create_completed_job(jm, "jobA", prompt_text="a red fox", seed=42)
        _create_completed_job(jm, "jobB")
        await _store_output(jm, "jobA", "render.png", b"A" * 5000)
        await _store_output(jm, "jobB", "render.png", b"B" * 10)

        resp = await client.post("/_gate/archive/download", json={"job_ids": ["jobA", "jobB"]})
        assert resp.status == 200
        assert resp.headers["Content-Type"] == "application/zip"
        assert resp.headers["Content-Disposition"].startswith('attachment; filename="comfy-archive-')
        with zipfile.ZipFile(io.BytesIO(await resp.read())) as zf:
            assert zf.testzip() is None
            names = zf.namelist()
            assert names == ["tiny_20251210_jobA_render.png", "tiny_20251210_jobB_render.png", "manifest.json"]
            assert zf.read(names[0]) == b"A" * 5000
            manifest = json.loads(zf.read("manifest.json"))
        assert manifest["count"] == 2 and manifest["errors"] == []
        first = next(f for f in manifest["files"] if f["job_id"] == "jobA")
        assert first["prompt_text"] == "a red fox" and first["seed"] == 42
        assert first["created_at"] == 1765382400.0 and first["entry"] == names[0]
        assert first["original_filename"] == "render.png" and first["size_bytes"] == 5000

        form = await client.post("/_gate/archive/download",
                                 data={"payload": json.dumps({"filter": {"profile": "tiny"}})})
        assert form.status == 200
        with zipfile.ZipFile(io.BytesIO(await form.read())) as zf:
            assert len(zf.namelist()) == 3
    finally:
        await client.close()


async def test_archive_download_dry_run_404_and_400(tmp_path: Path) -> None:
    app, client = await _route_client(tmp_path)
    try:
        jm = app[JOBS]
        _create_completed_job(jm, "jobA")
        _create_completed_job(jm, "empty")
        await _store_output(jm, "jobA", "one.png", b"1" * 100)
        await _store_output(jm, "jobA", "two.png", b"2" * 50)

        dry = await client.post("/_gate/archive/download", json={"job_ids": ["jobA", "empty"], "dry_run": True})
        assert await dry.json() == {"job_count": 1, "file_count": 2, "total_bytes": 150}

        none = await client.post("/_gate/archive/download", json={"job_ids": ["empty"]})
        assert none.status == 404 and (await none.json())["error"] == "no_outputs"

        for body in ({}, {"job_ids": []}, {"job_ids": "jobA"}, {"job_ids": [f"j{i}" for i in range(5001)]}):
            bad = await client.post("/_gate/archive/download", json=body)
            assert bad.status == 400, body
        broken = await client.post("/_gate/archive/download", data={"payload": "{not json"})
        assert broken.status == 400
    finally:
        await client.close()


async def test_archive_download_skips_missing_drive_blob_and_records_manifest_error(tmp_path: Path) -> None:
    async with FakeGDriveServer(tmp_path / "gdrive_srv") as gd:
        oauth_file = tmp_path / "oauth.json"
        gd.write_oauth_file(oauth_file)
        store = GoogleDriveStore(oauth_file, cache_dir=tmp_path / "cache")
        app, client = await _route_client(tmp_path, store=store)
        try:
            jm = app[JOBS]
            _create_completed_job(jm, "jobA")
            _create_completed_job(jm, "jobB")
            await _store_output(jm, "jobA", "kept.png", b"kept")
            gone = await _store_output(jm, "jobB", "gone.png", b"gone")
            assert await store.delete_blob(gone["storage_key"], gone["remote_id"])

            resp = await client.post("/_gate/archive/download", json={"job_ids": ["jobA", "jobB"]})
            assert resp.status == 200
            with zipfile.ZipFile(io.BytesIO(await resp.read())) as zf:
                assert zf.testzip() is None
                assert zf.namelist() == ["tiny_20251210_jobA_kept.png", "manifest.json"]
                manifest = json.loads(zf.read("manifest.json"))
            assert manifest["count"] == 1
            assert [(e["job_id"], e["asset_id"], e["filename"]) for e in manifest["errors"]] == [
                ("jobB", gone["id"], "gone.png")
            ]
        finally:
            await client.close()
            await store.close()


class _TrackingStream:
    def __init__(self, chunks: list[bytes], fail_after: bool = False) -> None:
        self._chunks = iter(chunks)
        self._fail_after = fail_after
        self.closed = False

    def __aiter__(self):
        return self

    async def __anext__(self) -> bytes:
        try:
            return next(self._chunks)
        except StopIteration as e:
            if self._fail_after:
                raise RuntimeError("upstream dropped mid-file") from e
            raise StopAsyncIteration from e

    async def aclose(self) -> None:
        self.closed = True


def _track_zip_files(monkeypatch) -> list[zipfile.ZipFile]:
    created: list[zipfile.ZipFile] = []

    class TrackedZipFile(zipfile.ZipFile):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            created.append(self)

    monkeypatch.setattr("gate.app.zipfile.ZipFile", TrackedZipFile)
    return created


class _FakeStreamStore(LocalArchiveStore):
    def __init__(self, root: Path, stream: _TrackingStream) -> None:
        super().__init__(root)
        self.stream = stream

    async def open_output_stream(self, storage_key: str, remote_id: str, range_header: str | None = None):
        return 200, {}, self.stream


async def test_archive_download_closes_stream_on_client_disconnect(tmp_path: Path, monkeypatch) -> None:
    stream = _TrackingStream([b"chunk1", b"chunk2"])
    zip_files = _track_zip_files(monkeypatch)
    app, client = await _route_client(tmp_path, store=_FakeStreamStore(tmp_path / "archive", stream))
    try:
        _create_completed_job(app[JOBS], "jobA")
        asset = app[JOBS].db.add_output_asset("sha", "a.png", "image/png", 12, "local", "archive/x/a.png")
        app[JOBS].db.link_job_asset("jobA", asset["id"], "output")
        writes = 0
        real_write = web.StreamResponse.write

        async def write_then_reset(self, data):
            nonlocal writes
            writes += 1
            if writes > 1:
                raise ConnectionResetError("client went away")
            return await real_write(self, data)

        monkeypatch.setattr(web.StreamResponse, "write", write_then_reset)
        resp = await client.post("/_gate/archive/download", json={"job_ids": ["jobA"]})
        await resp.read()
        assert stream.closed is True
        assert all(z.fp is None for z in zip_files)
    finally:
        await client.close()


async def test_archive_download_aborts_on_mid_file_failure(tmp_path: Path, monkeypatch) -> None:
    stream = _TrackingStream([b"partial"], fail_after=True)
    zip_files = _track_zip_files(monkeypatch)
    app, client = await _route_client(tmp_path, store=_FakeStreamStore(tmp_path / "archive", stream))
    try:
        _create_completed_job(app[JOBS], "jobA")
        asset = app[JOBS].db.add_output_asset("sha", "a.png", "image/png", 12, "local", "archive/x/a.png")
        app[JOBS].db.link_job_asset("jobA", asset["id"], "output")
        resp = await client.post("/_gate/archive/download", json={"job_ids": ["jobA"]})
        with pytest.raises(aiohttp.ClientPayloadError):
            await resp.read()
        assert stream.closed is True
        assert all(z.fp is None for z in zip_files)
    finally:
        await client.close()


async def test_bulk_delete_route_dry_run_then_execute_with_ids(tmp_path: Path) -> None:
    app, client = await _route_client(tmp_path)
    try:
        jm = app[JOBS]
        for job_id in ("jobA", "jobB"):
            _create_completed_job(jm, job_id)
        _create_completed_job(jm, "pinned1", pinned=True)
        jm.db.create_job("cp-q", "tiny", {}, job_id="queued1", status="queued")

        dry = await client.post("/_gate/jobs/bulk-delete", json={"filter": {"profile": "tiny"}, "dry_run": True})
        assert dry.status == 200
        plan = await dry.json()
        assert sorted(plan["ids"]) == ["jobA", "jobB"]
        assert plan["pinned_ids"] == ["pinned1"] and plan["skipped_active"] == 1
        assert jm.db.get_job("jobA", include_prompt=False) is not None

        done = await client.post("/_gate/jobs/bulk-delete", json={"job_ids": plan["ids"] + plan["pinned_ids"],
                                                                   "include_pinned": True})
        assert done.status == 200
        result = await done.json()
        assert result["deleted"] == 3 and result["skipped_pinned"] == 0
        await jm.wait_cleanup()
        remaining = (await (await client.get("/_gate/jobs")).json())["jobs"]
        assert [j["id"] for j in remaining] == ["queued1"]
    finally:
        await client.close()


async def test_bulk_delete_route_rejects_non_json_and_filter_execute(tmp_path: Path) -> None:
    app, client = await _route_client(tmp_path)
    try:
        _create_completed_job(app[JOBS], "jobA")
        plain = await client.post("/_gate/jobs/bulk-delete", data=json.dumps({"job_ids": ["jobA"]}),
                                  headers={"Content-Type": "text/plain"})
        assert plain.status == 415
        filtered = await client.post("/_gate/jobs/bulk-delete", json={"filter": {"profile": "tiny"}})
        assert filtered.status == 400
        empty = await client.post("/_gate/jobs/bulk-delete", json={})
        assert empty.status == 400
        assert app[JOBS].db.get_job("jobA", include_prompt=False) is not None
    finally:
        await client.close()


BULK_UI_IDS = [
    "arch-bulk-bar", "arch-select-all", "arch-sel-count", "arch-sel-matching-btn", "arch-bulk-download-btn",
    "arch-bulk-delete-btn", "arch-sel-clear-btn", "arch-bulk-del-modal", "arch-bulk-del-msg",
    "arch-bulk-del-pinned-wrap", "arch-bulk-del-pinned", "arch-bulk-del-confirm", "arch-bulk-del-cancel",
    "arch-dl-form", "arch-dl-payload",
]
BULK_I18N_KEYS = [
    "archive_select_all", "archive_selected_count", "archive_select_matching", "archive_all_matching_selected",
    "archive_bulk_download", "archive_bulk_delete", "archive_clear_selection", "archive_select_job",
    "archive_download_starting", "archive_download_none", "archive_bulk_del_title", "archive_bulk_del_msg",
    "archive_bulk_del_skipped", "archive_bulk_del_pinned", "archive_bulk_del_nothing", "archive_bulk_del_confirm",
    "archive_bulk_del_cancel", "archive_bulk_deleted",
]


def test_archive_ui_has_bulk_controls_and_bilingual_i18n() -> None:
    html = (ROOT / "apps/gate/web/index.html").read_text(encoding="utf-8")
    for element_id in BULK_UI_IDS:
        assert f'id="{element_id}"' in html, f"missing id={element_id!r}"
    assert 'name="arch-dl-frame"' in html and 'target="arch-dl-frame"' in html
    assert 'action="/_gate/archive/download"' in html
    assert "/_gate/jobs/bulk-delete" in html
    assert '"bulk_deleted"' in html
    english = html[html.index("\n en:{"):html.index("\n zh:{")]
    chinese = html[html.index("\n zh:{"):html.index("\nfunction t(")]
    for key in BULK_I18N_KEYS:
        assert f"{key}:" in english, f"missing en key {key}"
        assert f"{key}:" in chinese, f"missing zh key {key}"


async def test_bulk_delete_skips_job_the_dispatcher_starts_mid_delete(tmp_path: Path) -> None:
    jm = _local_job_manager(tmp_path)
    for job_id, created_at in (("first", 2000.0), ("retried", 1000.0)):
        jm.db.create_job(f"cp-{job_id}", "tiny", {}, job_id=job_id, status="interrupted", created_at=created_at)
    real_delete_job_record = jm._delete_job_record

    def dispatcher_picks_up_retried(job_id: str, delete_files: bool):
        if job_id == "first":
            # what the dispatcher does when queue auto-retry picks an interrupted job
            jm._active_job_id = "retried"
            jm.db.update_job_status("retried", "running")
        return real_delete_job_record(job_id, delete_files)

    jm._delete_job_record = dispatcher_picks_up_retried
    result = await jm.bulk_delete_jobs(["first", "retried"])
    assert result["ids"] == ["first"] and result["skipped_active"] == 1
    assert jm.db.get_job("retried", include_prompt=False) is not None
