from __future__ import annotations

import hashlib
import uuid
from pathlib import Path
from typing import Any

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gate.app import JOBS, SESSION, build_app
from gate.config import Settings
from gate.db import GateDB
from gate.gdrive import GoogleDriveStore
from gate.profiles import load_profile
from gate.queue import JobManager
from gate.state import State
from gate.storage import LocalArchiveStore
from tests.fake_gdrive import FakeGDriveServer
from tests.fakes import FakeColab

ROOT = Path(__file__).resolve().parent.parent

TINY_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x06\x00\x00\x00\x1f\x15c4\x00\x00\x00\rIDATx\x9cc`\x00\x02\x00"
    b"\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
)


@pytest.mark.asyncio
async def test_deleted_job_never_resurrects_from_history_sync(tmp_path: Path) -> None:
    pid = str(uuid.uuid4())
    history_payload = {
        pid: {
            "prompt": [
                0,
                pid,
                {
                    "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "test video"}},
                    "3": {"class_type": "KSampler", "inputs": {"seed": 77, "positive": ["6", 0]}},
                },
                {},
                [],
            ],
            "outputs": {
                "9": {"images": [{"filename": "clip.png", "subfolder": "", "type": "output"}]}
            },
            "status": {"status_str": "success", "completed": True, "messages": []},
        }
    }
    history_deletes: list[Any] = []

    async def handle_stats(_req: web.Request) -> web.Response:
        return web.json_response({"devices": [{"name": "NVIDIA L4"}]})

    async def handle_queue(_req: web.Request) -> web.Response:
        return web.json_response({"queue_running": [], "queue_pending": []})

    async def handle_history_get(_req: web.Request) -> web.Response:
        return web.json_response(history_payload)

    async def handle_history_post(req: web.Request) -> web.Response:
        body = await req.json()
        history_deletes.append(body)
        return web.json_response({"ok": True})

    async def handle_view(_req: web.Request) -> web.Response:
        return web.Response(body=TINY_PNG, content_type="image/png")

    backend = web.Application()
    backend.router.add_get("/system_stats", handle_stats)
    backend.router.add_get("/queue", handle_queue)
    backend.router.add_get("/history", handle_history_get)
    backend.router.add_post("/history", handle_history_post)
    backend.router.add_get("/view", handle_view)

    backend_srv = TestServer(backend)
    await backend_srv.start_server()
    try:
        settings = Settings.from_env({
            "AUTH_DISABLED": "true",
            "STATE_DIR": str(tmp_path / "state"),
            "ARCHIVE_DIR": str(tmp_path / "archive"),
            "THUMBS_DIR": str(tmp_path / "thumbs"),
            "ARCHIVE_BACKEND": "local",
            "DEFAULT_PROFILE": "tiny",
            "BACKEND_URL": f"http://127.0.0.1:{backend_srv.port}",
            "AGENT_TOKEN_FILE": "",
        })
        profiles = {"tiny": load_profile(ROOT / "tests/fixtures/profiles/tiny")}
        app = build_app(settings, FakeColab(), profiles, run_background=False, run_dispatcher=False)
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            app[SESSION].machine.profile = "tiny"
            app[SESSION].machine.to(State.ALLOCATING, "alloc")
            app[SESSION].machine.to(State.INSTALLING, "inst")
            app[SESSION].machine.to(State.READY, "ready for test")
            app[JOBS].proxy.backend = f"http://127.0.0.1:{backend_srv.port}"

            sync1 = await client.post("/_gate/jobs/sync")
            assert sync1.status == 200
            assert await sync1.json() == {"ok": True, "ingested": 1}

            jobs = (await (await client.get("/_gate/jobs")).json())["jobs"]
            assert len(jobs) == 1
            job_id = jobs[0]["id"]

            del_resp = await client.delete(f"/_gate/jobs/{job_id}?delete_files=1")
            assert del_resp.status == 200
            await app[JOBS].wait_cleanup()

            assert history_deletes == [{"delete": [pid]}]
            assert app[JOBS].db.is_prompt_deleted(pid) is True

            # Even if ComfyUI /history still returns pid, sync must not re-ingest it
            sync2 = await client.post("/_gate/jobs/sync")
            assert sync2.status == 200
            assert await sync2.json() == {"ok": True, "ingested": 0}
            assert (await (await client.get("/_gate/jobs")).json())["total"] == 0

            # Tombstone survives gate restart (fresh JobManager on same GateDB)
            restarted_jm = JobManager(
                settings,
                app[SESSION],
                app[JOBS].proxy,
                app[JOBS].db,
                app[JOBS].store,
                thumbs_dir=app[JOBS].thumbs_dir,
            )
            assert await restarted_jm.sync_backend_history() == 0
        finally:
            await client.close()
    finally:
        await backend_srv.close()


@pytest.mark.asyncio
async def test_gdrive_delete_job_cleans_blob_manifest_and_empty_folder(tmp_path: Path) -> None:
    async with FakeGDriveServer(tmp_path / "gdrive_srv") as gd:
        oauth_file = tmp_path / "oauth.json"
        gd.write_oauth_file(oauth_file)
        store = GoogleDriveStore(oauth_file, cache_dir=tmp_path / "cache")
        db = GateDB(tmp_path / "state" / "gate.db")
        db.ensure_initialized()

        settings = Settings.from_env({"AUTH_DISABLED": "true", "STATE_DIR": str(tmp_path / "state"), "AGENT_TOKEN_FILE": ""})
        app = build_app(settings, FakeColab(), {"tiny": load_profile(ROOT / "tests/fixtures/profiles/tiny")},
                        run_background=False, run_dispatcher=False)
        jm = JobManager(settings, app[SESSION], app[JOBS].proxy, db, store, thumbs_dir=tmp_path / "thumbs")

        try:
            async def _bytes_stream(payload: bytes):
                yield payload

            in_bytes = b"shared-input"
            in_sha = hashlib.sha256(in_bytes).hexdigest()
            in_meta = await store.put_input(in_sha, ".png", in_bytes, "image/png")
            in_asset = db.upsert_input_asset(
                sha256=in_meta.sha256,
                filename="ref.png",
                mime="image/png",
                size_bytes=in_meta.size_bytes,
                storage_backend=in_meta.storage_backend,
                storage_key=in_meta.storage_key,
                remote_id=in_meta.remote_id,
            )

            job = db.create_job(
                client_prompt_id=str(uuid.uuid4()),
                profile_id="tiny",
                prompt_json={"1": {"class_type": "SaveImage", "inputs": {}}},
                status="completed",
                created_at=1765382400.0,
            )
            out_bytes = b"video-payload"
            out_meta = await store.put_output_stream(
                "tiny",
                "2025-12",
                job["id"],
                "vid.mp4",
                _bytes_stream(out_bytes),
                len(out_bytes),
                "video/mp4",
            )
            await store.put_job_manifest("tiny", "2025-12", job["id"], {"id": job["id"]})
            out_asset = db.add_output_asset(
                sha256=out_meta.sha256,
                filename="vid.mp4",
                mime="video/mp4",
                size_bytes=out_meta.size_bytes,
                storage_backend=out_meta.storage_backend,
                storage_key=out_meta.storage_key,
                remote_id=out_meta.remote_id,
            )
            # Shared input stays untrashed while another job still references it;
            # unshared input is deleted along with the job's outputs.
            shared_bytes = b"still-shared-input"
            shared_sha = hashlib.sha256(shared_bytes).hexdigest()
            shared_meta = await store.put_input(shared_sha, ".png", shared_bytes, "image/png")
            shared_asset = db.upsert_input_asset(
                sha256=shared_meta.sha256,
                filename="shared.png",
                mime="image/png",
                size_bytes=shared_meta.size_bytes,
                storage_backend=shared_meta.storage_backend,
                storage_key=shared_meta.storage_key,
                remote_id=shared_meta.remote_id,
            )
            other_job = db.create_job(
                client_prompt_id=str(uuid.uuid4()),
                profile_id="tiny",
                prompt_json={"1": {"class_type": "SaveImage", "inputs": {}}},
                status="completed",
                created_at=1765382400.0,
            )
            db.link_job_asset(other_job["id"], shared_asset["id"], "input")

            db.link_job_asset(job["id"], in_asset["id"], "input")
            db.link_job_asset(job["id"], shared_asset["id"], "input", idx=1)
            db.link_job_asset(job["id"], out_asset["id"], "output")

            assert await jm.delete_job(job["id"], delete_files=True) == "deleted"
            await jm.wait_cleanup()

            active_names = {item["name"] for item in gd._files.values() if not item.get("trashed")}
            assert "vid.mp4" not in active_names
            assert "job.json" not in active_names
            assert job["id"] not in active_names
            assert in_meta.remote_id not in gd._files
            assert shared_meta.remote_id in gd._files
            assert not gd._files[shared_meta.remote_id].get("trashed")
        finally:
            await jm.wait_cleanup()
            await store.close()
            await app[JOBS].store.close()


@pytest.mark.asyncio
async def test_local_store_delete_job_dir_removes_manifest_and_empty_dir(tmp_path: Path) -> None:
    store = LocalArchiveStore(tmp_path / "archive")
    await store.put_job_manifest("tiny", "2026-12", "job_empty", {"id": "job_empty"})
    job_dir = tmp_path / "archive" / "archive" / "tiny" / "2026-12" / "job_empty"
    assert (job_dir / "job.json").is_file()

    assert await store.delete_job_dir("archive/tiny/2026-12/job_empty") is True
    assert not job_dir.exists()

    await store.put_job_manifest("tiny", "2026-12", "job_nonempty", {"id": "job_nonempty"})
    nonempty_dir = tmp_path / "archive" / "archive" / "tiny" / "2026-12" / "job_nonempty"
    (nonempty_dir / "keep.mp4").write_bytes(b"keep")

    assert await store.delete_job_dir("archive/tiny/2026-12/job_nonempty") is True
    assert not (nonempty_dir / "job.json").exists()
    assert (nonempty_dir / "keep.mp4").is_file()


@pytest.mark.asyncio
async def test_failed_history_archive_is_retried_on_next_sync(tmp_path: Path) -> None:
    pid = str(uuid.uuid4())
    history_payload = {
        pid: {
            "prompt": [0, pid, {"3": {"class_type": "KSampler", "inputs": {"seed": 1}}}, {}, []],
            "outputs": {"9": {"images": [{"filename": "clip.png", "subfolder": "", "type": "output"}]}},
            "status": {"status_str": "success", "completed": True, "messages": []},
        }
    }
    view_calls = 0

    async def handle_history_get(_req: web.Request) -> web.Response:
        return web.json_response(history_payload)

    async def handle_view(_req: web.Request) -> web.Response:
        nonlocal view_calls
        view_calls += 1
        if view_calls == 1:
            return web.Response(status=503)
        return web.Response(body=TINY_PNG, content_type="image/png")

    backend = web.Application()
    backend.router.add_get("/history", handle_history_get)
    backend.router.add_get("/view", handle_view)
    backend_srv = TestServer(backend)
    await backend_srv.start_server()
    try:
        settings = Settings.from_env({
            "AUTH_DISABLED": "true",
            "STATE_DIR": str(tmp_path / "state"),
            "ARCHIVE_DIR": str(tmp_path / "archive"),
            "THUMBS_DIR": str(tmp_path / "thumbs"),
            "ARCHIVE_BACKEND": "local",
            "DEFAULT_PROFILE": "tiny",
            "BACKEND_URL": f"http://127.0.0.1:{backend_srv.port}",
            "AGENT_TOKEN_FILE": "",
        })
        app = build_app(settings, FakeColab(), {"tiny": load_profile(ROOT / "tests/fixtures/profiles/tiny")},
                        run_background=False, run_dispatcher=False)
        jm = app[JOBS]
        jm.proxy.backend = f"http://127.0.0.1:{backend_srv.port}"
        app[SESSION].machine.profile = "tiny"
        app[SESSION].machine.to(State.ALLOCATING, "alloc")
        app[SESSION].machine.to(State.INSTALLING, "inst")
        app[SESSION].machine.to(State.READY, "ready for test")
        try:
            assert await jm.sync_backend_history() == 0
            assert view_calls == 1
            assert jm.db.is_prompt_deleted(pid) is False
            assert await jm.sync_backend_history() == 1
        finally:
            await jm.proxy.close()
    finally:
        await backend_srv.close()


def _local_job_manager(tmp_path: Path) -> JobManager:
    settings = Settings.from_env({"AUTH_DISABLED": "true", "STATE_DIR": str(tmp_path / "state"), "AGENT_TOKEN_FILE": ""})
    app = build_app(settings, FakeColab(), {"tiny": load_profile(ROOT / "tests/fixtures/profiles/tiny")},
                    run_background=False, run_dispatcher=False)
    db = GateDB(tmp_path / "state" / "gate.db")
    db.ensure_initialized()
    return JobManager(settings, app[SESSION], app[JOBS].proxy, db, LocalArchiveStore(tmp_path / "archive"),
                      thumbs_dir=tmp_path / "thumbs")


@pytest.mark.asyncio
async def test_delete_refuses_running_and_archiving_jobs(tmp_path: Path) -> None:
    jm = _local_job_manager(tmp_path)
    for status in ("running", "archiving"):
        job = jm.db.create_job(client_prompt_id=str(uuid.uuid4()), profile_id="tiny",
                               prompt_json={}, status=status)
        assert await jm.delete_job(job["id"], delete_files=True) == "active"
        assert jm.db.get_job(job["id"], include_prompt=False) is not None
    assert await jm.delete_job("missing") == "not_found"


@pytest.mark.asyncio
async def test_delete_refuses_canceled_job_still_being_archived(tmp_path: Path) -> None:
    jm = _local_job_manager(tmp_path)
    job = jm.db.create_job(client_prompt_id=str(uuid.uuid4()), profile_id="tiny",
                           prompt_json={}, status="archiving")
    jm._active_job_id = job["id"]
    _job, code = await jm.cancel_job(job["id"])
    assert code == "" and jm.db.get_job(job["id"], include_prompt=False)["status"] == "canceled"
    assert await jm.delete_job(job["id"]) == "active"
    jm._active_job_id = None
    assert await jm.delete_job(job["id"]) == "deleted"


@pytest.mark.asyncio
async def test_delete_removes_manifest_in_started_at_month(tmp_path: Path) -> None:
    jm = _local_job_manager(tmp_path)
    november_end, december_start = 1764547140.0, 1764547260.0
    job = jm.db.create_job(client_prompt_id=str(uuid.uuid4()), profile_id="tiny", prompt_json={},
                           status="queued", created_at=november_end)
    jm.db.update_job_status(job["id"], "failed", started_at=december_start)
    await jm.store.put_job_manifest("tiny", "2025-12", job["id"], {"id": job["id"]})
    job_dir = tmp_path / "archive" / "archive" / "tiny" / "2025-12" / job["id"]
    assert (job_dir / "job.json").is_file()

    assert await jm.delete_job(job["id"], delete_files=True) == "deleted"
    await jm.wait_cleanup()
    assert not job_dir.exists()
