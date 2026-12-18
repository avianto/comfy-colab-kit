from __future__ import annotations

import asyncio
import hashlib
import os
import time
import uuid
from pathlib import Path

import pytest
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


def _local_job_manager(tmp_path: Path) -> JobManager:
    settings = Settings.from_env({
        "AUTH_DISABLED": "true",
        "STATE_DIR": str(tmp_path / "state"),
        "ARCHIVE_DIR": str(tmp_path / "archive"),
        "THUMBS_DIR": str(tmp_path / "thumbs"),
        "AGENT_TOKEN_FILE": "",
    })
    app = build_app(
        settings,
        FakeColab(),
        {"tiny": load_profile(ROOT / "tests/fixtures/profiles/tiny")},
        run_background=False,
        run_dispatcher=False,
    )
    return app[JOBS]


@pytest.mark.asyncio
async def test_delete_job_cascades_unshared_input_and_cleans_empty_prefix(tmp_path: Path) -> None:
    jm = _local_job_manager(tmp_path)
    asset = await jm.store_input_bytes("only.png", TINY_PNG, "image/png")
    blob_path = tmp_path / "archive" / asset["storage_key"]
    thumb_path = tmp_path / "thumbs" / asset["thumb_relpath"]
    assert blob_path.is_file()
    assert thumb_path.is_file()

    job = jm.db.create_job(client_prompt_id=str(uuid.uuid4()), profile_id="tiny", prompt_json={}, status="completed")
    jm.db.link_job_asset(job["id"], asset["id"], "input")

    assert await jm.delete_job(job["id"], delete_files=True)
    await jm.wait_cleanup()

    assert jm.db.get_asset(asset["id"]) is None
    assert not blob_path.exists()
    assert not blob_path.parent.exists()
    assert not thumb_path.exists()


@pytest.mark.asyncio
async def test_delete_job_keeps_shared_input_until_last_job_deleted(tmp_path: Path) -> None:
    jm = _local_job_manager(tmp_path)
    asset = await jm.store_input_bytes("shared.png", TINY_PNG, "image/png")
    blob_path = tmp_path / "archive" / asset["storage_key"]
    thumb_path = tmp_path / "thumbs" / asset["thumb_relpath"]

    j1 = jm.db.create_job(client_prompt_id=str(uuid.uuid4()), profile_id="tiny", prompt_json={}, status="completed")
    j2 = jm.db.create_job(client_prompt_id=str(uuid.uuid4()), profile_id="tiny", prompt_json={}, status="completed")
    jm.db.link_job_asset(j1["id"], asset["id"], "input")
    jm.db.link_job_asset(j2["id"], asset["id"], "input")

    assert await jm.delete_job(j1["id"], delete_files=True)
    await jm.wait_cleanup()
    assert jm.db.get_asset(asset["id"]) is not None
    assert blob_path.is_file()
    assert thumb_path.is_file()

    assert await jm.delete_job(j2["id"], delete_files=True)
    await jm.wait_cleanup()
    assert jm.db.get_asset(asset["id"]) is None
    assert not blob_path.exists()
    assert not thumb_path.exists()


@pytest.mark.asyncio
async def test_delete_job_alias_deduplication_preserves_shared_blob_and_thumb(tmp_path: Path) -> None:
    jm = _local_job_manager(tmp_path)
    a1 = await jm.store_input_bytes("a.png", TINY_PNG, "image/png")
    a2 = await jm.store_input_bytes("b.png", TINY_PNG, "image/png")
    assert a1["id"] != a2["id"]
    assert a1["storage_key"] == a2["storage_key"]
    assert a1["thumb_relpath"] == a2["thumb_relpath"]

    blob_path = tmp_path / "archive" / a1["storage_key"]
    thumb_path = tmp_path / "thumbs" / a1["thumb_relpath"]

    j1 = jm.db.create_job(client_prompt_id=str(uuid.uuid4()), profile_id="tiny", prompt_json={}, status="completed")
    j2 = jm.db.create_job(client_prompt_id=str(uuid.uuid4()), profile_id="tiny", prompt_json={}, status="completed")
    jm.db.link_job_asset(j1["id"], a1["id"], "input")
    jm.db.link_job_asset(j2["id"], a2["id"], "input")

    assert await jm.delete_job(j1["id"], delete_files=True)
    await jm.wait_cleanup()
    assert jm.db.get_asset(a1["id"]) is None
    assert jm.db.get_asset(a2["id"]) is not None
    assert blob_path.is_file()
    assert thumb_path.is_file()

    assert await jm.delete_job(j2["id"], delete_files=True)
    await jm.wait_cleanup()
    assert jm.db.get_asset(a2["id"]) is None
    assert not blob_path.exists()
    assert not thumb_path.exists()


@pytest.mark.asyncio
async def test_cleanup_unused_inputs_dry_run_grace_period_strays_and_reupload(tmp_path: Path) -> None:
    jm = _local_job_manager(tmp_path)
    now = time.time()

    # 1. Referenced input (must never be deleted even if old)
    kept = await jm.store_input_bytes("kept.png", TINY_PNG + b"kept", "image/png")
    job = jm.db.create_job(client_prompt_id=str(uuid.uuid4()), profile_id="tiny", prompt_json={}, status="completed")
    jm.db.link_job_asset(job["id"], kept["id"], "input")

    # 2. Old unreferenced input (should be swept)
    old_orphan = await jm.store_input_bytes("old.png", TINY_PNG + b"old", "image/png")
    with jm.db._get_conn() as conn:
        conn.execute("UPDATE assets SET created_at = ? WHERE id = ?", (now - 7200, old_orphan["id"]))

    # 3. Fresh unreferenced input (protected by 3600s grace period)
    fresh_orphan = await jm.store_input_bytes("fresh.png", TINY_PNG + b"fresh", "image/png")

    # 4. Old unreferenced input that gets re-uploaded (refreshes created_at and protects it)
    reuploaded = await jm.store_input_bytes("reup.png", TINY_PNG + b"reup", "image/png")
    with jm.db._get_conn() as conn:
        conn.execute("UPDATE assets SET created_at = ? WHERE id = ?", (now - 7200, reuploaded["id"]))
    await jm.store_input_bytes("reup.png", TINY_PNG + b"reup", "image/png")

    # 5. Stray disk files (one old, one fresh)
    stray_old = tmp_path / "archive" / "inputs" / "zz" / "stray_old.png"
    stray_old.parent.mkdir(parents=True, exist_ok=True)
    stray_old.write_bytes(b"stray-old-bytes")
    os.utime(stray_old, (now - 7200, now - 7200))

    stray_thumb_old = tmp_path / "thumbs" / "_inputs" / "stray_thumb.webp"
    stray_thumb_old.parent.mkdir(parents=True, exist_ok=True)
    stray_thumb_old.write_bytes(b"stray-thumb")
    os.utime(stray_thumb_old, (now - 7200, now - 7200))

    stray_fresh = tmp_path / "archive" / "inputs" / "yy" / "stray_fresh.png"
    stray_fresh.parent.mkdir(parents=True, exist_ok=True)
    stray_fresh.write_bytes(b"stray-fresh")

    dry = await jm.cleanup_unused_inputs(min_age_s=3600.0, dry_run=True)
    assert dry["ok"] is True
    assert dry["dry_run"] is True
    assert dry["deleted_rows"] == 1
    assert dry["deleted_blobs"] == 1
    assert dry["deleted_thumbs"] == 1
    assert dry["stray_files"] == 1
    assert dry["stray_thumbs"] == 1
    assert dry["freed_bytes"] > 0
    assert (tmp_path / "archive" / old_orphan["storage_key"]).is_file()
    assert stray_old.is_file()

    res = await jm.cleanup_unused_inputs(min_age_s=3600.0, dry_run=False)
    assert res["deleted_rows"] == 1
    assert res["deleted_blobs"] == 1
    assert res["deleted_thumbs"] == 1
    assert res["stray_files"] == 1
    assert res["stray_thumbs"] == 1

    assert jm.db.get_asset(kept["id"]) is not None
    assert (tmp_path / "archive" / kept["storage_key"]).is_file()
    assert jm.db.get_asset(old_orphan["id"]) is None
    assert not (tmp_path / "archive" / old_orphan["storage_key"]).exists()
    assert not (tmp_path / "thumbs" / old_orphan["thumb_relpath"]).exists()
    assert jm.db.get_asset(fresh_orphan["id"]) is not None
    assert jm.db.get_asset(reuploaded["id"]) is not None
    assert not stray_old.exists()
    assert not stray_thumb_old.exists()
    assert stray_fresh.is_file()


@pytest.mark.asyncio
async def test_cleanup_unused_inputs_gdrive_deletes_orphan_and_keeps_referenced(tmp_path: Path) -> None:
    async with FakeGDriveServer(tmp_path / "gdrive_srv") as gd:
        oauth_file = tmp_path / "oauth.json"
        gd.write_oauth_file(oauth_file)
        store = GoogleDriveStore(oauth_file, cache_dir=tmp_path / "cache")
        db = GateDB(tmp_path / "state" / "gate.db")
        db.ensure_initialized()
        settings = Settings.from_env({
            "AUTH_DISABLED": "true",
            "STATE_DIR": str(tmp_path / "state"),
            "AGENT_TOKEN_FILE": "",
        })
        app = build_app(
            settings,
            FakeColab(),
            {"tiny": load_profile(ROOT / "tests/fixtures/profiles/tiny")},
            run_background=False,
            run_dispatcher=False,
        )
        jm = JobManager(settings, app[SESSION], app[JOBS].proxy, db, store, thumbs_dir=tmp_path / "thumbs")
        try:
            kept_bytes = b"gdrive-kept"
            kept_meta = await store.put_input(hashlib.sha256(kept_bytes).hexdigest(), ".png", kept_bytes, "image/png")
            kept_asset = db.upsert_input_asset(
                sha256=kept_meta.sha256,
                filename="kept.png",
                mime="image/png",
                size_bytes=kept_meta.size_bytes,
                storage_backend=kept_meta.storage_backend,
                storage_key=kept_meta.storage_key,
                remote_id=kept_meta.remote_id,
            )
            job = db.create_job(client_prompt_id=str(uuid.uuid4()), profile_id="tiny", prompt_json={}, status="completed")
            db.link_job_asset(job["id"], kept_asset["id"], "input")

            orp_bytes = b"gdrive-orphan"
            orp_meta = await store.put_input(hashlib.sha256(orp_bytes).hexdigest(), ".png", orp_bytes, "image/png")
            orp_asset = db.upsert_input_asset(
                sha256=orp_meta.sha256,
                filename="orphan.png",
                mime="image/png",
                size_bytes=orp_meta.size_bytes,
                storage_backend=orp_meta.storage_backend,
                storage_key=orp_meta.storage_key,
                remote_id=orp_meta.remote_id,
            )

            res = await jm.cleanup_unused_inputs(min_age_s=0.0, dry_run=False)
            assert res["deleted_rows"] == 1
            assert res["deleted_blobs"] == 1
            assert db.get_asset(kept_asset["id"]) is not None
            assert db.get_asset(orp_asset["id"]) is None
            assert not gd._files[kept_meta.remote_id].get("trashed")
            assert orp_meta.remote_id not in gd._files
            assert not (tmp_path / "cache" / orp_meta.storage_key).exists()
            assert (tmp_path / "cache" / kept_meta.storage_key).is_file()
        finally:
            await jm.wait_cleanup()
            await store.close()
            await app[JOBS].store.close()


@pytest.mark.asyncio
async def test_session_transition_from_ready_triggers_orphan_sweep(tmp_path: Path) -> None:
    jm = _local_job_manager(tmp_path)
    now = time.time()
    old_orphan = await jm.store_input_bytes("old.png", TINY_PNG + b"old", "image/png")
    fresh_orphan = await jm.store_input_bytes("fresh.png", TINY_PNG + b"fresh", "image/png")
    with jm.db._get_conn() as conn:
        conn.execute("UPDATE assets SET created_at = ? WHERE id = ?", (now - 7200, old_orphan["id"]))

    jm.session.machine.to(State.ALLOCATING, "alloc")
    jm.session.machine.to(State.INSTALLING, "inst")
    jm.session.machine.to(State.READY, "ready")
    jm.session.machine.to(State.STOPPING, "stop")
    await jm.wait_cleanup()

    assert jm.db.get_asset(old_orphan["id"]) is None
    assert not (tmp_path / "archive" / old_orphan["storage_key"]).exists()
    assert jm.db.get_asset(fresh_orphan["id"]) is not None


@pytest.mark.asyncio
async def test_storage_cleanup_inputs_route_respects_state_and_dry_run(tmp_path: Path) -> None:
    settings = Settings.from_env({
        "AUTH_DISABLED": "true",
        "STATE_DIR": str(tmp_path / "state"),
        "ARCHIVE_DIR": str(tmp_path / "archive"),
        "THUMBS_DIR": str(tmp_path / "thumbs"),
        "AGENT_TOKEN_FILE": "",
    })
    app = build_app(
        settings,
        FakeColab(),
        {"tiny": load_profile(ROOT / "tests/fixtures/profiles/tiny")},
        run_background=False,
        run_dispatcher=False,
    )
    client = TestClient(TestServer(app))
    await client.start_server()
    try:
        jm = app[JOBS]
        fresh = await jm.store_input_bytes("fresh.png", TINY_PNG, "image/png")

        # While READY, default min_age_s is 3600 so fresh orphan is kept
        app[SESSION].machine.to(State.ALLOCATING, "alloc")
        app[SESSION].machine.to(State.INSTALLING, "inst")
        app[SESSION].machine.to(State.READY, "ready")
        r_ready = await client.post("/_gate/storage/cleanup-inputs", json={"dry_run": True})
        assert r_ready.status == 200
        d_ready = await r_ready.json()
        assert d_ready["min_age_s"] == 3600.0
        assert d_ready["deleted_rows"] == 0

        # While SLEEPING, default min_age_s is 0 so fresh orphan is swept
        app[SESSION].machine.to(State.STOPPING, "stop")
        app[SESSION].machine.to(State.SLEEPING, "sleep")
        await jm.wait_cleanup()

        r_sleep = await client.post("/_gate/storage/cleanup-inputs")
        assert r_sleep.status == 200
        d_sleep = await r_sleep.json()
        assert d_sleep["min_age_s"] == 0.0
        assert d_sleep["deleted_rows"] == 1
        assert jm.db.get_asset(fresh["id"]) is None
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_cleanup_unused_inputs_dry_run_does_not_double_count_db_orphans(tmp_path: Path) -> None:
    jm = _local_job_manager(tmp_path)
    await jm.store_input_bytes("orphan.png", TINY_PNG, "image/png")

    dry = await jm.cleanup_unused_inputs(min_age_s=0.0, dry_run=True)
    assert dry["deleted_rows"] == 1
    assert dry["deleted_blobs"] == 1
    assert dry["deleted_thumbs"] == 1
    assert dry["stray_files"] == 0
    assert dry["stray_thumbs"] == 0

    res = await jm.cleanup_unused_inputs(min_age_s=0.0, dry_run=False)
    assert res["deleted_rows"] == 1
    assert res["deleted_blobs"] == 1
    assert res["deleted_thumbs"] == 1
    assert res["stray_files"] == 0
    assert res["stray_thumbs"] == 0
    assert dry["freed_bytes"] == res["freed_bytes"]
