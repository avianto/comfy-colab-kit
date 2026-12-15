from __future__ import annotations

import asyncio
from pathlib import Path

from gate.app import JOBS, SESSION, build_app
from gate.config import Settings
from gate.db import GateDB
from gate.gdrive import GoogleDriveStore
from gate.profiles import load_profile
from gate.queue import JobManager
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
