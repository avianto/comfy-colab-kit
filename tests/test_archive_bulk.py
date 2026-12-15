from __future__ import annotations

from pathlib import Path

from gate.db import GateDB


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
