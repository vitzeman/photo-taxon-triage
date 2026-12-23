"""FastAPI integration tests covering health, jobs, overrides, review, and exports."""

from __future__ import annotations

import csv
import io
import os
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient

from conftest import EXAMPLE_TAXONOMY_PATH, MockClassifierBackend
from image_classifier.api.app import create_app
from image_classifier.config import Settings
from image_classifier.db.models import ClassificationJob, utcnow
from image_classifier.db.session import create_db_engine, create_session_factory, init_db


def test_api_full_workflow(tmp_path: Path, sample_images_dir: Path) -> None:
    cfg = Settings(
        images_dir=sample_images_dir,
        taxonomy_path=EXAMPLE_TAXONOMY_PATH,
        database_url=f"sqlite:///{tmp_path / 'api.db'}",
        thumbnail_dir=tmp_path / "thumbs",
        frontend_dist_dir=tmp_path / "nonexistent_dist",
    )
    app = create_app(settings=cfg, backend=MockClassifierBackend())

    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["backend"]["model_ready"] is True

        tax = client.get("/api/taxonomy")
        assert tax.status_code == 200
        assert len(tax.json()["questions"]) >= 4

        # Trigger scan job and wait for completion.
        scan_resp = client.post("/api/jobs/scan")
        assert scan_resp.status_code == 202
        app.state.classifier.jobs.wait_for_idle(timeout=5.0)

        # Trigger classify job and wait for completion.
        cls_resp = client.post("/api/jobs/classify", json={"mode": "new_only"})
        assert cls_resp.status_code == 202
        app.state.classifier.jobs.wait_for_idle(timeout=5.0)

        listing = client.get("/api/images")
        assert listing.status_code == 200
        data = listing.json()
        assert data["total"] == 2
        img_id = data["items"][0]["id"]

        # Thumbnail and original file serving work.
        thumb = client.get(f"/api/images/{img_id}/thumbnail")
        assert thumb.status_code == 200
        assert thumb.headers["content-type"] == "image/webp"

        orig = client.get(f"/api/images/{img_id}/file")
        assert orig.status_code == 200

        # Apply manual override and mark reviewed.
        ovr = client.put(
            f"/api/images/{img_id}/overrides",
            json={"question_id": "subjects", "selected_answers": ["vehicle", "nature_landscape"]},
        )
        assert ovr.status_code == 200
        assert ovr.json()["classifications"]["subjects"]["effective_answers"] == [
            "vehicle",
            "nature_landscape",
        ]
        assert ovr.json()["classifications"]["subjects"]["has_override"] is True

        rev = client.post(f"/api/images/{img_id}/review", json={"reviewed": True})
        assert rev.status_code == 200
        assert rev.json()["reviewed"] is True

        # Reclassify preserves manual override.
        recls = client.post(f"/api/images/{img_id}/reclassify")
        assert recls.status_code == 200
        assert recls.json()["classifications"]["subjects"]["effective_answers"] == [
            "vehicle",
            "nature_landscape",
        ]

        # JSON and CSV exports contain overridden values.
        exp_json = client.get("/api/export?format=json")
        assert exp_json.status_code == 200
        assert len(exp_json.json()["images"]) == 2

        exp_csv = client.get("/api/export?format=csv")
        assert exp_csv.status_code == 200
        rows = list(csv.DictReader(io.StringIO(exp_csv.text)))
        assert len(rows) == 2
        target_row = next(r for r in rows if int(r["id"]) == img_id)
        assert target_row["q:subjects"] == "vehicle;nature_landscape"
        assert target_row["q:subjects:overridden"] == "True"
        # Health reports writable images directory.
        assert health.json()["images_dir_writable"] is True
        assert health.json()["dataset"]["images_dir_writable"] is True

        # XMP ZIP export reflects manual overrides.
        exp_xmp = client.get("/api/export?format=xmp")
        assert exp_xmp.status_code == 200
        assert exp_xmp.headers["content-type"] == "application/zip"
        with zipfile.ZipFile(io.BytesIO(exp_xmp.content), "r") as zf:
            names = sorted(zf.namelist())
            assert names == ["cat.png.xmp", "trips/mountain.jpg.xmp"]
            cat_xml = zf.read("cat.png.xmp").decode("utf-8")
            assert "ai/subjects/vehicle" in cat_xml
            assert "ai/subjects/nature_landscape" in cat_xml

        # Invalid tag prefix rejected with 400.
        bad_prefix = client.get("/api/export?format=xmp&tag_prefix=bad|prefix")
        assert bad_prefix.status_code == 400

        # In-place XMP export writes sidecars and merges on second run.
        write_resp = client.post(
            "/api/export/xmp",
            json={"tag_prefix": "ai", "only_reviewed": False, "include_rating": True},
        )
        assert write_resp.status_code == 200
        w_data = write_resp.json()
        assert w_data["written"] == 2
        assert w_data["merged"] == 0
        assert (sample_images_dir / "cat.png.xmp").is_file()
        assert (sample_images_dir / "trips" / "mountain.jpg.xmp").is_file()

        merge_resp = client.post("/api/export/xmp", json={"only_reviewed": True})
        assert merge_resp.status_code == 200
        m_data = merge_resp.json()
        assert m_data["merged"] == 1
        assert m_data["skipped"] == 1


def test_spa_index_sets_no_cache_header(tmp_path: Path, sample_images_dir: Path) -> None:
    """Verify SPA fallback responses disable heuristic browser caching of index.html."""
    dist_dir = tmp_path / "dist"
    dist_dir.mkdir()
    (dist_dir / "index.html").write_text("<!doctype html><html><body>ok</body></html>")

    cfg = Settings(
        images_dir=sample_images_dir,
        taxonomy_path=EXAMPLE_TAXONOMY_PATH,
        database_url=f"sqlite:///{tmp_path / 'spa.db'}",
        thumbnail_dir=tmp_path / "thumbs",
        frontend_dist_dir=dist_dir,
    )
    app = create_app(settings=cfg, backend=MockClassifierBackend())

    with TestClient(app) as client:
        for route in ("/", "/pipeline"):
            resp = client.get(route)
            assert resp.status_code == 200
            assert resp.headers.get("cache-control") == "no-cache"


def test_orphaned_jobs_cleaned_on_startup_and_cancellable(
    tmp_path: Path, sample_images_dir: Path
) -> None:
    """Verify orphaned jobs are cancelled on startup and stale rows can be cancelled via API."""
    db_url = f"sqlite:///{tmp_path / 'orphan.db'}"
    engine = create_db_engine(db_url)
    init_db(engine)
    sf = create_session_factory(engine)
    with sf() as session:
        session.add(
            ClassificationJob(
                job_type="scan",
                status="running",
                total_items=1884,
                processed_items=298,
                started_at=utcnow(),
            )
        )
        session.commit()
    engine.dispose()

    cfg = Settings(
            images_dir=sample_images_dir,
            taxonomy_path=EXAMPLE_TAXONOMY_PATH,
            database_url=db_url,
            thumbnail_dir=tmp_path / "thumbs",
            frontend_dist_dir=tmp_path / "nonexistent_dist",
        )
    app = create_app(settings=cfg, backend=MockClassifierBackend())

    with TestClient(app) as client:
        jobs_resp = client.get("/api/jobs")
        assert jobs_resp.status_code == 200
        job1 = jobs_resp.json()["jobs"][0]
        assert job1["status"] == "cancelled"
        assert job1["finished_at"] is not None
        assert "Interrupted by server restart." in job1["errors"][0]["error"]

        with app.state.classifier.session_factory() as session:
            stale = ClassificationJob(
                job_type="scan",
                status="running",
                total_items=100,
                processed_items=10,
                started_at=utcnow(),
            )
            session.add(stale)
            session.commit()
            stale_id = stale.id

        cancel_resp = client.post(f"/api/jobs/{stale_id}/cancel")
        assert cancel_resp.status_code == 200
        cancelled = cancel_resp.json()
        assert cancelled["status"] == "cancelled"
        assert cancelled["finished_at"] is not None

        repeat_resp = client.post(f"/api/jobs/{stale_id}/cancel")
        assert repeat_resp.status_code == 409


def test_api_xmp_readonly_images_dir(tmp_path: Path, sample_images_dir: Path) -> None:
    if os.geteuid() == 0:
        return

    cfg = Settings(
        images_dir=sample_images_dir,
        taxonomy_path=EXAMPLE_TAXONOMY_PATH,
        database_url=f"sqlite:///{tmp_path / 'ro.db'}",
        thumbnail_dir=tmp_path / "thumbs",
        frontend_dist_dir=tmp_path / "nonexistent_dist",
    )
    app = create_app(settings=cfg, backend=MockClassifierBackend())

    with TestClient(app) as client:
        client.post("/api/jobs/scan")
        app.state.classifier.jobs.wait_for_idle(timeout=5.0)
        client.post("/api/jobs/classify", json={"mode": "new_only"})
        app.state.classifier.jobs.wait_for_idle(timeout=5.0)

        original_mode = sample_images_dir.stat().st_mode
        try:
            sample_images_dir.chmod(0o555)
            health = client.get("/api/health")
            assert health.status_code == 200
            assert health.json()["images_dir_writable"] is False

            post_resp = client.post("/api/export/xmp", json={})
            assert post_resp.status_code == 403

            zip_resp = client.get("/api/export?format=xmp")
            assert zip_resp.status_code == 200
            assert zip_resp.headers["content-type"] == "application/zip"
        finally:
            sample_images_dir.chmod(original_mode)
