"""Tests for live in-UI folder browsing, switching, persistence, and job guards."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from conftest import EXAMPLE_TAXONOMY_PATH, MockClassifierBackend
from image_classifier.api.app import create_app
from image_classifier.config import Settings


def _make_library(tmp_path: Path) -> Path:
    root = tmp_path / "Pictures"
    (root / "Me").mkdir(parents=True)
    (root / "Screenshots").mkdir(parents=True)
    (root / "Trips" / "2026").mkdir(parents=True)
    Image.new("RGB", (64, 64), (220, 80, 60)).save(root / "Me" / "portrait.png", format="PNG")
    Image.new("RGB", (64, 64), (50, 120, 220)).save(
        root / "Screenshots" / "screen.png", format="PNG"
    )
    Image.new("RGB", (64, 64), (60, 180, 100)).save(
        root / "Trips" / "2026" / "beach.jpg", format="JPEG"
    )
    return root


def test_folder_browse_switch_isolation_and_persistence(tmp_path: Path) -> None:
    root = _make_library(tmp_path)
    data_dir = tmp_path / "data"
    cfg = Settings(
        data_dir=data_dir,
        images_dir=root,
        host_images_dir="/home/user/Pictures",
        taxonomy_path=EXAMPLE_TAXONOMY_PATH,
        thumbnail_dir=data_dir / "thumbnails",
        frontend_dist_dir=tmp_path / "none",
    )

    app = create_app(settings=cfg, backend=MockClassifierBackend())
    with TestClient(app) as client:
        # Root browse lists Me, Screenshots, and Trips.
        b_root = client.get("/api/folders")
        assert b_root.status_code == 200
        root_data = b_root.json()
        assert root_data["root_dir"] == "/home/user/Pictures"
        names = [f["name"] for f in root_data["folders"]]
        assert names == ["Me", "Screenshots", "Trips"]
        by_name = {f["name"]: f for f in root_data["folders"]}
        assert by_name["Me"]["direct_image_count"] == 1
        assert by_name["Trips"]["has_subfolders"] is True

        # Nested browse works.
        b_trips = client.get("/api/folders?parent=Trips")
        assert b_trips.status_code == 200
        assert [f["subpath"] for f in b_trips.json()["folders"]] == ["Trips/2026"]

        # Path traversal is rejected.
        bad = client.get("/api/folders?parent=../outside")
        assert bad.status_code == 400

        # Switch to Me with auto_scan=True.
        sel_me = client.post("/api/folders/select", json={"subpath": "Me", "auto_scan": True})
        assert sel_me.status_code == 200
        assert sel_me.json()["dataset"]["subpath"] == "Me"
        assert sel_me.json()["dataset"]["source_dir"] == "/home/user/Pictures/Me"
        assert sel_me.json()["active_job"] is not None
        app.state.classifier.jobs.wait_for_idle(timeout=5.0)

        items_me = client.get("/api/images").json()["items"]
        assert len(items_me) == 1
        me_id = items_me[0]["id"]
        me_thumb = items_me[0]["thumbnail_url"]
        client.put(
            f"/api/images/{me_id}/overrides",
            json={"question_id": "scene_type", "selected_answers": ["indoor"]},
        )
        client.post(f"/api/images/{me_id}/review", json={"reviewed": True})

        # Switch to Screenshots: starts with its own empty DB and auto-scans only Screenshots.
        sel_ss = client.post(
            "/api/folders/select",
            json={"subpath": "Screenshots", "auto_scan": True},
        )
        assert sel_ss.status_code == 200
        assert sel_ss.json()["stats"]["total"] == 0
        app.state.classifier.jobs.wait_for_idle(timeout=5.0)

        items_ss = client.get("/api/images").json()["items"]
        assert len(items_ss) == 1
        assert items_ss[0]["filename"] == "screen.png"
        assert items_ss[0]["reviewed"] is False
        assert items_ss[0]["thumbnail_url"] != me_thumb

        # known_saved_folders lists both Me and Screenshots.
        b_after = client.get("/api/folders").json()
        saved_subs = {k["subpath"] for k in b_after["known_saved_folders"]}
        assert "Me" in saved_subs
        assert "Screenshots" in saved_subs

        # Switch back to Me: overrides and review status are intact.
        sel_me_again = client.post("/api/folders/select", json={"subpath": "Me", "auto_scan": True})
        assert sel_me_again.status_code == 200
        assert sel_me_again.json()["active_job"] is None  # Already has indexed images
        detail_me = client.get(f"/api/images/{me_id}").json()
        assert detail_me["reviewed"] is True
        assert detail_me["classifications"]["scene_type"]["effective_answers"] == ["indoor"]

        # Switch to nested folder Trips/2026.
        sel_nested = client.post(
            "/api/folders/select",
            json={"subpath": "Trips/2026", "auto_scan": True},
        )
        assert sel_nested.status_code == 200
        app.state.classifier.jobs.wait_for_idle(timeout=5.0)
        assert client.get("/api/images").json()["items"][0]["filename"] == "beach.jpg"

    # Restarting app restores the persisted active folder (Trips/2026).
    app_restarted = create_app(settings=cfg, backend=MockClassifierBackend())
    with TestClient(app_restarted) as client2:
        health = client2.get("/api/health").json()
        assert health["dataset"]["subpath"] == "Trips/2026"
        assert client2.get("/api/images").json()["items"][0]["filename"] == "beach.jpg"


def test_folder_switch_blocked_while_job_running(tmp_path: Path) -> None:
    root = _make_library(tmp_path)
    data_dir = tmp_path / "data"
    cfg = Settings(
        data_dir=data_dir,
        images_dir=root,
        taxonomy_path=EXAMPLE_TAXONOMY_PATH,
        thumbnail_dir=data_dir / "thumbnails",
        frontend_dist_dir=tmp_path / "none",
    )
    app = create_app(settings=cfg, backend=MockClassifierBackend())
    with TestClient(app) as client:
        # Simulate an active job by checking RuntimeError path via monkeypatch.
        original_is_running = app.state.classifier.jobs.is_running
        app.state.classifier.jobs.is_running = lambda: True  # type: ignore[method-assign]
        try:
            resp = client.post("/api/folders/select", json={"subpath": "Me"})
            assert resp.status_code == 409
            assert "active" in resp.json()["detail"].lower()
        finally:
            app.state.classifier.jobs.is_running = original_is_running  # type: ignore[method-assign]
