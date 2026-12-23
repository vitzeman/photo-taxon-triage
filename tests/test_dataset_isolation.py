"""Tests for per-folder dataset DB isolation, legacy migration, and content-change reset."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from conftest import EXAMPLE_TAXONOMY_PATH, MockClassifierBackend
from image_classifier.api.app import create_app
from image_classifier.config import Settings
from image_classifier.db.repository import ImageRepository, resolve_effective_classifications
from image_classifier.db.session import (
    create_db_engine,
    create_session_factory,
    init_db,
)
from image_classifier.pipeline.service import PipelineService
from image_classifier.sources.local import LocalFilesystemSource
from image_classifier.taxonomy import TaxonomyConfig


def test_dataset_id_distinguishes_same_basename_and_supports_overrides(tmp_path: Path) -> None:
    s_work = Settings(
        data_dir=tmp_path / "data",
        images_dir=Path("/work/Photos"),
        database_url="",
        dataset_name="  ",
    )
    s_home = Settings(
        data_dir=tmp_path / "data",
        images_dir=Path("/home/Photos"),
    )
    assert s_work.resolved_dataset_id != s_home.resolved_dataset_id
    assert s_work.resolved_dataset_id.startswith("Photos-")
    assert s_home.resolved_dataset_id.startswith("Photos-")
    assert s_work.resolved_dataset_db_path != s_home.resolved_dataset_db_path

    # Explicit HOST_IMAGES_DIR overrides container mount path /images for dataset naming.
    s_docker = Settings(
        data_dir=tmp_path / "data",
        images_dir=Path("/images"),
        host_images_dir="/home/vitzeman/Pictures/Me",
    )
    assert s_docker.resolved_dataset_id.startswith("Me-")
    assert s_docker.effective_images_label == "/home/vitzeman/Pictures/Me"

    # Explicit DATASET_NAME overrides path-derived ID.
    s_named = Settings(
        data_dir=tmp_path / "data",
        images_dir=Path("/images"),
        dataset_name="My Trip 2026!",
    )
    assert s_named.resolved_dataset_id == "My_Trip_2026"

    # Explicit DATABASE_URL overrides per-dataset SQLite file path.
    custom_url = f"sqlite:///{tmp_path / 'custom.db'}"
    s_custom = Settings(data_dir=tmp_path / "data", database_url=custom_url)
    assert s_custom.resolved_dataset_db_path is None
    assert s_custom.resolved_database_url == custom_url


def test_two_folders_with_overlapping_filenames_stay_isolated(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    folder_a = tmp_path / "folder_a"
    folder_b = tmp_path / "folder_b"
    folder_a.mkdir()
    folder_b.mkdir()
    Image.new("RGB", (64, 64), (255, 0, 0)).save(folder_a / "IMG_0001.png", format="PNG")
    Image.new("RGB", (64, 64), (0, 0, 255)).save(folder_b / "IMG_0001.png", format="PNG")

    cfg_a = Settings(
        data_dir=data_dir,
        images_dir=folder_a,
        taxonomy_path=EXAMPLE_TAXONOMY_PATH,
        thumbnail_dir=data_dir / "thumbnails",
        frontend_dist_dir=tmp_path / "none",
    )
    cfg_b = Settings(
        data_dir=data_dir,
        images_dir=folder_b,
        taxonomy_path=EXAMPLE_TAXONOMY_PATH,
        thumbnail_dir=data_dir / "thumbnails",
        frontend_dist_dir=tmp_path / "none",
    )

    app_a = create_app(settings=cfg_a, backend=MockClassifierBackend())
    with TestClient(app_a) as client_a:
        client_a.post("/api/jobs/scan")
        app_a.state.classifier.jobs.wait_for_idle(timeout=5.0)
        items_a = client_a.get("/api/images").json()["items"]
        assert len(items_a) == 1
        id_a = items_a[0]["id"]
        thumb_url_a = items_a[0]["thumbnail_url"]
        file_url_a = items_a[0]["file_url"]
        client_a.put(
            f"/api/images/{id_a}/overrides",
            json={"question_id": "scene_type", "selected_answers": ["indoor"]},
        )
        client_a.post(f"/api/images/{id_a}/review", json={"reviewed": True})

    app_b = create_app(settings=cfg_b, backend=MockClassifierBackend())
    with TestClient(app_b) as client_b:
        client_b.post("/api/jobs/scan")
        app_b.state.classifier.jobs.wait_for_idle(timeout=5.0)
        items_b = client_b.get("/api/images").json()["items"]
        assert len(items_b) == 1
        assert items_b[0]["id"] == id_a  # Both DBs start at id=1
        assert items_b[0]["thumbnail_url"] != thumb_url_a
        assert items_b[0]["file_url"] != file_url_a
        assert "?v=" in items_b[0]["thumbnail_url"]
        assert items_b[0]["reviewed"] is False
        assert items_b[0]["has_override"] is False

        versioned_resp = client_b.get(items_b[0]["thumbnail_url"])
        assert versioned_resp.status_code == 200
        assert versioned_resp.headers["cache-control"] == "public, max-age=86400, immutable"

        unversioned_resp = client_b.get(f"/api/images/{items_b[0]['id']}/thumbnail")
        assert unversioned_resp.status_code == 200
        assert unversioned_resp.headers["cache-control"] == "no-cache"

        datasets = client_b.get("/api/datasets").json()
        assert datasets["id"] == cfg_b.resolved_dataset_id
        assert len(datasets["saved_datasets"]) == 2

    # Folder A must remain completely untouched with its manual override and review flag.
    with TestClient(app_a) as client_a:
        detail_a = client_a.get(f"/api/images/{id_a}").json()
        assert detail_a["reviewed"] is True
        assert detail_a["classifications"]["scene_type"]["effective_answers"] == ["indoor"]
        assert detail_a["status"] == "pending"


def test_legacy_classifier_db_is_ignored_for_new_datasets(
    tmp_path: Path, example_taxonomy: TaxonomyConfig
) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    old_dir = tmp_path / "old"
    new_dir = tmp_path / "new"
    old_dir.mkdir()
    new_dir.mkdir()
    Image.new("RGB", (64, 64), (10, 20, 30)).save(old_dir / "shared.png", format="PNG")
    Image.new("RGB", (64, 64), (200, 100, 50)).save(old_dir / "old_only.png", format="PNG")
    Image.new("RGB", (64, 64), (10, 20, 30)).save(new_dir / "shared.png", format="PNG")

    # Populate a legacy classifier.db containing an overlapping filename and an old-only file.
    legacy_db = data_dir / "classifier.db"
    engine = create_db_engine(f"sqlite:///{legacy_db}")
    init_db(engine)
    sf = create_session_factory(engine)
    svc = PipelineService(
        session_factory=sf,
        source=LocalFilesystemSource(old_dir),
        backend=MockClassifierBackend(),
        taxonomy_provider=lambda: example_taxonomy,
        thumbnail_dir=data_dir / "thumbnails",
    )
    svc.scan_images()
    engine.dispose()

    # Booting a new folder dataset must start completely clean and never inherit classifier.db.
    cfg_new = Settings(
        data_dir=data_dir,
        images_dir=new_dir,
        taxonomy_path=EXAMPLE_TAXONOMY_PATH,
        thumbnail_dir=data_dir / "thumbnails",
        frontend_dist_dir=tmp_path / "none",
    )
    app = create_app(settings=cfg_new, backend=MockClassifierBackend())
    with TestClient(app) as client:
        assert client.get("/api/health").json()["stats"]["total"] == 0
        client.post("/api/jobs/scan")
        app.state.classifier.jobs.wait_for_idle(timeout=5.0)
        items = client.get("/api/images").json()["items"]
        assert [item["filename"] for item in items] == ["shared.png"]


def test_same_path_content_replacement_clears_stale_labels(
    tmp_path: Path, example_taxonomy: TaxonomyConfig
) -> None:
    engine = create_db_engine(f"sqlite:///{tmp_path / 'replace.db'}")
    init_db(engine)
    sf = create_session_factory(engine)

    with sf() as session:
        repo = ImageRepository(session)
        rec, action = repo.upsert_scanned_asset(
            source="local",
            external_id=None,
            relative_path="same.jpg",
            filename="same.jpg",
            file_size=100,
            mime_type="image/jpeg",
            width=100,
            height=100,
            sha256="1" * 64,
            sha1="2" * 40,
            present_paths={"same.jpg"},
        )
        assert action == "created"
        scene_q = example_taxonomy.get_question("scene_type")
        assert scene_q is not None
        repo.set_question_override(rec.id, scene_q, ["indoor"])
        repo.set_reviewed(rec.id, True)
        session.commit()

        # Replace same path with a completely different file hash.
        updated, action2 = repo.upsert_scanned_asset(
            source="local",
            external_id=None,
            relative_path="same.jpg",
            filename="same.jpg",
            file_size=200,
            mime_type="image/jpeg",
            width=200,
            height=150,
            sha256="9" * 64,
            sha1="8" * 40,
            present_paths={"same.jpg"},
        )
        session.commit()
        assert action2 == "updated"
        assert updated.reviewed is False
        assert updated.status == "pending"
        refreshed = repo.get_image(rec.id)
        assert refreshed is not None
        eff = resolve_effective_classifications(refreshed, example_taxonomy)
        assert eff["scene_type"].has_override is False
        assert eff["scene_type"].effective_answers == []
