"""Tests for targeted single/multi-question classification and auto YAML reloading."""

from __future__ import annotations

import os
from pathlib import Path

from fastapi.testclient import TestClient

from conftest import EXAMPLE_TAXONOMY_PATH, MockClassifierBackend
from image_classifier.api.app import create_app
from image_classifier.backends.base import AnswerPrediction
from image_classifier.config import Settings
from image_classifier.db.session import create_db_engine, create_session_factory, init_db
from image_classifier.pipeline.service import PipelineService
from image_classifier.sources.local import LocalFilesystemSource
from image_classifier.taxonomy import QuestionType, TaxonomyConfig, load_taxonomy


class RecordingMockBackend(MockClassifierBackend):
    """Mock backend recording the exact question IDs requested on every inference call."""

    def __init__(self) -> None:
        super().__init__()
        self.requested_question_ids: list[list[str]] = []

    def classify_image(
        self,
        image_base64: str,
        taxonomy: TaxonomyConfig,
    ) -> list[AnswerPrediction]:
        self.requested_question_ids.append([q.id for q in taxonomy.questions])
        return super().classify_image(image_base64, taxonomy)


def _write_yaml_with_extra_question(target: Path, *, include_extra: bool) -> None:
    base = EXAMPLE_TAXONOMY_PATH.read_text(encoding="utf-8")
    if not include_extra:
        # Strip the nudity_exposure_score block so we simulate adding it later.
        marker = "  - id: nudity_exposure_score"
        if marker in base:
            base = base.split(marker, 1)[0]
    target.write_text(base, encoding="utf-8")


def _bump_mtime(path: Path, delta_ns: int = 2_000_000_000) -> None:
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + delta_ns))


def test_partial_batch_classification_auto_reload_and_missing_counts(
    tmp_path: Path,
    sample_images_dir: Path,
) -> None:
    yaml_path = tmp_path / "taxonomy.yaml"
    _write_yaml_with_extra_question(yaml_path, include_extra=False)

    data_dir = tmp_path / "data"
    cfg = Settings(
        data_dir=data_dir,
        images_dir=sample_images_dir,
        taxonomy_path=yaml_path,
        thumbnail_dir=data_dir / "thumbnails",
        frontend_dist_dir=tmp_path / "none",
    )
    backend = RecordingMockBackend()
    app = create_app(settings=cfg, backend=backend)

    with TestClient(app) as client:
        # 1. Scan & classify all 6 initial questions.
        client.post("/api/jobs/scan")
        app.state.classifier.jobs.wait_for_idle(timeout=5.0)
        client.post("/api/jobs/classify", json={"mode": "new_only"})
        app.state.classifier.jobs.wait_for_idle(timeout=5.0)

        imgs = client.get("/api/images").json()["items"]
        assert len(imgs) == 2
        assert all(img["status"] == "classified" for img in imgs)
        first_id = imgs[0]["id"]

        # Place a manual override on scene_type to confirm targeted runs preserve it.
        client.put(
            f"/api/images/{first_id}/overrides",
            json={"question_id": "scene_type", "selected_answers": ["outdoor_nature"]},
        )

        # 2. Add the 7th question on disk and bump mtime -> health auto-reloads YAML.
        _write_yaml_with_extra_question(yaml_path, include_extra=True)
        _bump_mtime(yaml_path)

        health = client.get("/api/health").json()
        assert health["taxonomy"]["question_count"] == 7
        missing_counts = health["stats"]["question_missing_counts"]
        assert missing_counts["nudity_exposure_score"] == 2
        assert missing_counts["scene_type"] == 0

        # 3. Run classification ONLY for nudity_exposure_score in new_only mode.
        backend.requested_question_ids.clear()
        job_resp = client.post(
            "/api/jobs/classify",
            json={"mode": "new_only", "question_ids": ["nudity_exposure_score"]},
        )
        assert job_resp.status_code == 202
        assert job_resp.json()["question_ids"] == ["nudity_exposure_score"]
        app.state.classifier.jobs.wait_for_idle(timeout=5.0)

        # Backend must have evaluated ONLY the requested question for each image.
        assert backend.requested_question_ids == [
            ["nudity_exposure_score"],
            ["nudity_exposure_score"],
        ]

        # Missing count drops to 0 and prior predictions + manual override stay intact.
        health_after = client.get("/api/health").json()
        assert health_after["stats"]["question_missing_counts"]["nudity_exposure_score"] == 0
        detail = client.get(f"/api/images/{first_id}").json()
        assert detail["status"] == "classified"
        assert detail["classifications"]["nudity_exposure_score"]["effective_answers"] == ["1"]
        assert detail["classifications"]["scene_type"]["effective_answers"] == ["outdoor_nature"]
        assert detail["classifications"]["scene_type"]["has_override"] is True
        assert detail["classifications"]["subjects"]["effective_answers"] == ["person"]


def test_single_question_on_pending_image_stays_pending(
    tmp_path: Path,
    sample_images_dir: Path,
    example_taxonomy: TaxonomyConfig,
) -> None:
    data_dir = tmp_path / "data"
    cfg = Settings(
        data_dir=data_dir,
        images_dir=sample_images_dir,
        taxonomy_path=EXAMPLE_TAXONOMY_PATH,
        thumbnail_dir=data_dir / "thumbnails",
        frontend_dist_dir=tmp_path / "none",
    )
    backend = RecordingMockBackend()
    app = create_app(settings=cfg, backend=backend)

    with TestClient(app) as client:
        client.post("/api/jobs/scan")
        app.state.classifier.jobs.wait_for_idle(timeout=5.0)

        client.post(
            "/api/jobs/classify",
            json={"mode": "new_only", "question_ids": ["nudity_exposure_score"]},
        )
        app.state.classifier.jobs.wait_for_idle(timeout=5.0)

        imgs = client.get("/api/images").json()["items"]
        assert all(img["status"] == "pending" for img in imgs)
        health = client.get("/api/health").json()
        assert health["stats"]["question_missing_counts"]["nudity_exposure_score"] == 0
        assert health["stats"]["question_missing_counts"]["scene_type"] == 2


def test_per_question_reclassify_endpoint_preserves_override_and_other_questions(
    tmp_path: Path,
    sample_images_dir: Path,
) -> None:
    data_dir = tmp_path / "data"
    cfg = Settings(
        data_dir=data_dir,
        images_dir=sample_images_dir,
        taxonomy_path=EXAMPLE_TAXONOMY_PATH,
        thumbnail_dir=data_dir / "thumbnails",
        frontend_dist_dir=tmp_path / "none",
    )
    backend = RecordingMockBackend()
    app = create_app(settings=cfg, backend=backend)

    with TestClient(app) as client:
        client.post("/api/jobs/scan")
        app.state.classifier.jobs.wait_for_idle(timeout=5.0)
        client.post("/api/jobs/classify", json={"mode": "new_only"})
        app.state.classifier.jobs.wait_for_idle(timeout=5.0)

        img_id = client.get("/api/images").json()["items"][0]["id"]
        client.put(
            f"/api/images/{img_id}/overrides",
            json={"question_id": "scene_type", "selected_answers": ["outdoor_nature"]},
        )

        # Reject unknown question_id cleanly with HTTP 400.
        bad = client.post(
            f"/api/images/{img_id}/reclassify",
            json={"question_ids": ["does_not_exist"]},
        )
        assert bad.status_code == 400

        # Change mock backend output for scene_type and re-classify ONLY scene_type.
        backend.requested_question_ids.clear()
        backend.override_predictions = [
            AnswerPrediction(
                question_id="scene_type",
                question_type=QuestionType.CHOICE.value,
                answer_id="digital_graphic",
                probability=0.93,
                confidence=0.93,
                is_predicted=True,
            )
        ]
        resp = client.post(
            f"/api/images/{img_id}/reclassify",
            json={"question_ids": ["scene_type"]},
        )
        assert resp.status_code == 200
        assert backend.requested_question_ids == [["scene_type"]]
        detail = resp.json()
        # AI prediction updated underneath while manual override remains active.
        assert detail["classifications"]["scene_type"]["ai_answers"] == ["digital_graphic"]
        assert detail["classifications"]["scene_type"]["effective_answers"] == ["outdoor_nature"]
        assert detail["classifications"]["scene_type"]["has_override"] is True
        # Other questions remain populated.
        assert detail["classifications"]["subjects"]["effective_answers"] == ["person"]


def test_per_question_taxonomy_changed_detection(
    tmp_path: Path,
    sample_images_dir: Path,
) -> None:
    yaml_path = tmp_path / "tax.yaml"
    _write_yaml_with_extra_question(yaml_path, include_extra=True)
    tax_v1 = load_taxonomy(yaml_path)

    engine = create_db_engine(f"sqlite:///{tmp_path / 'qhash.db'}")
    init_db(engine)
    sf = create_session_factory(engine)
    backend = RecordingMockBackend()
    tax_ref = [tax_v1]

    service = PipelineService(
        session_factory=sf,
        source=LocalFilesystemSource(sample_images_dir),
        backend=backend,
        taxonomy_provider=lambda: tax_ref[0],
        thumbnail_dir=tmp_path / "thumbs",
    )
    service.scan_images()
    service.classify_batch(mode="new_only")

    # Edit instructions of nudity_exposure_score only.
    updated_text = yaml_path.read_text(encoding="utf-8").replace(
        "Rate the overall level of skin exposure or nudity visible on the detected person(s).",
        "Assign 1 when no human nudity is visible on detected person(s).",
    )
    yaml_path.write_text(updated_text, encoding="utf-8")
    tax_ref[0] = load_taxonomy(yaml_path)

    # Unedited question selects 0 images; edited question selects both.
    res_unchanged = service.classify_batch(mode="taxonomy_changed", question_ids=["scene_type"])
    assert res_unchanged.total_selected == 0

    backend.requested_question_ids.clear()
    res_changed = service.classify_batch(
        mode="taxonomy_changed",
        question_ids=["nudity_exposure_score"],
    )
    assert res_changed.total_selected == 2
    assert res_changed.processed == 2
    assert backend.requested_question_ids == [
        ["nudity_exposure_score"],
        ["nudity_exposure_score"],
    ]
