"""Tests for repository overrides, AI preservation, move tracking, and filtering."""

from __future__ import annotations

from pathlib import Path

from image_classifier.db.repository import (
    ImageFilterParams,
    ImageRepository,
    resolve_effective_classifications,
)
from image_classifier.db.session import create_db_engine, create_session_factory, init_db
from image_classifier.taxonomy import TaxonomyConfig


def _make_session_factory(tmp_path: Path):
    engine = create_db_engine(f"sqlite:///{tmp_path / 'test.db'}")
    init_db(engine)
    return create_session_factory(engine)


def test_overrides_survive_ai_rerun_and_reset(
    tmp_path: Path, example_taxonomy: TaxonomyConfig
) -> None:
    sf = _make_session_factory(tmp_path)
    with sf() as session:
        repo = ImageRepository(session)
        record, action = repo.upsert_scanned_asset(
            source="local",
            external_id=None,
            relative_path="a/photo.jpg",
            filename="photo.jpg",
            file_size=1234,
            mime_type="image/jpeg",
            width=800,
            height=600,
            sha256="a" * 64,
            sha1="b" * 40,
            present_paths={"a/photo.jpg"},
        )
        assert action == "created"

        repo.replace_ai_predictions(
            record.id,
            [
                {
                    "question_id": "subjects",
                    "question_type": "multilabel",
                    "answer_id": "person",
                    "probability": 0.9,
                    "confidence": 0.9,
                    "is_predicted": True,
                },
                {
                    "question_id": "scene_type",
                    "question_type": "choice",
                    "answer_id": "indoor",
                    "probability": 0.8,
                    "confidence": 0.8,
                    "is_predicted": True,
                },
                {
                    "question_id": "is_blurry_or_unusable",
                    "question_type": "boolean",
                    "answer_id": "true",
                    "probability": 0.1,
                    "confidence": 0.9,
                    "is_predicted": False,
                },
            ],
            model_name="clef-flash",
            taxonomy_hash=example_taxonomy.content_hash,
        )
        subjects_q = example_taxonomy.get_question("subjects")
        scene_q = example_taxonomy.get_question("scene_type")
        blur_q = example_taxonomy.get_question("is_blurry_or_unusable")
        assert subjects_q and scene_q and blur_q

        repo.set_question_override(record.id, subjects_q, ["pet_or_animal"])
        repo.set_question_override(record.id, scene_q, ["outdoor_nature"])
        repo.set_question_override(record.id, blur_q, ["true"])
        repo.set_reviewed(record.id, True)
        session.commit()

        # Re-run AI with completely different predictions; overrides and reviewed must hold.
        repo.replace_ai_predictions(
            record.id,
            [
                {
                    "question_id": "subjects",
                    "question_type": "multilabel",
                    "answer_id": "person",
                    "probability": 0.99,
                    "confidence": 0.99,
                    "is_predicted": True,
                },
                {
                    "question_id": "scene_type",
                    "question_type": "choice",
                    "answer_id": "digital_graphic",
                    "probability": 0.95,
                    "confidence": 0.95,
                    "is_predicted": True,
                },
                {
                    "question_id": "is_blurry_or_unusable",
                    "question_type": "boolean",
                    "answer_id": "true",
                    "probability": 0.01,
                    "confidence": 0.99,
                    "is_predicted": False,
                },
            ],
            model_name="clef-flash-v2",
            taxonomy_hash="new-hash",
        )
        session.commit()

        refreshed = repo.get_image(record.id)
        assert refreshed is not None
        assert refreshed.reviewed is True
        eff = resolve_effective_classifications(refreshed, example_taxonomy)
        assert eff["subjects"].effective_answers == ["pet_or_animal"]
        assert eff["subjects"].has_override is True
        assert eff["scene_type"].effective_answers == ["outdoor_nature"]
        assert eff["is_blurry_or_unusable"].effective_answers == ["true"]

        # Filtering matches effective answers.
        filtered = repo.list_images(
            ImageFilterParams(question_id="scene_type", answer_id="outdoor_nature"),
            example_taxonomy,
        )
        assert filtered.total == 1

        # Reset single question restores AI choice.
        repo.reset_overrides(record.id, question_id="scene_type")
        session.commit()
        refreshed = repo.get_image(record.id)
        assert refreshed is not None
        eff2 = resolve_effective_classifications(refreshed, example_taxonomy)
        assert eff2["scene_type"].effective_answers == ["digital_graphic"]
        assert eff2["scene_type"].has_override is False
        assert eff2["subjects"].effective_answers == ["pet_or_animal"]


def test_moved_file_preserves_record_via_sha256(tmp_path: Path) -> None:
    sf = _make_session_factory(tmp_path)
    with sf() as session:
        repo = ImageRepository(session)
        first, action = repo.upsert_scanned_asset(
            source="local",
            external_id=None,
            relative_path="old/pic.png",
            filename="pic.png",
            file_size=100,
            mime_type="image/png",
            width=100,
            height=100,
            sha256="c" * 64,
            sha1="d" * 40,
            present_paths={"old/pic.png"},
        )
        first.reviewed = True
        session.commit()

        moved, action2 = repo.upsert_scanned_asset(
            source="local",
            external_id=None,
            relative_path="new/renamed.png",
            filename="renamed.png",
            file_size=100,
            mime_type="image/png",
            width=100,
            height=100,
            sha256="c" * 64,
            sha1="d" * 40,
            present_paths={"new/renamed.png"},
        )
        session.commit()
        assert action == "created"
        assert action2 == "moved"
        assert moved.id == first.id
        assert moved.relative_path == "new/renamed.png"
        assert moved.reviewed is True
