"""Shared pytest fixtures for taxonomy, media, database, backend, and API tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from image_classifier.backends.base import AnswerPrediction, BackendHealth, ClassifierBackend
from image_classifier.taxonomy import QuestionType, TaxonomyConfig, load_taxonomy

EXAMPLE_TAXONOMY_PATH = Path(__file__).resolve().parent.parent / "config" / "taxonomy.example.yaml"


class MockClassifierBackend(ClassifierBackend):
    """Deterministic in-memory classifier backend returning configurable predictions."""

    def __init__(self, model: str = "clef-flash-mock", fail_paths: set[int] | None = None) -> None:
        self._model = model
        self.calls: int = 0
        self.fail_on_calls: set[int] = fail_paths or set()
        self.override_predictions: list[AnswerPrediction] | None = None

    @property
    def model_name(self) -> str:
        return self._model

    def check_health(self) -> BackendHealth:
        return BackendHealth(
            ok=True,
            model_ready=True,
            detail="Mock backend ready.",
            available_models=[self._model],
        )

    def ensure_model(self) -> dict[str, str]:
        return {"status": "success"}

    def classify_image(
        self,
        image_base64: str,
        taxonomy: TaxonomyConfig,
    ) -> list[AnswerPrediction]:
        self.calls += 1
        assert len(image_base64) > 0
        if self.calls in self.fail_on_calls:
            raise RuntimeError("Simulated inference failure")
        if self.override_predictions is not None:
            return list(self.override_predictions)

        preds: list[AnswerPrediction] = []
        for q in taxonomy.questions:
            if q.type == QuestionType.MULTILABEL:
                for idx, opt in enumerate(q.options):
                    prob = 0.85 if idx == 0 else 0.15
                    thresh = q.effective_threshold(taxonomy.default_threshold, opt)
                    preds.append(
                        AnswerPrediction(
                            question_id=q.id,
                            question_type=q.type.value,
                            answer_id=opt.id,
                            probability=prob,
                            confidence=max(prob, 1.0 - prob),
                            is_predicted=prob >= thresh,
                        )
                    )
            elif q.type in {QuestionType.CHOICE, QuestionType.SCORE}:
                for idx, opt in enumerate(q.options):
                    is_top = idx == 0
                    preds.append(
                        AnswerPrediction(
                            question_id=q.id,
                            question_type=q.type.value,
                            answer_id=opt.id,
                            probability=0.8 if is_top else 0.2 / max(1, len(q.options) - 1),
                            confidence=0.82,
                            is_predicted=is_top,
                        )
                    )
            else:  # BOOLEAN
                preds.append(
                    AnswerPrediction(
                        question_id=q.id,
                        question_type=q.type.value,
                        answer_id="true",
                        probability=0.2,
                        confidence=0.8,
                        is_predicted=False,
                    )
                )
        return preds


@pytest.fixture
def example_taxonomy() -> TaxonomyConfig:
    """Return the validated repository example YAML taxonomy."""
    return load_taxonomy(EXAMPLE_TAXONOMY_PATH)


@pytest.fixture
def sample_images_dir(tmp_path: Path) -> Path:
    """Create a small directory tree containing real PNG/JPEG test images."""
    root = tmp_path / "images"
    sub = root / "trips"
    sub.mkdir(parents=True)
    Image.new("RGB", (320, 200), (200, 60, 40)).save(root / "cat.png", format="PNG")
    Image.new("RGB", (180, 240), (40, 140, 220)).save(sub / "mountain.jpg", format="JPEG")
    (root / ".hidden.png").write_bytes(b"ignored")
    return root
