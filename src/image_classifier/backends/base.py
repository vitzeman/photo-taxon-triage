"""Abstract interface and DTOs for image classification model backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from image_classifier.taxonomy import TaxonomyConfig


@dataclass(frozen=True)
class AnswerPrediction:
    """Normalized prediction returned by any classifier backend."""

    question_id: str
    question_type: str
    answer_id: str
    probability: float
    confidence: float | None
    is_predicted: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize this prediction into a repository-compatible dictionary."""
        return {
            "question_id": self.question_id,
            "question_type": self.question_type,
            "answer_id": self.answer_id,
            "probability": self.probability,
            "confidence": self.confidence,
            "is_predicted": self.is_predicted,
        }


@dataclass(frozen=True)
class BackendHealth:
    """Health and model-readiness snapshot reported by a classifier backend."""

    ok: bool
    model_ready: bool
    detail: str
    available_models: list[str] = field(default_factory=list)


class ClassifierBackend(ABC):
    """Contract for pluggable image classification backends (e.g., Ollama, llama.cpp, vLLM)."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Identifier of the active model tag or checkpoint."""

    @abstractmethod
    def classify_image(
        self,
        image_base64: str,
        taxonomy: TaxonomyConfig,
    ) -> list[AnswerPrediction]:
        """Classify a base64-encoded image against every question in ``taxonomy``."""

    @abstractmethod
    def check_health(self) -> BackendHealth:
        """Check whether the inference backend is reachable and the model is loaded/available."""

    def ensure_model(self) -> dict[str, Any]:
        """Optionally download or initialize the backend model."""
        raise NotImplementedError(f"{self.__class__.__name__} does not support pulling models.")
