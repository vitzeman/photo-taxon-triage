"""Customizable multi-question closed-set image classification pipeline."""

from image_classifier.clef import (
    AsyncClefClient,
    BoolAnswer,
    BoolQuestion,
    ChoiceAnswer,
    ChoiceQuestion,
    ClefClient,
    ClefDecisionResult,
    MultiLabelAnswer,
    MultiLabelQuestion,
    NoulQuestion,
    ScoreAnswer,
    ScoreQuestion,
    SkippedAnswer,
)
from image_classifier.taxonomy import ConditionSpec

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "ClefClient",
    "AsyncClefClient",
    "ConditionSpec",
    "ChoiceQuestion",
    "BoolQuestion",
    "NoulQuestion",
    "ScoreQuestion",
    "MultiLabelQuestion",
    "ClefDecisionResult",
    "ChoiceAnswer",
    "BoolAnswer",
    "ScoreAnswer",
    "MultiLabelAnswer",
    "SkippedAnswer",
]
