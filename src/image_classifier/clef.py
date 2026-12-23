"""Standalone synchronous and asynchronous Python API for Clef-Flash (Ollama /v1/systemone).

Designed for general-purpose use outside the web pipeline—including text routing,
structured JSON/dict state evaluation, single or multi-image classification, and
evaluating directly against a YAML taxonomy file.
"""

from __future__ import annotations

import base64
import io
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
from PIL import Image, ImageOps

from image_classifier.backends.base import BackendHealth
from image_classifier.backends.ollama_clef import (
    _clamp_prob,
    _extract_noul_probability,
    _model_matches,
    _raise_for_ollama_status,
    parse_score_answer,
)
from image_classifier.media.processor import encode_for_inference
from image_classifier.taxonomy import (
    COMPOSITE_SEPARATOR,
    ConditionSpec,
    QuestionType,
    TaxonomyConfig,
    _all_numeric_ids,
    _coerce_answer_scalar,
    compute_dag_waves,
    load_taxonomy,
)

ImageInput = str | Path | bytes | Image.Image
StateInput = str | Mapping[str, Any] | Sequence[Any] | None


def _encode_pil_to_base64(
    image: Image.Image,
    *,
    max_dim: int | None = 1024,
    jpeg_quality: int = 88,
) -> str:
    """Apply EXIF orientation, convert to RGB, optionally downscale, and JPEG-encode."""
    oriented = ImageOps.exif_transpose(image)
    if oriented.mode in {"RGBA", "LA"} or (
        oriented.mode == "P" and "transparency" in oriented.info
    ):
        rgba = oriented.convert("RGBA")
        rgb = Image.new("RGB", rgba.size, (24, 24, 27))
        rgb.paste(rgba, mask=rgba.split()[3])
    else:
        rgb = oriented.convert("RGB")
    if max_dim is not None and max(rgb.size) > max_dim:
        rgb.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    rgb.save(buffer, format="JPEG", quality=jpeg_quality, optimize=True)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def prepare_image_base64(
    image: ImageInput,
    *,
    max_dim: int | None = 1024,
    jpeg_quality: int = 88,
) -> str:
    """Convert a path, bytes, PIL image, data URI, or base64 string into base64 JPEG data."""
    if isinstance(image, Path):
        if not image.is_file():
            raise FileNotFoundError(f"Image file not found: {image}")
        if max_dim is not None:
            return encode_for_inference(image, max_dim=max_dim, jpeg_quality=jpeg_quality)
        with Image.open(image) as img:
            return _encode_pil_to_base64(img, max_dim=None, jpeg_quality=jpeg_quality)

    if isinstance(image, Image.Image):
        return _encode_pil_to_base64(image, max_dim=max_dim, jpeg_quality=jpeg_quality)

    if isinstance(image, (bytes, bytearray)):
        with Image.open(io.BytesIO(bytes(image))) as img:
            return _encode_pil_to_base64(img, max_dim=max_dim, jpeg_quality=jpeg_quality)

    if isinstance(image, str):
        stripped = image.strip()
        if stripped.startswith("data:image/") and ";base64," in stripped:
            return stripped.split(";base64,", 1)[1].strip()
        # Guard against passing long base64 payloads into Path.is_file() (ENAMETOOLONG).
        if len(stripped) < 1024 and "\n" not in stripped and "\r" not in stripped:
            candidate = Path(stripped)
            if candidate.is_file():
                if max_dim is not None:
                    return encode_for_inference(
                        candidate, max_dim=max_dim, jpeg_quality=jpeg_quality
                    )
                with Image.open(candidate) as img:
                    return _encode_pil_to_base64(img, max_dim=None, jpeg_quality=jpeg_quality)
        return stripped

    raise TypeError(f"Unsupported image input type: {type(image).__name__}")


def normalize_images(
    images: ImageInput | Sequence[ImageInput] | None,
    *,
    max_dim: int | None = 1024,
    jpeg_quality: int = 88,
) -> list[str]:
    """Normalize a single image, sequence of images, or ``None`` into base64 strings."""
    if images is None:
        return []
    if isinstance(images, (str, bytes, bytearray, Path, Image.Image)):
        return [prepare_image_base64(images, max_dim=max_dim, jpeg_quality=jpeg_quality)]
    return [
        prepare_image_base64(item, max_dim=max_dim, jpeg_quality=jpeg_quality)
        for item in images
    ]


def _normalize_state(state: StateInput) -> str | dict[str, Any] | list[Any]:
    """Coerce ``state`` into a JSON-serializable value accepted by ``/v1/systemone``."""
    if state is None:
        return ""
    if isinstance(state, str):
        return state
    if isinstance(state, Mapping):
        return dict(state)
    if isinstance(state, Sequence):
        return list(state)
    raise TypeError(f"Unsupported state type: {type(state).__name__}")


# --- Ergonomic Question Builders ---


def _coerce_condition(raw_when: ConditionSpec | Mapping[str, Any] | None) -> ConditionSpec | None:
    """Validate and coerce an optional ``when`` clause into a ``ConditionSpec``."""
    if raw_when is None:
        return None
    if isinstance(raw_when, ConditionSpec):
        return raw_when
    if isinstance(raw_when, Mapping):
        return ConditionSpec.model_validate(dict(raw_when))
    raise TypeError(f"'when' must be a ConditionSpec or mapping, got {type(raw_when).__name__}.")


def _normalize_default_answer(
    raw_default: Any,
    *,
    question_type: QuestionType,
    valid_ids: set[str],
    has_when: bool,
) -> list[str] | None:
    """Normalize and validate an optional ``default_answer`` against question type and options."""
    if raw_default is None:
        return None
    if not has_when:
        raise ValueError("'default_answer' requires a 'when' condition.")
    if isinstance(raw_default, (str, bytes, bytearray)) or not isinstance(raw_default, Sequence):
        normalized = [_coerce_answer_scalar(raw_default)]
    else:
        normalized = list(dict.fromkeys(_coerce_answer_scalar(item) for item in raw_default))
    if question_type == QuestionType.BOOLEAN:
        if len(normalized) != 1 or normalized[0] not in {"true", "false"}:
            raise ValueError("BoolQuestion default_answer must be True, False, 'true', or 'false'.")
    elif question_type in {QuestionType.CHOICE, QuestionType.SCORE}:
        if len(normalized) != 1 or normalized[0] not in valid_ids:
            raise ValueError(
                f"{question_type.value.title()}Question default_answer must be one of "
                f"{sorted(valid_ids)}."
            )
    else:
        unknown = [v for v in normalized if v not in valid_ids]
        if unknown:
            raise ValueError(
                f"MultiLabelQuestion default_answer contains unknown option(s): {unknown}."
            )
    return normalized


@dataclass(frozen=True)
class ChoiceQuestion:
    """Mutually exclusive single-choice question."""

    instructions: str
    options: Mapping[str, str]
    when: ConditionSpec | Mapping[str, Any] | None = None
    default_answer: str | int | float | Sequence[str] | None = None

    def __post_init__(self) -> None:
        if len(self.options) < 2:
            raise ValueError("ChoiceQuestion requires at least two options.")
        coerced_when = _coerce_condition(self.when)
        valid_ids = {str(k) for k in self.options}
        coerced_default = _normalize_default_answer(
            self.default_answer,
            question_type=QuestionType.CHOICE,
            valid_ids=valid_ids,
            has_when=coerced_when is not None,
        )
        object.__setattr__(self, "when", coerced_when)
        object.__setattr__(self, "default_answer", coerced_default)


@dataclass(frozen=True)
class BoolQuestion:
    """Binary yes/no probability question (SystemOne ``noul``)."""

    instructions: str
    threshold: float = 0.5
    true_criteria: str | None = None
    false_criteria: str | None = None
    when: ConditionSpec | Mapping[str, Any] | None = None
    default_answer: bool | str | Sequence[str] | None = None

    def __post_init__(self) -> None:
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError("BoolQuestion threshold must be between 0.0 and 1.0.")
        coerced_when = _coerce_condition(self.when)
        coerced_default = _normalize_default_answer(
            self.default_answer,
            question_type=QuestionType.BOOLEAN,
            valid_ids={"true", "false"},
            has_when=coerced_when is not None,
        )
        object.__setattr__(self, "when", coerced_when)
        object.__setattr__(self, "default_answer", coerced_default)


NoulQuestion = BoolQuestion


def _normalize_score_options(options: Mapping[str, str] | Sequence[str]) -> dict[str, str]:
    """Normalize score rubric options into an ordered ``{id: description}`` mapping."""
    if isinstance(options, Mapping):
        return {str(k): str(v) for k, v in options.items()}
    if isinstance(options, Sequence) and not isinstance(options, (str, bytes, bytearray)):
        return {str(i): str(desc) for i, desc in enumerate(options)}
    raise TypeError(
        f"ScoreQuestion options must be a mapping or sequence, not {type(options).__name__}."
    )


@dataclass(frozen=True)
class ScoreQuestion:
    """Ordered rubric scoring question (SystemOne ``score``)."""

    instructions: str
    options: Mapping[str, str] | Sequence[str]
    when: ConditionSpec | Mapping[str, Any] | None = None
    default_answer: str | int | float | Sequence[str] | None = None

    def __post_init__(self) -> None:
        norm = _normalize_score_options(self.options)
        if not (2 <= len(norm) <= 10):
            raise ValueError("ScoreQuestion requires between 2 and 10 rubric levels.")
        coerced_when = _coerce_condition(self.when)
        coerced_default = _normalize_default_answer(
            self.default_answer,
            question_type=QuestionType.SCORE,
            valid_ids=set(norm.keys()),
            has_when=coerced_when is not None,
        )
        object.__setattr__(self, "when", coerced_when)
        object.__setattr__(self, "default_answer", coerced_default)


@dataclass(frozen=True)
class MultiLabelQuestion:
    """Multi-label question allowing zero, one, or many simultaneous answers."""

    instructions: str
    options: Mapping[str, str | Mapping[str, Any]]
    threshold: float = 0.55
    when: ConditionSpec | Mapping[str, Any] | None = None
    default_answer: str | Sequence[str] | None = None

    def __post_init__(self) -> None:
        if not self.options:
            raise ValueError("MultiLabelQuestion requires at least one option.")
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError("MultiLabelQuestion threshold must be between 0.0 and 1.0.")
        for opt_id in self.options:
            if COMPOSITE_SEPARATOR in str(opt_id):
                raise ValueError(
                    f"Option id '{opt_id}' cannot contain '{COMPOSITE_SEPARATOR}'."
                )
        coerced_when = _coerce_condition(self.when)
        valid_ids = {str(k) for k in self.options}
        coerced_default = _normalize_default_answer(
            self.default_answer,
            question_type=QuestionType.MULTILABEL,
            valid_ids=valid_ids,
            has_when=coerced_when is not None,
        )
        object.__setattr__(self, "when", coerced_when)
        object.__setattr__(self, "default_answer", coerced_default)


QuestionInput = (
    ChoiceQuestion
    | BoolQuestion
    | ScoreQuestion
    | MultiLabelQuestion
    | Mapping[str, Any]
)


# --- Typed Answers & Results ---


@dataclass(frozen=True)
class ChoiceAnswer:
    """Parsed response for a single-choice question."""

    choice: str
    probabilities: dict[str, float]
    confidence: float | None = None

    @property
    def value(self) -> str:
        """Return the winning choice identifier."""
        return self.choice

    def to_dict(self) -> dict[str, Any]:
        """Serialize this answer to a JSON-compatible dictionary."""
        return {
            "type": "choice",
            "choice": self.choice,
            "probabilities": self.probabilities,
            "confidence": self.confidence,
        }


@dataclass(frozen=True)
class BoolAnswer:
    """Parsed response for a binary yes/no (``noul``) question."""

    value: bool
    probability: float
    threshold: float
    confidence: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize this answer to a JSON-compatible dictionary."""
        return {
            "type": "boolean",
            "value": self.value,
            "probability": self.probability,
            "threshold": self.threshold,
            "confidence": self.confidence,
        }


@dataclass(frozen=True)
class ScoreAnswer:
    """Parsed response for an ordered rubric scoring question."""

    score: str
    numeric_score: float | None
    probabilities: dict[str, float]
    confidence: float | None = None

    @property
    def value(self) -> str:
        """Return the selected rubric key."""
        return self.score

    def to_dict(self) -> dict[str, Any]:
        """Serialize this answer to a JSON-compatible dictionary."""
        return {
            "type": "score",
            "score": self.score,
            "numeric_score": self.numeric_score,
            "probabilities": self.probabilities,
            "confidence": self.confidence,
        }


@dataclass(frozen=True)
class MultiLabelAnswer:
    """Aggregated response for a multi-label question across all option checks."""

    selected: list[str]
    probabilities: dict[str, float]
    thresholds: dict[str, float]
    confidence: float | None = None

    @property
    def value(self) -> list[str]:
        """Return the list of option IDs meeting their thresholds."""
        return self.selected

    def to_dict(self) -> dict[str, Any]:
        """Serialize this answer to a JSON-compatible dictionary."""
        return {
            "type": "multilabel",
            "selected": self.selected,
            "probabilities": self.probabilities,
            "thresholds": self.thresholds,
            "confidence": self.confidence,
        }


@dataclass(frozen=True)
class SkippedAnswer:
    """Placeholder answer for a follow-up question skipped because ``when`` was unmet."""

    question_type: str
    reason: str
    value: Any = None
    default_applied: bool = False
    skipped: bool = True

    def to_dict(self) -> dict[str, Any]:
        """Serialize this skipped answer to a JSON-compatible dictionary."""
        return {
            "type": self.question_type,
            "skipped": self.skipped,
            "reason": self.reason,
            "value": self.value,
            "default_applied": self.default_applied,
        }


TypedAnswer = ChoiceAnswer | BoolAnswer | ScoreAnswer | MultiLabelAnswer | SkippedAnswer


@dataclass(frozen=True)
class ClefDecisionResult:
    """Complete result returned by ``decide(...)`` or ``classify_from_yaml(...)``."""

    model: str
    answers: dict[str, TypedAnswer]
    usage: dict[str, int] = field(default_factory=dict)
    raw_responses: list[dict[str, Any]] = field(default_factory=list)
    skipped: dict[str, str] = field(default_factory=dict)

    def __getitem__(self, key: str) -> TypedAnswer:
        return self.answers[key]

    def __contains__(self, key: object) -> bool:
        return key in self.answers

    def get(self, key: str, default: TypedAnswer | None = None) -> TypedAnswer | None:
        """Return the typed answer for ``key``, or ``default`` if absent."""
        return self.answers.get(key, default)

    def is_skipped(self, key: str) -> bool:
        """Return True if ``key`` was skipped due to an unmet ``when`` condition."""
        return key in self.skipped

    def values_dict(self) -> dict[str, Any]:
        """Return a flat mapping of ``{question_id: winning_value}``."""
        return {key: ans.value for key, ans in self.answers.items()}

    def to_dict(self) -> dict[str, Any]:
        """Serialize the full decision result into a JSON-compatible dictionary."""
        return {
            "model": self.model,
            "answers": {key: ans.to_dict() for key, ans in self.answers.items()},
            "skipped": dict(self.skipped),
            "usage": dict(self.usage),
        }


# --- Shared Compilation & Parsing Core ---


@dataclass(frozen=True)
class _CompiledEntry:
    """Internal mapping entry linking a SystemOne question key back to a caller question."""

    compiled_key: str
    question_id: str
    kind: str  # "choice" | "boolean" | "score" | "multilabel_item"
    option_id: str | None
    option_ids: list[str]
    threshold: float
    payload: dict[str, Any]


@dataclass(frozen=True)
class _CompilationPlan:
    """Chunked ``/v1/systemone`` question payloads and ordering metadata."""

    question_order: list[str]
    entries: list[_CompiledEntry]
    batches: list[dict[str, dict[str, Any]]]


def _parse_multilabel_option(
    option_id: str,
    raw_spec: str | Mapping[str, Any],
    default_threshold: float,
) -> tuple[str, float]:
    """Extract ``(description, threshold)`` from a multilabel option value."""
    if isinstance(raw_spec, str):
        return raw_spec, default_threshold
    if isinstance(raw_spec, Mapping):
        desc = str(raw_spec.get("description", ""))
        thresh_raw = raw_spec.get("threshold", default_threshold)
        thresh = float(thresh_raw)
        if not 0.0 <= thresh <= 1.0:
            raise ValueError(f"Threshold for option '{option_id}' must be between 0.0 and 1.0.")
        return desc, thresh
    raise TypeError(
        f"Multilabel option '{option_id}' must be a description string or mapping."
    )


def _compile_sdk_questions(
    questions: Mapping[str, QuestionInput],
    max_questions_per_request: int,
) -> _CompilationPlan:
    """Compile high-level question objects and raw dicts into chunked SystemOne batches."""
    if not questions:
        raise ValueError("At least one question must be provided.")
    if max_questions_per_request < 1:
        raise ValueError("max_questions_per_request must be at least 1.")

    entries: list[_CompiledEntry] = []
    question_order: list[str] = list(questions.keys())

    for q_id, spec in questions.items():
        if COMPOSITE_SEPARATOR in q_id:
            raise ValueError(f"Question id '{q_id}' cannot contain '{COMPOSITE_SEPARATOR}'.")

        if isinstance(spec, MultiLabelQuestion):
            for opt_id_raw, opt_spec in spec.options.items():
                opt_id = str(opt_id_raw)
                desc, thresh = _parse_multilabel_option(opt_id, opt_spec, spec.threshold)
                compiled_key = f"{q_id}{COMPOSITE_SEPARATOR}{opt_id}"
                payload: dict[str, Any] = {
                    "type": "noul",
                    "instructions": (
                        f"{spec.instructions} Specifically: does '{opt_id}' apply? ({desc})"
                    ),
                    "criteria": {
                        "true": desc,
                        "false": f"Not present or not applicable: {desc}",
                    },
                }
                entries.append(
                    _CompiledEntry(
                        compiled_key=compiled_key,
                        question_id=q_id,
                        kind="multilabel_item",
                        option_id=opt_id,
                        option_ids=[],
                        threshold=thresh,
                        payload=payload,
                    )
                )
        elif isinstance(spec, ChoiceQuestion):
            criteria = {str(k): str(v) for k, v in spec.options.items()}
            entries.append(
                _CompiledEntry(
                    compiled_key=q_id,
                    question_id=q_id,
                    kind="choice",
                    option_id=None,
                    option_ids=list(criteria.keys()),
                    threshold=0.0,
                    payload={
                        "type": "choice",
                        "instructions": spec.instructions,
                        "criteria": criteria,
                    },
                )
            )
        elif isinstance(spec, BoolQuestion):
            true_text = spec.true_criteria or "Yes, the condition clearly applies."
            false_text = spec.false_criteria or "No, the condition does not apply."
            entries.append(
                _CompiledEntry(
                    compiled_key=q_id,
                    question_id=q_id,
                    kind="boolean",
                    option_id="true",
                    option_ids=[],
                    threshold=spec.threshold,
                    payload={
                        "type": "noul",
                        "instructions": spec.instructions,
                        "criteria": {"true": true_text, "false": false_text},
                    },
                )
            )
        elif isinstance(spec, ScoreQuestion):
            norm_opts = _normalize_score_options(spec.options)
            entries.append(
                _CompiledEntry(
                    compiled_key=q_id,
                    question_id=q_id,
                    kind="score",
                    option_id=None,
                    option_ids=list(norm_opts.keys()),
                    threshold=0.0,
                    payload={
                        "type": "score",
                        "instructions": spec.instructions,
                        "criteria": list(norm_opts.values()),
                    },
                )
            )
        elif isinstance(spec, Mapping):
            raw_type = spec.get("type")
            if raw_type not in {"choice", "noul", "score"}:
                raise ValueError(
                    f"Raw question '{q_id}' must specify type 'choice', 'noul', or 'score'."
                )
            payload_copy = {
                k: v for k, v in spec.items() if k not in {"threshold", "when", "default_answer"}
            }
            raw_criteria = payload_copy.get("criteria")
            if raw_type == "score":
                if isinstance(raw_criteria, Mapping):
                    opt_ids = [str(k) for k in raw_criteria.keys()]
                    payload_copy["criteria"] = [str(v) for v in raw_criteria.values()]
                elif isinstance(raw_criteria, Sequence) and not isinstance(
                    raw_criteria, (str, bytes, bytearray)
                ):
                    opt_ids = [str(i) for i in range(len(raw_criteria))]
                else:
                    opt_ids = []
            else:
                opt_ids = (
                    [str(k) for k in raw_criteria.keys()]
                    if isinstance(raw_criteria, Mapping)
                    else []
                )
            kind = "boolean" if raw_type == "noul" else str(raw_type)
            entries.append(
                _CompiledEntry(
                    compiled_key=q_id,
                    question_id=q_id,
                    kind=kind,
                    option_id="true" if kind == "boolean" else None,
                    option_ids=opt_ids,
                    threshold=float(spec.get("threshold", 0.5)),
                    payload=payload_copy,
                )
            )
        else:
            raise TypeError(f"Unsupported question spec for '{q_id}': {type(spec).__name__}")

    batches: list[dict[str, dict[str, Any]]] = []
    for idx in range(0, len(entries), max_questions_per_request):
        chunk = entries[idx : idx + max_questions_per_request]
        batches.append({entry.compiled_key: entry.payload for entry in chunk})

    return _CompilationPlan(question_order=question_order, entries=entries, batches=batches)


def _assemble_sdk_result(
    model: str,
    raw_responses: list[dict[str, Any]],
    plan: _CompilationPlan,
) -> ClefDecisionResult:
    """Merge raw SystemOne batch responses back into typed SDK answer objects."""
    merged_answers: dict[str, Any] = {}
    usage_totals: dict[str, int] = {}

    for body in raw_responses:
        answers = body.get("answers")
        if not isinstance(answers, dict):
            raise ValueError("Ollama /v1/systemone response missing 'answers' object.")
        merged_answers.update(answers)
        usage = body.get("usage")
        if isinstance(usage, dict):
            for key in ("input_tokens", "output_tokens"):
                val = usage.get(key)
                if isinstance(val, (int, float)):
                    usage_totals[key] = usage_totals.get(key, 0) + int(val)

    parsed: dict[str, TypedAnswer] = {}
    multilabel_buckets: dict[str, dict[str, Any]] = {}

    for entry in plan.entries:
        raw = merged_answers.get(entry.compiled_key)
        if not isinstance(raw, dict):
            raise ValueError(f"Missing answer for compiled question '{entry.compiled_key}'.")

        raw_conf = raw.get("confidence")
        confidence = _clamp_prob(raw_conf) if raw_conf is not None else None

        if entry.kind == "boolean":
            prob = _extract_noul_probability(raw)
            parsed[entry.question_id] = BoolAnswer(
                value=prob >= entry.threshold,
                probability=prob,
                threshold=entry.threshold,
                confidence=confidence if confidence is not None else max(prob, 1.0 - prob),
            )
        elif entry.kind == "multilabel_item":
            prob = _extract_noul_probability(raw)
            bucket = multilabel_buckets.setdefault(
                entry.question_id,
                {"selected": [], "probabilities": {}, "thresholds": {}, "confidences": []},
            )
            opt_id = entry.option_id or entry.compiled_key
            bucket["probabilities"][opt_id] = prob
            bucket["thresholds"][opt_id] = entry.threshold
            if prob >= entry.threshold:
                bucket["selected"].append(opt_id)
            bucket["confidences"].append(
                confidence if confidence is not None else max(prob, 1.0 - prob)
            )
        elif entry.kind == "choice":
            probs_raw = raw.get("probabilities")
            probs = (
                {str(k): _clamp_prob(v) for k, v in probs_raw.items()}
                if isinstance(probs_raw, dict)
                else {}
            )
            chosen = raw.get("choice")
            chosen_str = str(chosen) if chosen is not None else None
            if chosen_str is None and probs:
                chosen_str = max(probs, key=lambda key: probs[key])
            if chosen_str is None:
                raise ValueError(f"Choice answer '{entry.question_id}' missing 'choice'.")
            if not probs and entry.option_ids:
                probs = {oid: (1.0 if oid == chosen_str else 0.0) for oid in entry.option_ids}
            parsed[entry.question_id] = ChoiceAnswer(
                choice=chosen_str,
                probabilities=probs,
                confidence=confidence,
            )
        else:  # score
            chosen_str, numeric_score, probs = parse_score_answer(raw, entry.option_ids)
            parsed[entry.question_id] = ScoreAnswer(
                score=chosen_str,
                numeric_score=numeric_score,
                probabilities=probs,
                confidence=confidence,
            )

    for q_id, bucket in multilabel_buckets.items():
        confs: list[float] = bucket["confidences"]
        avg_conf = sum(confs) / len(confs) if confs else None
        parsed[q_id] = MultiLabelAnswer(
            selected=bucket["selected"],
            probabilities=bucket["probabilities"],
            thresholds=bucket["thresholds"],
            confidence=avg_conf,
        )

    ordered = {q_id: parsed[q_id] for q_id in plan.question_order if q_id in parsed}
    return ClefDecisionResult(
        model=model,
        answers=ordered,
        usage=usage_totals,
        raw_responses=raw_responses,
    )


@dataclass(frozen=True)
class _SdkQuestionMeta:
    """Normalized metadata for validating and scheduling conditional SDK questions."""

    question_id: str
    question_type: QuestionType
    valid_ids: set[str]
    is_numeric_score: bool
    when: ConditionSpec | None
    default_answer: list[str] | None


def _extract_sdk_question_meta(
    questions: Mapping[str, QuestionInput],
) -> dict[str, _SdkQuestionMeta]:
    """Extract normalized type, valid IDs, ``when``, and ``default_answer`` for every question."""
    meta_map: dict[str, _SdkQuestionMeta] = {}
    for q_id, spec in questions.items():
        if COMPOSITE_SEPARATOR in q_id:
            raise ValueError(f"Question id '{q_id}' cannot contain '{COMPOSITE_SEPARATOR}'.")
        if isinstance(spec, MultiLabelQuestion):
            valid_ids = {str(k) for k in spec.options}
            meta_map[q_id] = _SdkQuestionMeta(
                question_id=q_id,
                question_type=QuestionType.MULTILABEL,
                valid_ids=valid_ids,
                is_numeric_score=False,
                when=spec.when,  # type: ignore[arg-type]
                default_answer=spec.default_answer,  # type: ignore[arg-type]
            )
        elif isinstance(spec, ChoiceQuestion):
            valid_ids = {str(k) for k in spec.options}
            meta_map[q_id] = _SdkQuestionMeta(
                question_id=q_id,
                question_type=QuestionType.CHOICE,
                valid_ids=valid_ids,
                is_numeric_score=False,
                when=spec.when,  # type: ignore[arg-type]
                default_answer=spec.default_answer,  # type: ignore[arg-type]
            )
        elif isinstance(spec, BoolQuestion):
            meta_map[q_id] = _SdkQuestionMeta(
                question_id=q_id,
                question_type=QuestionType.BOOLEAN,
                valid_ids={"true", "false"},
                is_numeric_score=False,
                when=spec.when,  # type: ignore[arg-type]
                default_answer=spec.default_answer,  # type: ignore[arg-type]
            )
        elif isinstance(spec, ScoreQuestion):
            norm_opts = _normalize_score_options(spec.options)
            opt_ids = list(norm_opts.keys())
            meta_map[q_id] = _SdkQuestionMeta(
                question_id=q_id,
                question_type=QuestionType.SCORE,
                valid_ids=set(opt_ids),
                is_numeric_score=_all_numeric_ids(opt_ids),
                when=spec.when,  # type: ignore[arg-type]
                default_answer=spec.default_answer,  # type: ignore[arg-type]
            )
        elif isinstance(spec, Mapping):
            raw_type = spec.get("type")
            if raw_type not in {"choice", "noul", "score"}:
                raise ValueError(
                    f"Raw question '{q_id}' must specify type 'choice', 'noul', or 'score'."
                )
            q_type = QuestionType.BOOLEAN if raw_type == "noul" else QuestionType(raw_type)
            raw_criteria = spec.get("criteria")
            if q_type == QuestionType.BOOLEAN:
                opt_ids = ["true", "false"]
            elif q_type == QuestionType.SCORE:
                if isinstance(raw_criteria, Mapping):
                    opt_ids = [str(k) for k in raw_criteria.keys()]
                elif isinstance(raw_criteria, Sequence) and not isinstance(
                    raw_criteria, (str, bytes, bytearray)
                ):
                    opt_ids = [str(i) for i in range(len(raw_criteria))]
                else:
                    opt_ids = []
            else:
                opt_ids = (
                    [str(k) for k in raw_criteria.keys()]
                    if isinstance(raw_criteria, Mapping)
                    else []
                )
            coerced_when = _coerce_condition(spec.get("when"))
            coerced_default = _normalize_default_answer(
                spec.get("default_answer"),
                question_type=q_type,
                valid_ids=set(opt_ids),
                has_when=coerced_when is not None,
            )
            meta_map[q_id] = _SdkQuestionMeta(
                question_id=q_id,
                question_type=q_type,
                valid_ids=set(opt_ids),
                is_numeric_score=(q_type == QuestionType.SCORE and _all_numeric_ids(opt_ids)),
                when=coerced_when,
                default_answer=coerced_default,
            )
        else:
            raise TypeError(f"Unsupported question spec for '{q_id}': {type(spec).__name__}")
    return meta_map


def _plan_sdk_waves(
    questions: Mapping[str, QuestionInput],
) -> tuple[dict[str, _SdkQuestionMeta], list[list[str]]]:
    """Validate ``when`` clauses and compute topological execution waves for ``decide()``."""
    if not questions:
        raise ValueError("At least one question must be provided.")
    meta_map = _extract_sdk_question_meta(questions)
    validation_meta = {
        q_id: (m.question_type, m.valid_ids, m.is_numeric_score)
        for q_id, m in meta_map.items()
    }
    for q_id, meta in meta_map.items():
        if meta.when is not None:
            meta.when.validate_against(validation_meta, owner_id=q_id)
    deps_by_id = {
        q_id: (meta.when.referenced_questions() if meta.when is not None else set())
        for q_id, meta in meta_map.items()
    }
    waves = compute_dag_waves(list(questions.keys()), deps_by_id)
    return meta_map, waves


def _build_skipped_answer(meta: _SdkQuestionMeta, reason: str) -> SkippedAnswer:
    """Create a typed ``SkippedAnswer`` honoring an optional ``default_answer``."""
    defaults = meta.default_answer
    if defaults is None:
        return SkippedAnswer(
            question_type=meta.question_type.value,
            reason=reason,
            value=None,
            default_applied=False,
        )
    if meta.question_type == QuestionType.BOOLEAN:
        typed_value: Any = defaults[0] == "true"
    elif meta.question_type in {QuestionType.CHOICE, QuestionType.SCORE}:
        typed_value = defaults[0]
    else:
        typed_value = list(defaults)
    return SkippedAnswer(
        question_type=meta.question_type.value,
        reason=reason,
        value=typed_value,
        default_applied=True,
    )


def _extract_canonical_answer_ids(
    answer: TypedAnswer,
    default_ids: list[str] | None = None,
) -> list[str]:
    """Convert a parsed SDK answer into canonical string IDs for downstream ``when`` checks."""
    if isinstance(answer, ChoiceAnswer):
        return [answer.choice]
    if isinstance(answer, ScoreAnswer):
        return [answer.score]
    if isinstance(answer, BoolAnswer):
        return ["true" if answer.value else "false"]
    if isinstance(answer, MultiLabelAnswer):
        return list(answer.selected)
    if isinstance(answer, SkippedAnswer):
        return list(default_ids) if default_ids else []
    return []


def _taxonomy_to_sdk_questions(taxonomy: TaxonomyConfig) -> dict[str, QuestionInput]:
    """Convert a loaded ``TaxonomyConfig`` into standalone SDK question specs."""
    questions: dict[str, QuestionInput] = {}
    for q in taxonomy.questions:
        if q.type == QuestionType.MULTILABEL:
            opts: dict[str, str | Mapping[str, Any]] = {}
            for opt in q.options:
                if opt.threshold is not None:
                    opts[opt.id] = {"description": opt.description, "threshold": opt.threshold}
                else:
                    opts[opt.id] = opt.description
            questions[q.id] = MultiLabelQuestion(
                instructions=q.instructions,
                options=opts,
                threshold=q.threshold if q.threshold is not None else taxonomy.default_threshold,
                when=q.when,
                default_answer=q.default_answer,
            )
        elif q.type == QuestionType.CHOICE:
            questions[q.id] = ChoiceQuestion(
                instructions=q.instructions,
                options={opt.id: opt.description for opt in q.options},
                when=q.when,
                default_answer=q.default_answer,
            )
        elif q.type == QuestionType.BOOLEAN:
            questions[q.id] = BoolQuestion(
                instructions=q.instructions,
                threshold=q.threshold if q.threshold is not None else taxonomy.default_threshold,
                true_criteria=q.true_criteria,
                false_criteria=q.false_criteria,
                when=q.when,
                default_answer=q.default_answer,
            )
        elif q.type == QuestionType.SCORE:
            questions[q.id] = ScoreQuestion(
                instructions=q.instructions,
                options={opt.id: opt.description for opt in q.options},
                when=q.when,
                default_answer=q.default_answer,
            )
    return questions


def _build_payload(
    model: str,
    state: StateInput,
    questions: dict[str, dict[str, Any]],
    encoded_images: Sequence[str],
) -> dict[str, Any]:
    """Assemble a ``/v1/systemone`` request body, omitting ``images`` for text-only calls."""
    payload: dict[str, Any] = {
        "model": model,
        "state": _normalize_state(state),
        "questions": questions,
    }
    if encoded_images:
        payload["images"] = list(encoded_images)
    return payload


def _parse_health_response(
    base_url: str,
    model: str,
    data: dict[str, Any],
) -> BackendHealth:
    """Build a ``BackendHealth`` snapshot from an Ollama ``/api/tags`` JSON payload."""
    models = [
        str(entry.get("name"))
        for entry in data.get("models", [])
        if isinstance(entry, dict) and entry.get("name")
    ]
    ready = _model_matches(model, models)
    detail = (
        f"Connected to Ollama at {base_url}; model '{model}' is ready."
        if ready
        else f"Connected to Ollama at {base_url}, but model '{model}' is not pulled yet."
    )
    return BackendHealth(ok=True, model_ready=ready, detail=detail, available_models=models)


def _resolve_taxonomy(taxonomy: str | Path | TaxonomyConfig) -> TaxonomyConfig:
    """Load a ``TaxonomyConfig`` when given a YAML file path."""
    if isinstance(taxonomy, TaxonomyConfig):
        return taxonomy
    return load_taxonomy(Path(taxonomy))


# --- Synchronous Client ---


class ClefClient:
    """Synchronous Python client for Cloudflare Clef-Flash served by Ollama.

    Examples:
        >>> with ClefClient() as client:
        ...     ans = client.classify_choice(
        ...         {"bug": "Crash or error", "billing": "Invoice or payment"},
        ...         state="The app crashes when exporting PDF.",
        ...     )
        ...     print(ans.choice, ans.probabilities)
    """

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "clef-flash",
        *,
        timeout_seconds: float = 180.0,
        max_questions_per_request: int = 24,
        max_image_dim: int | None = 1024,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        """Initialize the synchronous Ollama ``/v1/systemone`` HTTP client."""
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.max_questions_per_request = max_questions_per_request
        self.max_image_dim = max_image_dim
        self._client = httpx.Client(
            base_url=self.base_url,
            timeout=timeout_seconds,
            transport=transport,
        )

    def close(self) -> None:
        """Close the underlying HTTP connection pool."""
        self._client.close()

    def __enter__(self) -> ClefClient:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def check_health(self) -> BackendHealth:
        """Verify Ollama reachability and whether the configured model tag is available."""
        try:
            response = self._client.get("/api/tags", timeout=5.0)
            _raise_for_ollama_status(response)
            return _parse_health_response(self.base_url, self.model, response.json())
        except httpx.HTTPError as exc:
            return BackendHealth(
                ok=False,
                model_ready=False,
                detail=f"Cannot reach Ollama at {self.base_url}: {exc}",
            )

    def pull_model(self) -> dict[str, Any]:
        """Download the configured model tag via Ollama's ``POST /api/pull`` endpoint."""
        response = self._client.post(
            "/api/pull",
            json={"model": self.model, "stream": False},
            timeout=600.0,
        )
        _raise_for_ollama_status(response)
        return response.json()

    def raw_systemone(
        self,
        questions: Mapping[str, Mapping[str, Any]],
        *,
        state: StateInput = "",
        images: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Send a single raw ``POST /v1/systemone`` request and return the JSON response."""
        payload = _build_payload(
            self.model,
            state,
            {k: dict(v) for k, v in questions.items()},
            images or [],
        )
        response = self._client.post("/v1/systemone", json=payload)
        _raise_for_ollama_status(response)
        return response.json()

    def decide(
        self,
        questions: Mapping[str, QuestionInput],
        *,
        state: StateInput = "",
        images: ImageInput | Sequence[ImageInput] | None = None,
    ) -> ClefDecisionResult:
        """Evaluate any mix of typed questions (including conditional ``when`` waves)."""
        meta_map, waves = _plan_sdk_waves(questions)
        encoded_images: list[str] | None = None
        all_answers: dict[str, TypedAnswer] = {}
        resolved_ids: dict[str, list[str]] = {}
        skipped_map: dict[str, str] = {}
        usage_totals: dict[str, int] = {}
        all_raw: list[dict[str, Any]] = []

        for wave in waves:
            active_qs: dict[str, QuestionInput] = {}
            for q_id in wave:
                meta = meta_map[q_id]
                if meta.when is not None and not meta.when.evaluate(resolved_ids):
                    reason = meta.when.describe()
                    ans = _build_skipped_answer(meta, reason)
                    all_answers[q_id] = ans
                    skipped_map[q_id] = reason
                    resolved_ids[q_id] = _extract_canonical_answer_ids(ans, meta.default_answer)
                else:
                    active_qs[q_id] = questions[q_id]

            if not active_qs:
                continue
            if encoded_images is None:
                encoded_images = normalize_images(images, max_dim=self.max_image_dim)
            plan = _compile_sdk_questions(active_qs, self.max_questions_per_request)
            raw_responses = [
                self.raw_systemone(batch, state=state, images=encoded_images)
                for batch in plan.batches
            ]
            wave_result = _assemble_sdk_result(self.model, raw_responses, plan)
            all_raw.extend(wave_result.raw_responses)
            for key, val in wave_result.usage.items():
                usage_totals[key] = usage_totals.get(key, 0) + val
            for q_id, ans in wave_result.answers.items():
                all_answers[q_id] = ans
                resolved_ids[q_id] = _extract_canonical_answer_ids(
                    ans, meta_map[q_id].default_answer
                )

        ordered = {q_id: all_answers[q_id] for q_id in questions}
        return ClefDecisionResult(
            model=self.model,
            answers=ordered,
            usage=usage_totals,
            raw_responses=all_raw,
            skipped=skipped_map,
        )

    def classify_choice(
        self,
        options: Mapping[str, str],
        *,
        instructions: str = "Select the single best matching option.",
        state: StateInput = "",
        images: ImageInput | Sequence[ImageInput] | None = None,
    ) -> ChoiceAnswer:
        """Classify text/JSON/images into one mutually exclusive option."""
        result = self.decide(
            {"choice": ChoiceQuestion(instructions=instructions, options=options)},
            state=state,
            images=images,
        )
        return result.answers["choice"]  # type: ignore[return-value]

    def classify_multilabel(
        self,
        options: Mapping[str, str | Mapping[str, Any]],
        *,
        instructions: str = "Determine which options apply.",
        threshold: float = 0.55,
        state: StateInput = "",
        images: ImageInput | Sequence[ImageInput] | None = None,
    ) -> MultiLabelAnswer:
        """Evaluate multiple independent yes/no options and return those above threshold."""
        result = self.decide(
            {
                "labels": MultiLabelQuestion(
                    instructions=instructions,
                    options=options,
                    threshold=threshold,
                )
            },
            state=state,
            images=images,
        )
        return result.answers["labels"]  # type: ignore[return-value]

    def check_bool(
        self,
        instructions: str,
        *,
        threshold: float = 0.5,
        true_criteria: str | None = None,
        false_criteria: str | None = None,
        state: StateInput = "",
        images: ImageInput | Sequence[ImageInput] | None = None,
    ) -> BoolAnswer:
        """Evaluate a binary yes/no proposition and return its calibrated probability."""
        result = self.decide(
            {
                "check": BoolQuestion(
                    instructions=instructions,
                    threshold=threshold,
                    true_criteria=true_criteria,
                    false_criteria=false_criteria,
                )
            },
            state=state,
            images=images,
        )
        return result.answers["check"]  # type: ignore[return-value]

    def score(
        self,
        options: Mapping[str, str] | Sequence[str],
        *,
        instructions: str = "Rate against the provided rubric.",
        state: StateInput = "",
        images: ImageInput | Sequence[ImageInput] | None = None,
    ) -> ScoreAnswer:
        """Score text/JSON/images against an ordered rubric."""
        result = self.decide(
            {"score": ScoreQuestion(instructions=instructions, options=options)},
            state=state,
            images=images,
        )
        return result.answers["score"]  # type: ignore[return-value]

    def classify_from_yaml(
        self,
        taxonomy: str | Path | TaxonomyConfig,
        *,
        images: ImageInput | Sequence[ImageInput] | None = None,
        state: StateInput | None = None,
    ) -> ClefDecisionResult:
        """Evaluate all questions defined in a taxonomy YAML file."""
        cfg = _resolve_taxonomy(taxonomy)
        effective_state = cfg.state_prompt if state is None else state
        return self.decide(
            _taxonomy_to_sdk_questions(cfg),
            state=effective_state,
            images=images,
        )


# --- Asynchronous Client ---


class AsyncClefClient:
    """Asynchronous Python client for Cloudflare Clef-Flash served by Ollama."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "clef-flash",
        *,
        timeout_seconds: float = 180.0,
        max_questions_per_request: int = 24,
        max_image_dim: int | None = 1024,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        """Initialize the asynchronous Ollama ``/v1/systemone`` HTTP client."""
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.max_questions_per_request = max_questions_per_request
        self.max_image_dim = max_image_dim
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=timeout_seconds,
            transport=transport,
        )

    async def aclose(self) -> None:
        """Close the underlying async HTTP connection pool."""
        await self._client.aclose()

    async def __aenter__(self) -> AsyncClefClient:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.aclose()

    async def check_health(self) -> BackendHealth:
        """Verify Ollama reachability and whether the configured model tag is available."""
        try:
            response = await self._client.get("/api/tags", timeout=5.0)
            _raise_for_ollama_status(response)
            return _parse_health_response(self.base_url, self.model, response.json())
        except httpx.HTTPError as exc:
            return BackendHealth(
                ok=False,
                model_ready=False,
                detail=f"Cannot reach Ollama at {self.base_url}: {exc}",
            )

    async def pull_model(self) -> dict[str, Any]:
        """Download the configured model tag via Ollama's ``POST /api/pull`` endpoint."""
        response = await self._client.post(
            "/api/pull",
            json={"model": self.model, "stream": False},
            timeout=600.0,
        )
        _raise_for_ollama_status(response)
        return response.json()

    async def raw_systemone(
        self,
        questions: Mapping[str, Mapping[str, Any]],
        *,
        state: StateInput = "",
        images: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Send a single raw ``POST /v1/systemone`` request and return the JSON response."""
        payload = _build_payload(
            self.model,
            state,
            {k: dict(v) for k, v in questions.items()},
            images or [],
        )
        response = await self._client.post("/v1/systemone", json=payload)
        _raise_for_ollama_status(response)
        return response.json()

    async def decide(
        self,
        questions: Mapping[str, QuestionInput],
        *,
        state: StateInput = "",
        images: ImageInput | Sequence[ImageInput] | None = None,
    ) -> ClefDecisionResult:
        """Evaluate any mix of typed questions (including conditional ``when`` waves)."""
        meta_map, waves = _plan_sdk_waves(questions)
        encoded_images: list[str] | None = None
        all_answers: dict[str, TypedAnswer] = {}
        resolved_ids: dict[str, list[str]] = {}
        skipped_map: dict[str, str] = {}
        usage_totals: dict[str, int] = {}
        all_raw: list[dict[str, Any]] = []

        for wave in waves:
            active_qs: dict[str, QuestionInput] = {}
            for q_id in wave:
                meta = meta_map[q_id]
                if meta.when is not None and not meta.when.evaluate(resolved_ids):
                    reason = meta.when.describe()
                    ans = _build_skipped_answer(meta, reason)
                    all_answers[q_id] = ans
                    skipped_map[q_id] = reason
                    resolved_ids[q_id] = _extract_canonical_answer_ids(ans, meta.default_answer)
                else:
                    active_qs[q_id] = questions[q_id]

            if not active_qs:
                continue
            if encoded_images is None:
                encoded_images = normalize_images(images, max_dim=self.max_image_dim)
            plan = _compile_sdk_questions(active_qs, self.max_questions_per_request)
            raw_responses = [
                await self.raw_systemone(batch, state=state, images=encoded_images)
                for batch in plan.batches
            ]
            wave_result = _assemble_sdk_result(self.model, raw_responses, plan)
            all_raw.extend(wave_result.raw_responses)
            for key, val in wave_result.usage.items():
                usage_totals[key] = usage_totals.get(key, 0) + val
            for q_id, ans in wave_result.answers.items():
                all_answers[q_id] = ans
                resolved_ids[q_id] = _extract_canonical_answer_ids(
                    ans, meta_map[q_id].default_answer
                )

        ordered = {q_id: all_answers[q_id] for q_id in questions}
        return ClefDecisionResult(
            model=self.model,
            answers=ordered,
            usage=usage_totals,
            raw_responses=all_raw,
            skipped=skipped_map,
        )

    async def classify_choice(
        self,
        options: Mapping[str, str],
        *,
        instructions: str = "Select the single best matching option.",
        state: StateInput = "",
        images: ImageInput | Sequence[ImageInput] | None = None,
    ) -> ChoiceAnswer:
        """Classify text/JSON/images into one mutually exclusive option."""
        result = await self.decide(
            {"choice": ChoiceQuestion(instructions=instructions, options=options)},
            state=state,
            images=images,
        )
        return result.answers["choice"]  # type: ignore[return-value]

    async def classify_multilabel(
        self,
        options: Mapping[str, str | Mapping[str, Any]],
        *,
        instructions: str = "Determine which options apply.",
        threshold: float = 0.55,
        state: StateInput = "",
        images: ImageInput | Sequence[ImageInput] | None = None,
    ) -> MultiLabelAnswer:
        """Evaluate multiple independent yes/no options and return those above threshold."""
        result = await self.decide(
            {
                "labels": MultiLabelQuestion(
                    instructions=instructions,
                    options=options,
                    threshold=threshold,
                )
            },
            state=state,
            images=images,
        )
        return result.answers["labels"]  # type: ignore[return-value]

    async def check_bool(
        self,
        instructions: str,
        *,
        threshold: float = 0.5,
        true_criteria: str | None = None,
        false_criteria: str | None = None,
        state: StateInput = "",
        images: ImageInput | Sequence[ImageInput] | None = None,
    ) -> BoolAnswer:
        """Evaluate a binary yes/no proposition and return its calibrated probability."""
        result = await self.decide(
            {
                "check": BoolQuestion(
                    instructions=instructions,
                    threshold=threshold,
                    true_criteria=true_criteria,
                    false_criteria=false_criteria,
                )
            },
            state=state,
            images=images,
        )
        return result.answers["check"]  # type: ignore[return-value]

    async def score(
        self,
        options: Mapping[str, str] | Sequence[str],
        *,
        instructions: str = "Rate against the provided rubric.",
        state: StateInput = "",
        images: ImageInput | Sequence[ImageInput] | None = None,
    ) -> ScoreAnswer:
        """Score text/JSON/images against an ordered rubric."""
        result = await self.decide(
            {"score": ScoreQuestion(instructions=instructions, options=options)},
            state=state,
            images=images,
        )
        return result.answers["score"]  # type: ignore[return-value]

    async def classify_from_yaml(
        self,
        taxonomy: str | Path | TaxonomyConfig,
        *,
        images: ImageInput | Sequence[ImageInput] | None = None,
        state: StateInput | None = None,
    ) -> ClefDecisionResult:
        """Evaluate all questions defined in a taxonomy YAML file."""
        cfg = _resolve_taxonomy(taxonomy)
        effective_state = cfg.state_prompt if state is None else state
        return await self.decide(
            _taxonomy_to_sdk_questions(cfg),
            state=effective_state,
            images=images,
        )


def format_result_json(result: ClefDecisionResult, *, indent: int = 2) -> str:
    """Pretty-print a ``ClefDecisionResult`` as JSON."""
    return json.dumps(result.to_dict(), indent=indent)
