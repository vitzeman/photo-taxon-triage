"""Repository queries and deterministic effective-classification merging."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.orm import Session, selectinload

from image_classifier.db.models import AIPrediction, ImageRecord, ManualOverride, utcnow
from image_classifier.taxonomy import (
    SKIPPED_FILTER_VALUE,
    QuestionSpec,
    QuestionType,
    TaxonomyConfig,
)


@dataclass(frozen=True)
class AnswerDetail:
    """Merged AI and manual state for a single answer option within a question."""

    answer_id: str
    probability: float | None
    ai_predicted: bool
    manual_action: str | None
    effective: bool
    threshold: float | None = None


@dataclass(frozen=True)
class EffectiveQuestionResult:
    """Resolved classification state for one question on an image."""

    question_id: str
    title: str
    question_type: str
    effective_answers: list[str]
    ai_answers: list[str]
    has_override: bool
    confidence: float | None
    answers: list[AnswerDetail] = field(default_factory=list)
    skipped: bool = False
    skip_reason: str | None = None


@dataclass(frozen=True)
class ImageFilterParams:
    """Filtering and pagination options for querying indexed images."""

    search: str | None = None
    status: str | None = None
    reviewed: bool | None = None
    question_id: str | None = None
    answer_id: str | None = None
    min_confidence: float | None = None
    max_confidence: float | None = None
    include_missing: bool = False
    page: int = 1
    page_size: int = 40


@dataclass(frozen=True)
class ImageListResult:
    """Paginated image list along with ordered matching IDs for prev/next navigation."""

    items: list[tuple[ImageRecord, dict[str, EffectiveQuestionResult]]]
    total: int
    page: int
    page_size: int
    matching_ids: list[int]


def _resolve_single_question(
    question: QuestionSpec,
    preds_by_answer: Mapping[str, Any],
    overrides_by_answer: Mapping[str, Any],
    default_threshold: float,
) -> EffectiveQuestionResult:
    """Merge AI predictions and manual overrides for one taxonomy question."""
    has_override = bool(overrides_by_answer)
    answer_details: list[AnswerDetail] = []
    ai_answers: list[str] = []
    effective_answers: list[str] = []
    confidence_values: list[float] = []

    if question.type == QuestionType.MULTILABEL:
        for opt in question.options:
            pred = preds_by_answer.get(opt.id)
            ovr = overrides_by_answer.get(opt.id)
            ai_pred = bool(pred.is_predicted) if pred else False
            if ai_pred:
                ai_answers.append(opt.id)
            manual_action = ovr.action if ovr else None
            if manual_action == "set":
                eff = True
            elif manual_action == "unset":
                eff = False
            else:
                eff = ai_pred
            if eff:
                effective_answers.append(opt.id)
            if pred is not None and pred.confidence is not None:
                confidence_values.append(pred.confidence)
            answer_details.append(
                AnswerDetail(
                    answer_id=opt.id,
                    probability=pred.probability if pred else None,
                    ai_predicted=ai_pred,
                    manual_action=manual_action,
                    effective=eff,
                    threshold=question.effective_threshold(default_threshold, opt),
                )
            )
    elif question.type in {QuestionType.CHOICE, QuestionType.SCORE}:
        override_set = next(
            (ans_id for ans_id, ovr in overrides_by_answer.items() if ovr.action == "set"),
            None,
        )
        for opt in question.options:
            pred = preds_by_answer.get(opt.id)
            ovr = overrides_by_answer.get(opt.id)
            ai_pred = bool(pred.is_predicted) if pred else False
            if ai_pred:
                ai_answers.append(opt.id)
            manual_action = ovr.action if ovr else None
            if override_set is not None:
                eff = opt.id == override_set
            elif manual_action == "unset":
                eff = False
            else:
                eff = ai_pred
            if eff:
                effective_answers.append(opt.id)
            if pred is not None and pred.confidence is not None:
                confidence_values.append(pred.confidence)
            answer_details.append(
                AnswerDetail(
                    answer_id=opt.id,
                    probability=pred.probability if pred else None,
                    ai_predicted=ai_pred,
                    manual_action=manual_action,
                    effective=eff,
                    threshold=None,
                )
            )
    else:  # BOOLEAN
        pred = preds_by_answer.get("true")
        ovr = overrides_by_answer.get("true")
        ai_true = bool(pred.is_predicted) if pred else False
        if pred is not None:
            ai_answers.append("true" if ai_true else "false")
        manual_action = ovr.action if ovr else None
        if manual_action == "set":
            eff_true = True
        elif manual_action == "unset":
            eff_true = False
        else:
            eff_true = ai_true
        if pred is not None or manual_action is not None:
            effective_answers.append("true" if eff_true else "false")
        if pred is not None and pred.confidence is not None:
            confidence_values.append(pred.confidence)
        answer_details.append(
            AnswerDetail(
                answer_id="true",
                probability=pred.probability if pred else None,
                ai_predicted=ai_true,
                manual_action=manual_action,
                effective=eff_true,
                threshold=question.effective_threshold(default_threshold),
            )
        )

    confidence = max(confidence_values) if confidence_values else None
    return EffectiveQuestionResult(
        question_id=question.id,
        title=question.title or question.id,
        question_type=question.type.value,
        effective_answers=effective_answers,
        ai_answers=ai_answers,
        has_override=has_override,
        confidence=confidence,
        answers=answer_details,
    )


def _resolve_skipped_question(
    question: QuestionSpec,
    default_threshold: float,
    skip_reason: str,
) -> EffectiveQuestionResult:
    """Build a resolved result for a follow-up question whose ``when`` condition is unmet."""
    default_answers = list(question.default_answer) if question.default_answer is not None else []
    answer_details: list[AnswerDetail] = []

    if question.type == QuestionType.BOOLEAN:
        answer_details.append(
            AnswerDetail(
                answer_id="true",
                probability=None,
                ai_predicted=False,
                manual_action=None,
                effective="true" in default_answers,
                threshold=question.effective_threshold(default_threshold),
            )
        )
    else:
        for opt in question.options:
            answer_details.append(
                AnswerDetail(
                    answer_id=opt.id,
                    probability=None,
                    ai_predicted=False,
                    manual_action=None,
                    effective=opt.id in default_answers,
                    threshold=(
                        question.effective_threshold(default_threshold, opt)
                        if question.type == QuestionType.MULTILABEL
                        else None
                    ),
                )
            )

    return EffectiveQuestionResult(
        question_id=question.id,
        title=question.title or question.id,
        question_type=question.type.value,
        effective_answers=default_answers,
        ai_answers=[],
        has_override=False,
        confidence=None,
        answers=answer_details,
        skipped=True,
        skip_reason=skip_reason,
    )


def resolve_effective_from_maps(
    preds_map: Mapping[str, Mapping[str, Any]],
    overrides_map: Mapping[str, Mapping[str, Any]],
    taxonomy: TaxonomyConfig,
) -> dict[str, EffectiveQuestionResult]:
    """Compute effective answers per question from pre-grouped prediction/override maps."""
    computed: dict[str, EffectiveQuestionResult] = {}
    resolved_answers: dict[str, list[str]] = {}
    answered_flags: dict[str, bool] = {}

    for question in taxonomy.topological_order():
        preds_for_q = preds_map.get(question.id, {})
        overrides_for_q = overrides_map.get(question.id, {})

        if question.when is not None:
            deps = question.dependencies()
            if all(answered_flags.get(dep, False) for dep in deps):
                if not question.when.evaluate(resolved_answers):
                    res = _resolve_skipped_question(
                        question=question,
                        default_threshold=taxonomy.default_threshold,
                        skip_reason=question.when.describe(),
                    )
                    computed[question.id] = res
                    resolved_answers[question.id] = list(res.effective_answers)
                    answered_flags[question.id] = True
                    continue

        res = _resolve_single_question(
            question=question,
            preds_by_answer=preds_for_q,
            overrides_by_answer=overrides_for_q,
            default_threshold=taxonomy.default_threshold,
        )
        computed[question.id] = res
        resolved_answers[question.id] = list(res.effective_answers)
        answered_flags[question.id] = bool(preds_for_q or overrides_for_q)

    return {q.id: computed[q.id] for q in taxonomy.questions}


def resolve_effective_classifications(
    image: ImageRecord,
    taxonomy: TaxonomyConfig,
) -> dict[str, EffectiveQuestionResult]:
    """Compute effective answers per question in DAG order, honoring overrides and ``when``."""
    preds_map: dict[str, dict[str, AIPrediction]] = {}
    for pred in image.predictions:
        preds_map.setdefault(pred.question_id, {})[pred.answer_id] = pred

    overrides_map: dict[str, dict[str, ManualOverride]] = {}
    for ovr in image.overrides:
        overrides_map.setdefault(ovr.question_id, {})[ovr.answer_id] = ovr

    return resolve_effective_from_maps(preds_map, overrides_map, taxonomy)


def _question_matches_filter(
    effective: dict[str, EffectiveQuestionResult],
    question_id: str | None,
    answer_id: str | None,
) -> bool:
    """Return True if an image's effective answers match the optional question/answer filter."""
    if not question_id:
        return True
    res = effective.get(question_id)
    if res is None:
        return False
    if answer_id == SKIPPED_FILTER_VALUE:
        return res.skipped
    if not answer_id:
        return bool(res.effective_answers)
    return answer_id in res.effective_answers


def _confidence_matches_filter(
    effective: dict[str, EffectiveQuestionResult],
    question_id: str | None,
    min_confidence: float | None,
    max_confidence: float | None,
) -> bool:
    """Check whether image confidence falls within optional bounds."""
    if min_confidence is None and max_confidence is None:
        return True
    candidates: list[float] = []
    if question_id and question_id in effective:
        conf = effective[question_id].confidence
        if conf is not None:
            candidates.append(conf)
    else:
        for res in effective.values():
            if res.confidence is not None:
                candidates.append(res.confidence)
    if not candidates:
        return False
    score = sum(candidates) / len(candidates)
    if min_confidence is not None and score < min_confidence:
        return False
    if max_confidence is not None and score > max_confidence:
        return False
    return True


class ImageRepository:
    """Database access layer encapsulating asset, prediction, and override persistence."""

    def __init__(self, session: Session) -> None:
        """Bind the repository to an active SQLAlchemy session."""
        self.session = session

    def get_image(self, image_id: int) -> ImageRecord | None:
        """Fetch an image record with eager-loaded predictions and overrides."""
        stmt = (
            select(ImageRecord)
            .options(selectinload(ImageRecord.predictions), selectinload(ImageRecord.overrides))
            .where(ImageRecord.id == image_id)
        )
        return self.session.scalar(stmt)

    def upsert_scanned_asset(
        self,
        *,
        source: str,
        external_id: str | None,
        relative_path: str,
        filename: str,
        file_size: int,
        mime_type: str,
        width: int,
        height: int,
        sha256: str,
        sha1: str,
        present_paths: set[str],
    ) -> tuple[ImageRecord, str]:
        """Insert or update a scanned image, relocating records when a file is moved.

        Returns ``(record, action)`` where ``action`` is ``"created"``, ``"updated"``,
        ``"moved"``, or ``"unchanged"``.
        """
        existing = self.session.scalar(
            select(ImageRecord).where(ImageRecord.relative_path == relative_path)
        )
        if existing is not None:
            changed = False
            content_replaced = existing.sha256 != sha256
            if content_replaced:
                # A different file now occupies this path; clear stale AI & human labels.
                self.session.execute(
                    delete(AIPrediction).where(AIPrediction.image_id == existing.id)
                )
                self.session.execute(
                    delete(ManualOverride).where(ManualOverride.image_id == existing.id)
                )
                existing.reviewed = False
                existing.classified_at = None
                existing.taxonomy_hash = None
                existing.model_name = None
                existing.status = "pending"
                existing.error_message = None
                self.session.expire(existing, ["predictions", "overrides"])
                changed = True
            if (
                content_replaced
                or existing.file_size != file_size
                or existing.width != width
                or existing.height != height
                or existing.mime_type != mime_type
            ):
                existing.sha256 = sha256
                existing.sha1 = sha1
                existing.file_size = file_size
                existing.width = width
                existing.height = height
                existing.mime_type = mime_type
                existing.status = "pending"
                existing.error_message = None
                changed = True
            if existing.status == "missing":
                existing.status = "classified" if existing.classified_at else "pending"
                changed = True
            if external_id and existing.external_id != external_id:
                existing.external_id = external_id
                changed = True
            if existing.source != source:
                existing.source = source
                changed = True
            if changed:
                existing.updated_at = utcnow()
                return existing, "updated"
            return existing, "unchanged"

        # Detect moved/renamed file by matching identical sha256 whose old path disappeared.
        candidates = self.session.scalars(
            select(ImageRecord).where(ImageRecord.sha256 == sha256).order_by(ImageRecord.id.asc())
        ).all()
        for candidate in candidates:
            if candidate.relative_path not in present_paths:
                candidate.relative_path = relative_path
                candidate.filename = filename
                candidate.file_size = file_size
                candidate.mime_type = mime_type
                candidate.width = width
                candidate.height = height
                candidate.sha1 = sha1
                if candidate.status == "missing":
                    candidate.status = "classified" if candidate.classified_at else "pending"
                candidate.updated_at = utcnow()
                return candidate, "moved"

        record = ImageRecord(
            source=source,
            external_id=external_id,
            relative_path=relative_path,
            filename=filename,
            file_size=file_size,
            mime_type=mime_type,
            width=width,
            height=height,
            sha256=sha256,
            sha1=sha1,
            status="pending",
        )
        self.session.add(record)
        self.session.flush()
        return record, "created"

    def mark_missing_paths_not_in(self, present_paths: set[str], source: str = "local") -> int:
        """Mark images from ``source`` whose path is absent from ``present_paths`` as missing."""
        records = self.session.scalars(
            select(ImageRecord).where(ImageRecord.source == source, ImageRecord.status != "missing")
        ).all()
        marked = 0
        for record in records:
            if record.relative_path not in present_paths:
                record.status = "missing"
                record.updated_at = utcnow()
                marked += 1
        return marked

    def mark_missing_except(self, seen_ids: set[int], source: str = "local") -> int:
        """Mark images from ``source`` absent from ``seen_ids`` as ``missing``."""
        records = self.session.scalars(
            select(ImageRecord).where(ImageRecord.source == source, ImageRecord.status != "missing")
        ).all()
        marked = 0
        for record in records:
            if record.id not in seen_ids:
                record.status = "missing"
                record.updated_at = utcnow()
                marked += 1
        return marked

    def _recompute_status_for_taxonomy(
        self,
        record: ImageRecord,
        taxonomy: TaxonomyConfig,
        *,
        allow_from_failed: bool = False,
    ) -> None:
        """Recompute ``record.status`` from whether all applicable questions have predictions."""
        if record.status == "missing":
            return
        if record.status == "failed" and not allow_from_failed:
            return
        self.session.expire(record, ["predictions", "overrides"])
        refreshed = self.get_image(record.id)
        if refreshed is None:
            return
        effective = resolve_effective_classifications(refreshed, taxonomy)
        present_q_ids = {pred.question_id for pred in refreshed.predictions}
        applicable_q_ids = {q.id for q in taxonomy.questions if not effective[q.id].skipped}
        if applicable_q_ids.issubset(present_q_ids):
            record.status = "classified"
            record.taxonomy_hash = taxonomy.content_hash
        else:
            record.status = "pending"

    def replace_ai_predictions(
        self,
        image_id: int,
        predictions: Sequence[dict[str, Any]],
        *,
        model_name: str,
        taxonomy_hash: str,
        question_ids: Sequence[str] | None = None,
        all_taxonomy_question_ids: Sequence[str] | None = None,
        question_hashes: Mapping[str, str] | None = None,
        taxonomy: TaxonomyConfig | None = None,
        clear_question_ids: Sequence[str] | None = None,
    ) -> ImageRecord:
        """Upsert AI predictions without modifying manual overrides or review status.

        When ``question_ids`` is given, only rows belonging to those questions (plus any
        ``clear_question_ids`` that were skipped by ``when``) are replaced; other
        questions' stored predictions remain untouched. The image transitions to
        ``status="classified"`` once every applicable (non-skipped) question in the
        taxonomy has at least one prediction.
        """
        record = self.get_image(image_id)
        if record is None:
            raise ValueError(f"Image {image_id} not found.")

        if question_ids is None:
            self.session.execute(delete(AIPrediction).where(AIPrediction.image_id == image_id))
        else:
            target_ids = list(dict.fromkeys([*question_ids, *(clear_question_ids or ())]))
            if target_ids:
                self.session.execute(
                    delete(AIPrediction).where(
                        AIPrediction.image_id == image_id,
                        AIPrediction.question_id.in_(target_ids),
                    )
                )

        now = utcnow()
        for item in predictions:
            q_id = item["question_id"]
            item_hash = (
                question_hashes.get(q_id, taxonomy_hash) if question_hashes else taxonomy_hash
            )
            self.session.add(
                AIPrediction(
                    image_id=image_id,
                    question_id=q_id,
                    question_type=item["question_type"],
                    answer_id=item["answer_id"],
                    probability=float(item["probability"]),
                    confidence=item.get("confidence"),
                    is_predicted=bool(item["is_predicted"]),
                    model_name=model_name,
                    taxonomy_hash=item_hash,
                    created_at=now,
                )
            )
        self.session.flush()

        if taxonomy is not None:
            self._recompute_status_for_taxonomy(record, taxonomy, allow_from_failed=True)
        elif question_ids is None or all_taxonomy_question_ids is None:
            record.status = "classified"
            record.taxonomy_hash = taxonomy_hash
        else:
            present_q_ids = set(
                self.session.scalars(
                    select(AIPrediction.question_id)
                    .where(AIPrediction.image_id == image_id)
                    .distinct()
                ).all()
            )
            if set(all_taxonomy_question_ids).issubset(present_q_ids):
                record.status = "classified"
                record.taxonomy_hash = taxonomy_hash
            else:
                record.status = "pending"

        record.error_message = None
        record.model_name = model_name
        record.classified_at = now
        record.updated_at = now
        self.session.flush()
        self.session.expire(record, ["predictions"])
        return record

    def mark_image_failed(self, image_id: int, error_message: str) -> None:
        """Record a classification error for an image."""
        record = self.get_image(image_id)
        if record is None:
            return
        record.status = "failed"
        record.error_message = error_message[:2000]
        record.updated_at = utcnow()
        self.session.flush()

    def set_question_override(
        self,
        image_id: int,
        question: QuestionSpec,
        selected_answers: Sequence[str],
        *,
        taxonomy: TaxonomyConfig | None = None,
    ) -> ImageRecord:
        """Persist explicit manual overrides for one question so AI re-runs preserve them."""
        record = self.get_image(image_id)
        if record is None:
            raise ValueError(f"Image {image_id} not found.")

        if taxonomy is not None:
            current_eff = resolve_effective_classifications(record, taxonomy)
            q_res = current_eff.get(question.id)
            if q_res is not None and q_res.skipped:
                raise ValueError(
                    f"Question '{question.id}' is currently skipped "
                    f"(requires {q_res.skip_reason}) and cannot be overridden."
                )

        selected_set = set(selected_answers)
        self.session.execute(
            delete(ManualOverride).where(
                ManualOverride.image_id == image_id,
                ManualOverride.question_id == question.id,
            )
        )
        now = utcnow()

        if question.type == QuestionType.MULTILABEL:
            valid_ids = {opt.id for opt in question.options}
            unknown = selected_set - valid_ids
            if unknown:
                raise ValueError(
                    f"Unknown option(s) {sorted(unknown)} for question '{question.id}'."
                )
            for opt in question.options:
                self.session.add(
                    ManualOverride(
                        image_id=image_id,
                        question_id=question.id,
                        answer_id=opt.id,
                        action="set" if opt.id in selected_set else "unset",
                        updated_at=now,
                    )
                )
        elif question.type in {QuestionType.CHOICE, QuestionType.SCORE}:
            valid_ids = {opt.id for opt in question.options}
            if len(selected_set) > 1:
                raise ValueError(
                    f"Question '{question.id}' accepts at most one selected answer."
                )
            if selected_set:
                chosen = next(iter(selected_set))
                if chosen not in valid_ids:
                    raise ValueError(
                        f"Unknown option '{chosen}' for question '{question.id}'."
                    )
                self.session.add(
                    ManualOverride(
                        image_id=image_id,
                        question_id=question.id,
                        answer_id=chosen,
                        action="set",
                        updated_at=now,
                    )
                )
            else:
                # Explicitly mark every option unset so future AI runs stay cleared.
                for opt in question.options:
                    self.session.add(
                        ManualOverride(
                            image_id=image_id,
                            question_id=question.id,
                            answer_id=opt.id,
                            action="unset",
                            updated_at=now,
                        )
                    )
        else:  # BOOLEAN
            if selected_set - {"true", "false"}:
                raise ValueError(
                    f"Boolean question '{question.id}' accepts only 'true' or 'false'."
                )
            is_true = "true" in selected_set
            self.session.add(
                ManualOverride(
                    image_id=image_id,
                    question_id=question.id,
                    answer_id="true",
                    action="set" if is_true else "unset",
                    updated_at=now,
                )
            )

        record.updated_at = now
        self.session.flush()
        self.session.expire(record, ["overrides"])
        if taxonomy is not None:
            self._recompute_status_for_taxonomy(record, taxonomy)
            self.session.flush()
        return record

    def reset_overrides(
        self,
        image_id: int,
        question_id: str | None = None,
        *,
        taxonomy: TaxonomyConfig | None = None,
    ) -> ImageRecord:
        """Delete manual overrides for one question or all questions on an image."""
        record = self.get_image(image_id)
        if record is None:
            raise ValueError(f"Image {image_id} not found.")

        stmt = delete(ManualOverride).where(ManualOverride.image_id == image_id)
        if question_id is not None:
            stmt = stmt.where(ManualOverride.question_id == question_id)
        self.session.execute(stmt)
        record.updated_at = utcnow()
        self.session.flush()
        self.session.expire(record, ["overrides"])
        if taxonomy is not None:
            self._recompute_status_for_taxonomy(record, taxonomy)
            self.session.flush()
        return record

    def set_reviewed(self, image_id: int, reviewed: bool) -> ImageRecord:
        """Update the human-reviewed flag for an image."""
        record = self.get_image(image_id)
        if record is None:
            raise ValueError(f"Image {image_id} not found.")
        record.reviewed = reviewed
        record.updated_at = utcnow()
        self.session.flush()
        return record

    def select_images_for_classification(
        self,
        mode: str,
        taxonomy_hash: str,
        *,
        question_ids: Sequence[str] | None = None,
        question_hashes: Mapping[str, str] | None = None,
        taxonomy: TaxonomyConfig | None = None,
    ) -> list[int]:
        """Return ordered image IDs eligible for batch classification under ``mode``.

        When ``question_ids`` is specified, ``new_only`` selects images where at least one
        requested question is applicable (not skipped by ``when``) and missing predictions,
        and ``taxonomy_changed`` compares per-question stored hashes against
        ``question_hashes`` for applicable questions.
        """
        valid_modes = {"new_only", "failed_only", "unreviewed", "taxonomy_changed", "all"}
        if mode not in valid_modes:
            raise ValueError(f"Unsupported classification mode '{mode}'.")

        target_q_ids = list(dict.fromkeys(question_ids)) if question_ids else None
        if target_q_ids is None:
            stmt = (
                select(ImageRecord)
                .options(
                    selectinload(ImageRecord.predictions),
                    selectinload(ImageRecord.overrides),
                )
                .where(ImageRecord.status != "missing")
            )
            if mode == "new_only":
                stmt = stmt.where(ImageRecord.status == "pending")
            elif mode == "failed_only":
                stmt = stmt.where(ImageRecord.status == "failed")
            elif mode == "unreviewed":
                stmt = stmt.where(ImageRecord.reviewed.is_(False))
            stmt = stmt.order_by(ImageRecord.relative_path.asc())
            records = self.session.scalars(stmt).all()
            if mode != "taxonomy_changed":
                return [row.id for row in records]

            selected: list[int] = []
            for row in records:
                if row.status == "pending" or row.taxonomy_hash is None:
                    selected.append(row.id)
                    continue
                if row.taxonomy_hash != taxonomy_hash:
                    selected.append(row.id)
                    continue
                if question_hashes:
                    effective = (
                        resolve_effective_classifications(row, taxonomy)
                        if taxonomy is not None
                        else None
                    )
                    preds_by_q: dict[str, set[str]] = {}
                    for pred in row.predictions:
                        preds_by_q.setdefault(pred.question_id, set()).add(pred.taxonomy_hash)
                    for q_id, q_hash in question_hashes.items():
                        if effective is not None and effective[q_id].skipped:
                            continue
                        stored_hashes = preds_by_q.get(q_id)
                        if not stored_hashes or not (
                            stored_hashes.issubset({q_hash, taxonomy_hash})
                        ):
                            selected.append(row.id)
                            break
            return selected

        # Question-subset selection
        stmt = (
            select(ImageRecord)
            .options(
                selectinload(ImageRecord.predictions),
                selectinload(ImageRecord.overrides),
            )
            .where(ImageRecord.status != "missing")
        )
        if mode == "failed_only":
            stmt = stmt.where(ImageRecord.status == "failed")
        elif mode == "unreviewed":
            stmt = stmt.where(ImageRecord.reviewed.is_(False))
        stmt = stmt.order_by(ImageRecord.relative_path.asc())
        records = self.session.scalars(stmt).all()

        if mode in {"failed_only", "unreviewed", "all"}:
            return [row.id for row in records]

        selected = []
        for row in records:
            effective = (
                resolve_effective_classifications(row, taxonomy) if taxonomy is not None else None
            )
            preds_by_q = {}
            for pred in row.predictions:
                preds_by_q.setdefault(pred.question_id, set()).add(pred.taxonomy_hash)
            if mode == "new_only":
                if any(
                    (effective is None or not effective[q_id].skipped) and q_id not in preds_by_q
                    for q_id in target_q_ids
                ):
                    selected.append(row.id)
            else:  # taxonomy_changed
                needs_update = False
                for q_id in target_q_ids:
                    if effective is not None and effective[q_id].skipped:
                        continue
                    stored_hashes = preds_by_q.get(q_id)
                    if not stored_hashes:
                        needs_update = True
                        break
                    expected_hash = (
                        question_hashes.get(q_id, taxonomy_hash)
                        if question_hashes
                        else taxonomy_hash
                    )
                    if stored_hashes != {expected_hash}:
                        needs_update = True
                        break
                if needs_update:
                    selected.append(row.id)
        return selected

    def list_images(
        self,
        filters: ImageFilterParams,
        taxonomy: TaxonomyConfig,
    ) -> ImageListResult:
        """Filter, paginate, and merge effective classifications for gallery browsing."""
        stmt = select(ImageRecord).options(
            selectinload(ImageRecord.predictions),
            selectinload(ImageRecord.overrides),
        )
        if not filters.include_missing and filters.status != "missing":
            stmt = stmt.where(ImageRecord.status != "missing")
        if filters.status and filters.status != "all":
            stmt = stmt.where(ImageRecord.status == filters.status)
        if filters.reviewed is not None:
            stmt = stmt.where(ImageRecord.reviewed.is_(filters.reviewed))
        if filters.search:
            pattern = f"%{filters.search.strip()}%"
            stmt = stmt.where(
                ImageRecord.filename.ilike(pattern) | ImageRecord.relative_path.ilike(pattern)
            )
        stmt = stmt.order_by(ImageRecord.relative_path.asc())

        matched: list[tuple[ImageRecord, dict[str, EffectiveQuestionResult]]] = []
        for record in self.session.scalars(stmt).all():
            effective = resolve_effective_classifications(record, taxonomy)
            if not _question_matches_filter(effective, filters.question_id, filters.answer_id):
                continue
            if not _confidence_matches_filter(
                effective, filters.question_id, filters.min_confidence, filters.max_confidence
            ):
                continue
            matched.append((record, effective))

        total = len(matched)
        page = max(1, filters.page)
        page_size = max(1, min(filters.page_size, 200))
        start = (page - 1) * page_size
        end = start + page_size
        return ImageListResult(
            items=matched[start:end],
            total=total,
            page=page,
            page_size=page_size,
            matching_ids=[item[0].id for item in matched],
        )

    def get_stats(self, taxonomy: TaxonomyConfig) -> dict[str, Any]:
        """Compute library status counts and per-question effective answer distributions."""
        stmt = select(ImageRecord).options(
            selectinload(ImageRecord.predictions),
            selectinload(ImageRecord.overrides),
        )
        records = self.session.scalars(stmt).all()
        status_counts: Counter[str] = Counter()
        reviewed_count = 0
        answer_counts: dict[str, Counter[str]] = {q.id: Counter() for q in taxonomy.questions}
        missing_counts: dict[str, int] = {q.id: 0 for q in taxonomy.questions}
        skipped_counts: dict[str, int] = {q.id: 0 for q in taxonomy.questions}

        for record in records:
            status_counts[record.status] += 1
            if record.status == "missing":
                continue
            if record.reviewed:
                reviewed_count += 1
            present_qs = {pred.question_id for pred in record.predictions}
            effective = resolve_effective_classifications(record, taxonomy)
            for q in taxonomy.questions:
                res = effective[q.id]
                if res.skipped:
                    skipped_counts[q.id] += 1
                elif q.id not in present_qs:
                    missing_counts[q.id] += 1
            for q_id, res in effective.items():
                for ans_id in res.effective_answers:
                    answer_counts.setdefault(q_id, Counter())[ans_id] += 1

        active_total = sum(v for k, v in status_counts.items() if k != "missing")
        return {
            "total": active_total,
            "pending": status_counts.get("pending", 0),
            "classified": status_counts.get("classified", 0),
            "failed": status_counts.get("failed", 0),
            "missing": status_counts.get("missing", 0),
            "reviewed": reviewed_count,
            "question_counts": {q_id: dict(counter) for q_id, counter in answer_counts.items()},
            "question_missing_counts": missing_counts,
            "question_skipped_counts": skipped_counts,
        }

    def list_all_for_export(
        self,
        taxonomy: TaxonomyConfig,
    ) -> list[tuple[ImageRecord, dict[str, EffectiveQuestionResult]]]:
        """Return all non-missing images with resolved classifications for export/sync."""
        stmt = (
            select(ImageRecord)
            .options(selectinload(ImageRecord.predictions), selectinload(ImageRecord.overrides))
            .where(ImageRecord.status != "missing")
            .order_by(ImageRecord.relative_path.asc())
        )
        return [
            (record, resolve_effective_classifications(record, taxonomy))
            for record in self.session.scalars(stmt).all()
        ]
