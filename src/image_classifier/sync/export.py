"""JSON and CSV exporters for resolved multi-question classifications."""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Iterable
from dataclasses import asdict

from image_classifier.db.models import ImageRecord
from image_classifier.db.repository import EffectiveQuestionResult
from image_classifier.sync.base import ExportRecord
from image_classifier.taxonomy import TaxonomyConfig


def build_export_record(
    image: ImageRecord,
    effective: dict[str, EffectiveQuestionResult],
) -> ExportRecord:
    """Build an ``ExportRecord`` from an ORM image and its resolved classifications."""
    effective_dict = {
        q_id: {
            "question_type": res.question_type,
            "answers": res.effective_answers,
            "ai_answers": res.ai_answers,
            "has_override": res.has_override,
            "confidence": res.confidence,
            "skipped": res.skipped,
            "skip_reason": res.skip_reason,
        }
        for q_id, res in effective.items()
    }
    ai_preds = [
        {
            "question_id": pred.question_id,
            "question_type": pred.question_type,
            "answer_id": pred.answer_id,
            "probability": pred.probability,
            "confidence": pred.confidence,
            "is_predicted": pred.is_predicted,
        }
        for pred in image.predictions
    ]
    overrides = [
        {
            "question_id": ovr.question_id,
            "answer_id": ovr.answer_id,
            "action": ovr.action,
        }
        for ovr in image.overrides
    ]
    return ExportRecord(
        id=image.id,
        source=image.source,
        external_id=image.external_id,
        relative_path=image.relative_path,
        filename=image.filename,
        sha256=image.sha256,
        sha1=image.sha1,
        width=image.width,
        height=image.height,
        mime_type=image.mime_type,
        status=image.status,
        reviewed=image.reviewed,
        model_name=image.model_name,
        taxonomy_hash=image.taxonomy_hash,
        effective=effective_dict,
        ai_predictions=ai_preds,
        manual_overrides=overrides,
    )


def export_to_json(records: Iterable[ExportRecord], taxonomy: TaxonomyConfig) -> str:
    """Serialize export records with taxonomy metadata into formatted JSON."""
    payload = {
        "taxonomy": {
            "name": taxonomy.name,
            "version": taxonomy.version,
            "content_hash": taxonomy.content_hash,
        },
        "images": [asdict(record) for record in records],
    }
    return json.dumps(payload, indent=2)


def export_to_csv(records: Iterable[ExportRecord], taxonomy: TaxonomyConfig) -> str:
    """Serialize export records into flat CSV with one column per taxonomy question."""
    base_cols = [
        "id",
        "source",
        "external_id",
        "relative_path",
        "filename",
        "sha256",
        "sha1",
        "width",
        "height",
        "status",
        "reviewed",
        "model_name",
    ]
    question_cols: list[str] = []
    for question in taxonomy.questions:
        question_cols.append(f"q:{question.id}")
        question_cols.append(f"q:{question.id}:overridden")
        question_cols.append(f"q:{question.id}:skipped")

    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=base_cols + question_cols)
    writer.writeheader()

    for record in records:
        row: dict[str, str | int | bool | None] = {
            "id": record.id,
            "source": record.source,
            "external_id": record.external_id or "",
            "relative_path": record.relative_path,
            "filename": record.filename,
            "sha256": record.sha256,
            "sha1": record.sha1,
            "width": record.width,
            "height": record.height,
            "status": record.status,
            "reviewed": record.reviewed,
            "model_name": record.model_name or "",
        }
        for question in taxonomy.questions:
            eff = record.effective.get(question.id)
            row[f"q:{question.id}"] = ";".join(eff["answers"]) if eff else ""
            row[f"q:{question.id}:overridden"] = bool(eff["has_override"]) if eff else False
            row[f"q:{question.id}:skipped"] = bool(eff.get("skipped", False)) if eff else False
        writer.writerow(row)

    return buffer.getvalue()
