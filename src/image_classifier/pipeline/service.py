"""Core image scanning and Clef-Flash classification orchestration service."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from sqlalchemy.orm import Session, sessionmaker

from image_classifier.backends.base import AnswerPrediction, ClassifierBackend
from image_classifier.db.repository import ImageRepository, resolve_effective_from_maps
from image_classifier.media.processor import (
    compute_hashes,
    encode_for_inference,
    ensure_thumbnail,
    inspect_image,
)
from image_classifier.sources.base import ImageSource
from image_classifier.taxonomy import TaxonomyConfig


class ImageNotFoundError(LookupError):
    """Raised when an image ID does not exist in the active dataset database."""


@dataclass
class ScanSummary:
    """Counters returned after a filesystem scan finishes."""

    total_found: int = 0
    created: int = 0
    updated: int = 0
    moved: int = 0
    unchanged: int = 0
    missing_marked: int = 0
    failed: int = 0
    errors: list[dict[str, str]] = field(default_factory=list)


@dataclass
class ClassifySummary:
    """Counters returned after a batch classification run finishes."""

    total_selected: int = 0
    processed: int = 0
    skipped: int = 0
    failed: int = 0
    errors: list[dict[str, str]] = field(default_factory=list)


ProgressCallback = Callable[[str, int, int, int, int], None]


@dataclass(frozen=True)
class _PredSnapshot:
    """Detached in-memory snapshot of one AI prediction for wave evaluation."""

    is_predicted: bool
    probability: float
    confidence: float | None


@dataclass(frozen=True)
class _OverrideSnapshot:
    """Detached in-memory snapshot of one manual override for wave evaluation."""

    action: str


class PipelineService:
    """Coordinates scanning, media preparation, database persistence, and inference."""

    def __init__(
        self,
        *,
        session_factory: sessionmaker[Session],
        source: ImageSource,
        backend: ClassifierBackend,
        taxonomy_provider: Callable[[], TaxonomyConfig],
        thumbnail_dir: Path,
        thumbnail_size: int = 384,
        max_inference_dim: int = 1024,
    ) -> None:
        """Bind storage, model backend, and dynamic taxonomy provider to the service."""
        self.session_factory = session_factory
        self.source = source
        self.backend = backend
        self.taxonomy_provider = taxonomy_provider
        self.thumbnail_dir = thumbnail_dir
        self.thumbnail_size = thumbnail_size
        self.max_inference_dim = max_inference_dim

    def scan_images(
        self,
        *,
        progress_cb: ProgressCallback | None = None,
        should_cancel: Callable[[], bool] | None = None,
        wait_if_paused: Callable[[], None] | None = None,
    ) -> ScanSummary:
        """Recursively scan the image source, hash files, generate thumbnails, and sync DB."""
        assets = list(self.source.iter_assets())
        present_paths = {asset.relative_path for asset in assets}
        seen_ids: set[int] = set()
        summary = ScanSummary(total_found=len(assets))

        with self.session_factory() as session:
            initial_missing = ImageRepository(session).mark_missing_paths_not_in(
                present_paths, source=self.source.source_name
            )
            session.commit()

        for asset in assets:
            if wait_if_paused:
                wait_if_paused()
            if should_cancel and should_cancel():
                break
            try:
                sha256, sha1 = compute_hashes(asset.local_path)
                meta = inspect_image(asset.local_path)
                ensure_thumbnail(
                    asset.local_path,
                    sha256,
                    self.thumbnail_dir,
                    size=self.thumbnail_size,
                )
                with self.session_factory() as session:
                    repo = ImageRepository(session)
                    record, action = repo.upsert_scanned_asset(
                        source=asset.source,
                        external_id=asset.external_id,
                        relative_path=asset.relative_path,
                        filename=asset.filename,
                        file_size=meta.file_size,
                        mime_type=meta.mime_type,
                        width=meta.width,
                        height=meta.height,
                        sha256=sha256,
                        sha1=sha1,
                        present_paths=present_paths,
                    )
                    session.commit()
                    seen_ids.add(record.id)

                if action == "created":
                    summary.created += 1
                elif action == "updated":
                    summary.updated += 1
                elif action == "moved":
                    summary.moved += 1
                else:
                    summary.unchanged += 1
            except Exception as exc:  # noqa: BLE001 - capture per-file scan errors
                summary.failed += 1
                summary.errors.append({"path": asset.relative_path, "error": str(exc)})

            if progress_cb:
                done = summary.created + summary.updated + summary.moved + summary.unchanged
                progress_cb(
                    asset.relative_path,
                    summary.total_found,
                    done,
                    0,
                    summary.failed,
                )

        if not (should_cancel and should_cancel()):
            with self.session_factory() as session:
                repo = ImageRepository(session)
                final_missing = repo.mark_missing_except(
                    seen_ids, source=self.source.source_name
                )
                session.commit()
            summary.missing_marked = max(0, initial_missing - summary.moved) + final_missing

        return summary

    def classify_single_image(
        self,
        image_id: int,
        *,
        question_ids: Sequence[str] | None = None,
    ) -> bool:
        """Run Clef-Flash on one image in topological DAG waves for all or selected questions.

        Manual overrides and review status are always preserved; when ``question_ids`` is
        specified, predictions for unselected questions are left untouched except that
        missing prerequisite ancestors are automatically evaluated first.

        Returns ``True`` if at least one inference wave ran, or ``False`` if every
        targeted question was skipped because its ``when`` condition was unmet.
        """
        taxonomy = self.taxonomy_provider()
        if question_ids is not None:
            taxonomy.subset(question_ids)  # Validates requested IDs early.
        all_q_ids = [q.id for q in taxonomy.questions]
        q_hashes = taxonomy.question_hashes()

        with self.session_factory() as session:
            repo = ImageRepository(session)
            record = repo.get_image(image_id)
            if record is None:
                raise ImageNotFoundError(f"Image {image_id} not found.")
            rel_path = record.relative_path
            preds_map: dict[str, dict[str, _PredSnapshot]] = {}
            for pred in record.predictions:
                preds_map.setdefault(pred.question_id, {})[pred.answer_id] = _PredSnapshot(
                    is_predicted=bool(pred.is_predicted),
                    probability=float(pred.probability),
                    confidence=pred.confidence,
                )
            overrides_map: dict[str, dict[str, _OverrideSnapshot]] = {}
            for ovr in record.overrides:
                overrides_map.setdefault(ovr.question_id, {})[ovr.answer_id] = _OverrideSnapshot(
                    action=ovr.action
                )

        try:
            image_path = self.source.resolve_path(rel_path)
            if not image_path.exists():
                raise FileNotFoundError(f"Image file not found: {rel_path}")

            if question_ids is None:
                run_scope = set(all_q_ids)
            else:
                explicit_targets = set(question_ids)
                initial_eff = resolve_effective_from_maps(preds_map, overrides_map, taxonomy)
                missing_ancestors = {
                    anc_id
                    for anc_id in taxonomy.required_ancestors(explicit_targets)
                    if anc_id not in preds_map
                    and anc_id not in overrides_map
                    and not initial_eff[anc_id].skipped
                }
                run_scope = explicit_targets | missing_ancestors

            image_b64: str | None = None
            new_predictions: list[AnswerPrediction] = []
            executed_q_ids: list[str] = []
            skipped_q_ids: list[str] = []

            for wave in taxonomy.execution_waves():
                wave_candidates = [q for q in wave if q.id in run_scope]
                if not wave_candidates:
                    continue

                current_eff = resolve_effective_from_maps(preds_map, overrides_map, taxonomy)
                resolved_answers = {
                    q_id: res.effective_answers for q_id, res in current_eff.items()
                }

                to_run = [
                    q
                    for q in wave_candidates
                    if q.when is None or q.when.evaluate(resolved_answers)
                ]
                to_skip = [
                    q
                    for q in wave_candidates
                    if q.when is not None and not q.when.evaluate(resolved_answers)
                ]

                for q in to_skip:
                    skipped_q_ids.append(q.id)
                    preds_map.pop(q.id, None)

                if to_run:
                    if image_b64 is None:
                        image_b64 = encode_for_inference(image_path, max_dim=self.max_inference_dim)
                    run_ids = [q.id for q in to_run]
                    wave_preds = self.backend.classify_image(
                        image_b64,
                        taxonomy.subset(run_ids),
                    )
                    new_predictions.extend(wave_preds)
                    for q_id in run_ids:
                        preds_map[q_id] = {}
                    for pred in wave_preds:
                        preds_map.setdefault(pred.question_id, {})[pred.answer_id] = _PredSnapshot(
                            is_predicted=bool(pred.is_predicted),
                            probability=float(pred.probability),
                            confidence=pred.confidence,
                        )
                    executed_q_ids.extend(run_ids)

            with self.session_factory() as session:
                repo = ImageRepository(session)
                repo.replace_ai_predictions(
                    image_id,
                    [pred.to_dict() for pred in new_predictions],
                    model_name=self.backend.model_name,
                    taxonomy_hash=taxonomy.content_hash,
                    question_ids=None if question_ids is None else executed_q_ids,
                    all_taxonomy_question_ids=all_q_ids,
                    question_hashes=q_hashes,
                    taxonomy=taxonomy,
                    clear_question_ids=skipped_q_ids,
                )
                session.commit()
            return bool(executed_q_ids)
        except Exception as exc:
            with self.session_factory() as session:
                repo = ImageRepository(session)
                repo.mark_image_failed(image_id, str(exc))
                session.commit()
            raise

    def classify_batch(
        self,
        mode: str = "new_only",
        *,
        question_ids: Sequence[str] | None = None,
        progress_cb: ProgressCallback | None = None,
        should_cancel: Callable[[], bool] | None = None,
        wait_if_paused: Callable[[], None] | None = None,
    ) -> ClassifySummary:
        """Classify all images matching ``mode`` against all or selected YAML questions."""
        taxonomy = self.taxonomy_provider()
        sub_taxonomy = taxonomy.subset(question_ids)
        target_q_ids = [q.id for q in sub_taxonomy.questions] if question_ids else None
        q_hashes = taxonomy.question_hashes()

        with self.session_factory() as session:
            repo = ImageRepository(session)
            image_ids = repo.select_images_for_classification(
                mode,
                taxonomy.content_hash,
                question_ids=target_q_ids,
                question_hashes=q_hashes,
                taxonomy=taxonomy,
            )

        summary = ClassifySummary(total_selected=len(image_ids))
        for image_id in image_ids:
            if wait_if_paused:
                wait_if_paused()
            if should_cancel and should_cancel():
                break

            with self.session_factory() as session:
                repo = ImageRepository(session)
                record = repo.get_image(image_id)
                rel_path = record.relative_path if record else f"id:{image_id}"
            if record is None:
                summary.skipped += 1
                continue

            try:
                ran = self.classify_single_image(image_id, question_ids=target_q_ids)
                if ran:
                    summary.processed += 1
                else:
                    summary.skipped += 1
            except Exception as exc:  # noqa: BLE001 - continue processing remaining images
                summary.failed += 1
                summary.errors.append({"path": rel_path, "error": str(exc)})

            if progress_cb:
                progress_cb(
                    rel_path,
                    summary.total_selected,
                    summary.processed,
                    summary.skipped,
                    summary.failed,
                )

        return summary
