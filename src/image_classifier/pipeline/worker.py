"""Single-worker background job runner with pause, resume, cancel, and ETA tracking."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import desc, select
from sqlalchemy.orm import Session, sessionmaker

from image_classifier.db.models import ClassificationJob, utcnow
from image_classifier.pipeline.service import PipelineService


def _ensure_utc(dt: datetime | None) -> datetime | None:
    """Attach UTC timezone to naive SQLite timestamps when reading them back."""
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt


def _append_job_error(raw_summary: str | None, message: str) -> str:
    """Append a job-level error message to a serialized JSON error summary."""
    errors: list[dict[str, str]] = []
    if raw_summary:
        try:
            parsed = json.loads(raw_summary)
            if isinstance(parsed, list):
                errors = parsed
        except json.JSONDecodeError:
            errors = [{"path": "", "error": raw_summary}]
    errors.append({"path": "", "error": message})
    return json.dumps(errors[:50])


class JobManager:
    """Manages one background scan or classification job with live DB-backed progress."""

    def __init__(
        self,
        session_factory: sessionmaker[Session],
        pipeline: PipelineService,
    ) -> None:
        """Create a job manager bound to the shared DB session factory and pipeline service."""
        self.session_factory = session_factory
        self.pipeline = pipeline
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._active_job_id: int | None = None
        self._pause_event = threading.Event()
        self._pause_event.set()  # Set means running; cleared means paused.
        self._cancel_event = threading.Event()
        self._job_start_monotonic: float | None = None
        self._job_questions: dict[int, list[str] | None] = {}
        self._cleanup_orphaned_jobs()

    def _cleanup_orphaned_jobs(self) -> int:
        """Mark leftover non-terminal job rows from prior crashes or restarts as cancelled."""
        stale_statuses = ("running", "paused", "cancelling")
        with self.session_factory() as session:
            rows = session.scalars(
                select(ClassificationJob).where(ClassificationJob.status.in_(stale_statuses))
            ).all()
            if not rows:
                return 0
            for job in rows:
                job.status = "cancelled"
                job.finished_at = job.finished_at or utcnow()
                job.current_item = None
                job.error_summary = _append_job_error(
                    job.error_summary, "Interrupted by server restart."
                )
            session.commit()
            return len(rows)

    def _serialize_job(self, job: ClassificationJob) -> dict[str, Any]:
        """Convert a ``ClassificationJob`` ORM object into an API-ready dictionary."""
        done = job.processed_items + job.skipped_items + job.failed_items
        started = _ensure_utc(job.started_at)
        finished = _ensure_utc(job.finished_at)
        elapsed: float | None = None
        items_per_second: float | None = None
        eta_seconds: float | None = None

        if started is not None:
            end_ref = finished or utcnow()
            elapsed = max(0.0, (end_ref - started).total_seconds())
            if elapsed > 0.25 and done > 0:
                items_per_second = round(done / elapsed, 2)
                if job.status in {"running", "paused"} and job.total_items > done:
                    remaining = job.total_items - done
                    eta_seconds = round(remaining / (done / elapsed), 1)

        errors: list[dict[str, str]] = []
        if job.error_summary:
            try:
                parsed = json.loads(job.error_summary)
                if isinstance(parsed, list):
                    errors = parsed
            except json.JSONDecodeError:
                errors = [{"path": "", "error": job.error_summary}]

        return {
            "id": job.id,
            "job_type": job.job_type,
            "mode": job.mode,
            "question_ids": self._job_questions.get(job.id),
            "status": job.status,
            "total_items": job.total_items,
            "processed_items": job.processed_items,
            "skipped_items": job.skipped_items,
            "failed_items": job.failed_items,
            "current_item": job.current_item,
            "errors": errors,
            "elapsed_seconds": round(elapsed, 1) if elapsed is not None else None,
            "items_per_second": items_per_second,
            "eta_seconds": eta_seconds,
            "started_at": started.isoformat() if started else None,
            "finished_at": finished.isoformat() if finished else None,
            "created_at": _ensure_utc(job.created_at).isoformat() if job.created_at else None,
        }

    def is_running(self) -> bool:
        """Return True if a background job thread is currently active."""
        with self._lock:
            return self._thread is not None and self._thread.is_alive()

    def get_active_job(self) -> dict[str, Any] | None:
        """Return the currently running or paused job snapshot, if any."""
        with self._lock:
            job_id = self._active_job_id
            alive = self._thread is not None and self._thread.is_alive()
        if not alive or job_id is None:
            return None
        return self.get_job(job_id)

    def get_job(self, job_id: int) -> dict[str, Any] | None:
        """Fetch a serialized job record by ID."""
        with self.session_factory() as session:
            job = session.get(ClassificationJob, job_id)
            return self._serialize_job(job) if job else None

    def list_jobs(self, limit: int = 25) -> list[dict[str, Any]]:
        """List recent jobs ordered newest first."""
        with self.session_factory() as session:
            rows = session.scalars(
                select(ClassificationJob).order_by(desc(ClassificationJob.id)).limit(limit)
            ).all()
            return [self._serialize_job(row) for row in rows]

    def start_scan(self) -> dict[str, Any]:
        """Start a background image-directory scan job."""
        return self._start_job("scan", mode=None)

    def start_classify(
        self,
        mode: str = "new_only",
        *,
        question_ids: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Start a background batch classification job for the requested mode and questions."""
        valid_modes = {"new_only", "failed_only", "unreviewed", "taxonomy_changed", "all"}
        if mode not in valid_modes:
            raise ValueError(f"Mode must be one of {sorted(valid_modes)}.")
        normalized_q_ids: list[str] | None = None
        if question_ids:
            sub = self.pipeline.taxonomy_provider().subset(question_ids)
            normalized_q_ids = [q.id for q in sub.questions]
        return self._start_job("classify", mode=mode, question_ids=normalized_q_ids)

    def _start_job(
        self,
        job_type: str,
        mode: str | None,
        *,
        question_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        """Create a job row and launch its worker thread if no other job is active."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                raise RuntimeError("Another job is already running.")

            with self.session_factory() as session:
                job = ClassificationJob(
                    job_type=job_type,
                    mode=mode,
                    status="running",
                    started_at=utcnow(),
                )
                session.add(job)
                session.commit()
                session.refresh(job)
                job_id = job.id
                self._job_questions[job_id] = question_ids
                snapshot = self._serialize_job(job)

            self._pause_event.set()
            self._cancel_event.clear()
            self._active_job_id = job_id
            self._job_start_monotonic = time.monotonic()
            self._thread = threading.Thread(
                target=self._run_job,
                args=(job_id, job_type, mode, question_ids),
                name=f"classifier-{job_type}-{job_id}",
                daemon=True,
            )
            self._thread.start()
            return snapshot

    def _update_progress(
        self,
        job_id: int,
        current_item: str,
        total: int,
        processed: int,
        skipped: int,
        failed: int,
    ) -> None:
        """Persist incremental job counters after each item finishes."""
        with self.session_factory() as session:
            job = session.get(ClassificationJob, job_id)
            if job is None:
                return
            job.current_item = current_item
            job.total_items = total
            job.processed_items = processed
            job.skipped_items = skipped
            job.failed_items = failed
            session.commit()

    def _wait_if_paused(self) -> None:
        """Block cleanly while paused without spinning CPU, waking promptly on cancel."""
        while not self._pause_event.is_set() and not self._cancel_event.is_set():
            self._pause_event.wait(timeout=0.2)

    def _run_job(
        self,
        job_id: int,
        job_type: str,
        mode: str | None,
        question_ids: list[str] | None = None,
    ) -> None:
        """Execute a scan or classify job inside the worker thread."""
        final_status = "completed"
        errors: list[dict[str, str]] = []
        total = processed = skipped = failed = 0

        def progress(item: str, t: int, p: int, s: int, f: int) -> None:
            self._update_progress(job_id, item, t, p, s, f)

        try:
            if job_type == "scan":
                summary = self.pipeline.scan_images(
                    progress_cb=progress,
                    should_cancel=self._cancel_event.is_set,
                    wait_if_paused=self._wait_if_paused,
                )
                total = summary.total_found
                processed = summary.created + summary.updated + summary.moved + summary.unchanged
                failed = summary.failed
                errors = summary.errors
            else:
                summary = self.pipeline.classify_batch(
                    mode or "new_only",
                    question_ids=question_ids,
                    progress_cb=progress,
                    should_cancel=self._cancel_event.is_set,
                    wait_if_paused=self._wait_if_paused,
                )
                total = summary.total_selected
                processed = summary.processed
                skipped = summary.skipped
                failed = summary.failed
                errors = summary.errors

            if self._cancel_event.is_set():
                final_status = "cancelled"
        except Exception as exc:  # noqa: BLE001 - persist fatal job error for UI inspection
            final_status = "failed"
            errors.append({"path": "", "error": str(exc)})
        finally:
            with self.session_factory() as session:
                job = session.get(ClassificationJob, job_id)
                if job is not None:
                    job.status = final_status
                    job.total_items = total
                    job.processed_items = processed
                    job.skipped_items = skipped
                    job.failed_items = failed
                    job.current_item = None
                    job.error_summary = json.dumps(errors[:50]) if errors else None
                    job.finished_at = utcnow()
                    session.commit()
            with self._lock:
                self._active_job_id = None
                self._pause_event.set()
                self._cancel_event.clear()

    def pause(self, job_id: int) -> dict[str, Any]:
        """Pause the currently active job between items."""
        with self._lock:
            if self._active_job_id != job_id:
                raise RuntimeError(f"Job {job_id} is not the active job.")
            self._pause_event.clear()
        with self.session_factory() as session:
            job = session.get(ClassificationJob, job_id)
            if job is None:
                raise ValueError(f"Job {job_id} not found.")
            job.status = "paused"
            session.commit()
            return self._serialize_job(job)

    def resume(self, job_id: int) -> dict[str, Any]:
        """Resume a paused job."""
        with self._lock:
            if self._active_job_id != job_id:
                raise RuntimeError(f"Job {job_id} is not the active job.")
            self._pause_event.set()
        with self.session_factory() as session:
            job = session.get(ClassificationJob, job_id)
            if job is None:
                raise ValueError(f"Job {job_id} not found.")
            job.status = "running"
            session.commit()
            return self._serialize_job(job)

    def cancel(self, job_id: int) -> dict[str, Any]:
        """Signal the active job to stop cleanly, or dismiss an orphaned non-terminal job."""
        with self._lock:
            is_active = (
                self._active_job_id == job_id
                and self._thread is not None
                and self._thread.is_alive()
            )
            if is_active:
                self._cancel_event.set()
                self._pause_event.set()
        with self.session_factory() as session:
            job = session.get(ClassificationJob, job_id)
            if job is None:
                raise ValueError(f"Job {job_id} not found.")
            if is_active:
                job.status = "cancelling"
                session.commit()
                return self._serialize_job(job)
            if job.status in {"running", "paused", "cancelling"}:
                job.status = "cancelled"
                job.finished_at = job.finished_at or utcnow()
                job.current_item = None
                job.error_summary = _append_job_error(job.error_summary, "Cancelled stale job.")
                session.commit()
                return self._serialize_job(job)
            raise RuntimeError(f"Job {job_id} is not active (status: {job.status}).")

    def wait_for_idle(self, timeout: float = 10.0) -> None:
        """Wait for any active background job thread to finish (useful in tests/shutdown)."""
        with self._lock:
            thread = self._thread
        if thread is not None:
            thread.join(timeout=timeout)
