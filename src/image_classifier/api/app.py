"""FastAPI application factory exposing API endpoints and serving the React SPA."""

from __future__ import annotations

import json
import os
import threading
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path, PurePosixPath
from typing import Any

from fastapi import APIRouter, FastAPI, HTTPException, Query, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import Engine

from image_classifier import __version__
from image_classifier.api.schemas import (
    ClassifyJobRequest,
    FolderSelectRequest,
    OverridesUpdateRequest,
    ReclassifyImageRequest,
    ReviewUpdateRequest,
    XmpExportRequest,
)
from image_classifier.backends.base import ClassifierBackend
from image_classifier.backends.ollama_clef import OllamaClefFlashBackend
from image_classifier.config import Settings, derive_dataset_id
from image_classifier.db.models import ImageRecord
from image_classifier.db.repository import (
    EffectiveQuestionResult,
    ImageFilterParams,
    ImageRepository,
    resolve_effective_classifications,
)
from image_classifier.db.session import (
    create_db_engine,
    create_session_factory,
    init_db,
)
from image_classifier.media.processor import SUPPORTED_EXTENSIONS, ensure_thumbnail
from image_classifier.pipeline.service import ImageNotFoundError, PipelineService
from image_classifier.pipeline.worker import JobManager
from image_classifier.sources.base import ImageSource
from image_classifier.sources.local import LocalFilesystemSource
from image_classifier.sync.export import build_export_record, export_to_csv, export_to_json
from image_classifier.sync.xmp import (
    XmpExportOptions,
    export_to_xmp_zip,
    normalize_tag_prefix,
    write_xmp_sidecars,
)
from image_classifier.taxonomy import TaxonomyConfig, load_taxonomy
from image_classifier.taxonomy_diagram import DiagramDirection, render_taxonomy_mermaid


def _normalize_subpath(raw: str) -> str:
    """Validate and normalize a relative POSIX folder path inside ``IMAGES_DIR``."""
    cleaned = raw.strip()
    if "\\" in cleaned or "\x00" in cleaned:
        raise ValueError("Invalid folder path.")
    cleaned = cleaned.strip("/")
    if not cleaned or cleaned == ".":
        return ""
    parts: list[str] = []
    for part in PurePosixPath(cleaned).parts:
        if part in {"", "."}:
            continue
        if part == "..":
            raise ValueError("Folder path cannot escape IMAGES_DIR.")
        parts.append(part)
    return "/".join(parts)


def _join_source_label(root_label: str, subpath: str) -> str:
    """Join the display/host root path and a normalized relative POSIX subpath."""
    base = root_label.replace("\\", "/").rstrip("/") or "/"
    if not subpath:
        return base
    return f"/{subpath}" if base == "/" else f"{base}/{subpath}"


def _inspect_directory_fast(dir_path: Path) -> tuple[int, list[Path]]:
    """Count direct supported images and list non-hidden child directories (single level)."""
    direct_images = 0
    child_dirs: list[Path] = []
    try:
        with os.scandir(dir_path) as it:
            for entry in it:
                if entry.name.startswith("."):
                    continue
                if entry.is_dir(follow_symlinks=True):
                    child_dirs.append(Path(entry.path))
                elif entry.is_file(follow_symlinks=True):
                    suffix = Path(entry.name).suffix.lower()
                    if suffix in SUPPORTED_EXTENSIONS:
                        direct_images += 1
    except OSError:
        return 0, []
    child_dirs.sort(key=lambda p: p.name.lower())
    return direct_images, child_dirs


def _resolve_folder_target(root_dir: Path, subpath: str) -> Path:
    """Resolve a normalized ``subpath`` safely inside ``root_dir``."""
    target = (root_dir / subpath).resolve() if subpath else root_dir.resolve()
    if not target.is_relative_to(root_dir.resolve()):
        raise ValueError(f"Folder '{subpath}' escapes IMAGES_DIR.")
    if not target.is_dir():
        raise FileNotFoundError(f"Folder '{subpath or '/'}' does not exist.")
    return target


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write a JSON metadata file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp_path.replace(path)


class AppState:
    """Thread-safe container holding runtime services, active folder dataset, and YAML schema."""

    def __init__(
        self,
        *,
        settings: Settings,
        taxonomy: TaxonomyConfig,
        engine: Engine,
        session_factory: Any,
        source: ImageSource,
        backend: ClassifierBackend,
        root_images_dir: Path,
        root_host_label: str,
        active_subpath: str = "",
        active_source_dir: str | None = None,
        active_dataset_id: str | None = None,
        active_database_url: str | None = None,
        custom_source_injected: bool = False,
    ) -> None:
        """Initialize services, active dataset tracking, and background job worker."""
        self.settings = settings
        self._state_lock = threading.RLock()
        self._taxonomy_lock = threading.RLock()
        self._taxonomy = taxonomy
        self._taxonomy_mtime_ns: int | None = self._read_taxonomy_mtime()
        self.engine = engine
        self.session_factory = session_factory
        self.source = source
        self.backend = backend
        self.root_images_dir = root_images_dir.resolve()
        self.root_host_label = root_host_label.replace("\\", "/").rstrip("/") or "/"
        self.custom_source_injected = custom_source_injected
        self.active_subpath = active_subpath
        self.active_source_dir = active_source_dir or _join_source_label(
            self.root_host_label, active_subpath
        )
        self.active_dataset_id = active_dataset_id or settings.resolved_dataset_id
        self.active_database_url = active_database_url or settings.resolved_database_url
        self.pipeline = PipelineService(
            session_factory=session_factory,
            source=source,
            backend=backend,
            taxonomy_provider=self.get_taxonomy,
            thumbnail_dir=settings.thumbnail_dir,
            thumbnail_size=settings.thumbnail_size,
            max_inference_dim=settings.max_inference_dim,
        )
        self.jobs = JobManager(session_factory, self.pipeline)

    def _read_taxonomy_mtime(self) -> int | None:
        """Read the current modification timestamp (ns) of the mounted YAML taxonomy file."""
        try:
            return self.settings.taxonomy_path.stat().st_mtime_ns
        except OSError:
            return None

    def get_taxonomy(self) -> TaxonomyConfig:
        """Return the active taxonomy, auto-reloading from disk when its mtime changes."""
        with self._taxonomy_lock:
            current_mtime = self._read_taxonomy_mtime()
            if current_mtime is not None and current_mtime != self._taxonomy_mtime_ns:
                try:
                    self._taxonomy = load_taxonomy(self.settings.taxonomy_path)
                    self._taxonomy_mtime_ns = current_mtime
                except Exception:  # noqa: BLE001 - keep last valid taxonomy if file is mid-save
                    pass
            return self._taxonomy

    def reload_taxonomy(self) -> TaxonomyConfig:
        """Reload and validate the taxonomy YAML file from disk."""
        updated = load_taxonomy(self.settings.taxonomy_path)
        with self._taxonomy_lock:
            self._taxonomy = updated
            self._taxonomy_mtime_ns = self._read_taxonomy_mtime()
        return updated

    def is_images_dir_writable(self) -> bool:
        """Return whether the active local images directory is writable."""
        with self._state_lock:
            return (
                isinstance(self.source, LocalFilesystemSource)
                and self.source.root_dir.is_dir()
                and os.access(self.source.root_dir, os.W_OK)
            )

    def dataset_payload(self) -> dict[str, Any]:
        """Return metadata about the active isolated dataset and other saved DBs."""
        with self._state_lock:
            return {
                "id": self.active_dataset_id,
                "subpath": self.active_subpath,
                "root_dir": self.root_host_label,
                "source_dir": self.active_source_dir,
                "database_url": self.active_database_url,
                "custom_database_url": (
                    self.settings.database_url is not None and self.active_subpath == ""
                ),
                "can_switch_folders": not self.custom_source_injected,
                "images_dir_writable": self.is_images_dir_writable(),
                "saved_datasets": self.settings.list_saved_datasets(
                    active_dataset_id=self.active_dataset_id
                ),
            }

    def _dataset_has_saved_db(self, dataset_id: str) -> bool:
        """Check whether an isolated SQLite DB file already exists for ``dataset_id``."""
        db_file = self.settings.data_dir / "datasets" / f"{dataset_id}.db"
        return db_file.is_file()

    def _build_known_saved_folders(self) -> list[dict[str, Any]]:
        """Discover folders under ``root_images_dir`` that already have isolated DB files."""
        found: dict[str, dict[str, Any]] = {}

        def _register(subpath: str) -> None:
            try:
                target_dir = _resolve_folder_target(self.root_images_dir, subpath)
            except (ValueError, FileNotFoundError):
                return
            source_dir = _join_source_label(self.root_host_label, subpath)
            explicit_name = self.settings.dataset_name if not subpath else None
            ds_id = derive_dataset_id(source_dir, explicit_name)
            has_db = self._dataset_has_saved_db(ds_id) or (
                subpath == self.active_subpath and self.settings.database_url is not None
            )
            if not has_db and subpath != self.active_subpath:
                return
            direct_count, _ = _inspect_directory_fast(target_dir)
            label = subpath if subpath else PurePosixPath(self.root_host_label).name or "/"
            found[subpath] = {
                "label": label,
                "subpath": subpath,
                "source_dir": source_dir,
                "dataset_id": ds_id,
                "direct_image_count": direct_count,
                "is_active": subpath == self.active_subpath,
            }

        # 1. Include currently active folder and mounted root if it has a DB.
        _register(self.active_subpath)
        _register("")

        # 2. Include folders recorded in dataset sidecar metadata files.
        datasets_dir = self.settings.data_dir / "datasets"
        if datasets_dir.is_dir():
            for meta_file in datasets_dir.glob("*.meta.json"):
                try:
                    data = json.loads(meta_file.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                if isinstance(data, dict) and isinstance(data.get("subpath"), str):
                    sub = data["subpath"]
                    recorded_source = data.get("source_dir")
                    if recorded_source and recorded_source != _join_source_label(
                        self.root_host_label, sub
                    ):
                        continue
                    try:
                        _register(_normalize_subpath(sub))
                    except ValueError:
                        continue

        # 3. Probe immediate child folders so previously mounted folders (e.g. Me, Screenshots)
        #    appear automatically even before sidecar metadata exists.
        _, root_children = _inspect_directory_fast(self.root_images_dir)
        for child in root_children:
            _register(child.name)

        return sorted(
            found.values(),
            key=lambda item: (not item["is_active"], item["label"].lower()),
        )

    def browse_folders(self, parent: str = "") -> dict[str, Any]:
        """List immediate child folders and saved datasets under ``parent``."""
        with self._state_lock:
            norm_parent = _normalize_subpath(parent)
            target_parent = _resolve_folder_target(self.root_images_dir, norm_parent)
            parent_direct_images, child_dirs = _inspect_directory_fast(target_parent)
            current_source_dir = _join_source_label(self.root_host_label, norm_parent)
            current_dataset_id = derive_dataset_id(
                current_source_dir,
                self.settings.dataset_name if not norm_parent else None,
            )
            parent_subpath: str | None = None
            if norm_parent:
                p = PurePosixPath(norm_parent).parent
                parent_subpath = "" if str(p) == "." else str(p)

            folders: list[dict[str, Any]] = []
            for child in child_dirs:
                child_subpath = f"{norm_parent}/{child.name}" if norm_parent else child.name
                child_source = _join_source_label(self.root_host_label, child_subpath)
                child_ds_id = derive_dataset_id(child_source)
                direct_count, grandchildren = _inspect_directory_fast(child)
                folders.append(
                    {
                        "name": child.name,
                        "subpath": child_subpath,
                        "source_dir": child_source,
                        "dataset_id": child_ds_id,
                        "has_saved_db": self._dataset_has_saved_db(child_ds_id),
                        "direct_image_count": direct_count,
                        "has_subfolders": bool(grandchildren),
                        "is_active": child_subpath == self.active_subpath,
                    }
                )

            return {
                "root_dir": self.root_host_label,
                "active_subpath": self.active_subpath,
                "active_source_dir": self.active_source_dir,
                "active_dataset_id": self.active_dataset_id,
                "current_parent": norm_parent,
                "parent_subpath": parent_subpath,
                "current_source_dir": current_source_dir,
                "current_dataset_id": current_dataset_id,
                "current_has_saved_db": (
                    self._dataset_has_saved_db(current_dataset_id)
                    or (norm_parent == "" and self.settings.database_url is not None)
                ),
                "current_direct_image_count": parent_direct_images,
                "can_switch_folders": not self.custom_source_injected,
                "folders": folders,
                "known_saved_folders": self._build_known_saved_folders(),
            }

    def _persist_folder_selection(self, subpath: str, dataset_id: str, source_dir: str) -> None:
        """Persist active subfolder selection and dataset sidecar metadata."""
        if self.settings.database_url is None:
            _write_json_atomic(
                self.settings.data_dir / "active_folder.json",
                {"root_dir": self.root_host_label, "subpath": subpath},
            )
            _write_json_atomic(
                self.settings.data_dir / "datasets" / f"{dataset_id}.meta.json",
                {"dataset_id": dataset_id, "subpath": subpath, "source_dir": source_dir},
            )

    def switch_folder(self, subpath: str) -> dict[str, Any]:
        """Atomically switch the active source folder and its isolated SQLite database."""
        with self._state_lock:
            if self.custom_source_injected:
                raise RuntimeError("Folder switching is disabled when a custom source is injected.")
            if self.jobs.is_running():
                raise RuntimeError("Cannot switch folders while a scan or classify job is active.")

            norm_sub = _normalize_subpath(subpath)
            target_dir = _resolve_folder_target(self.root_images_dir, norm_sub)
            new_source_dir = _join_source_label(self.root_host_label, norm_sub)
            explicit_name = self.settings.dataset_name if not norm_sub else None
            use_custom_db = not norm_sub and self.settings.database_url is not None

            derived_settings = self.settings.model_copy(
                update={
                    "images_dir": target_dir,
                    "host_images_dir": new_source_dir,
                    "dataset_name": explicit_name,
                    "database_url": self.settings.database_url if use_custom_db else None,
                }
            )
            new_dataset_id = derived_settings.resolved_dataset_id
            new_db_url = derived_settings.resolved_database_url

            new_engine = create_db_engine(new_db_url)
            init_db(new_engine)
            new_sf = create_session_factory(new_engine)
            new_source = LocalFilesystemSource(target_dir)
            new_pipeline = PipelineService(
                session_factory=new_sf,
                source=new_source,
                backend=self.backend,
                taxonomy_provider=self.get_taxonomy,
                thumbnail_dir=self.settings.thumbnail_dir,
                thumbnail_size=self.settings.thumbnail_size,
                max_inference_dim=self.settings.max_inference_dim,
            )
            new_jobs = JobManager(new_sf, new_pipeline)

            old_engine = self.engine
            self.engine = new_engine
            self.session_factory = new_sf
            self.source = new_source
            self.pipeline = new_pipeline
            self.jobs = new_jobs
            self.active_subpath = norm_sub
            self.active_source_dir = new_source_dir
            self.active_dataset_id = new_dataset_id
            self.active_database_url = new_db_url

            self._persist_folder_selection(norm_sub, new_dataset_id, new_source_dir)
            old_engine.dispose()
            return self.dataset_payload()


def _serialize_effective(
    effective: dict[str, EffectiveQuestionResult],
) -> dict[str, dict[str, Any]]:
    """Serialize resolved question results for JSON responses."""
    return {q_id: asdict(res) for q_id, res in effective.items()}


def _media_urls(record: ImageRecord) -> tuple[str, str]:
    """Build content-versioned media URLs so browser caches never collide across DBs."""
    version = record.sha256[:16]
    return (
        f"/api/images/{record.id}/thumbnail?v={version}",
        f"/api/images/{record.id}/file?v={version}",
    )


def _serialize_image_summary(
    record: ImageRecord,
    effective: dict[str, EffectiveQuestionResult],
) -> dict[str, Any]:
    """Build a compact gallery card payload for an image."""
    thumbnail_url, file_url = _media_urls(record)
    return {
        "id": record.id,
        "source": record.source,
        "external_id": record.external_id,
        "relative_path": record.relative_path,
        "filename": record.filename,
        "width": record.width,
        "height": record.height,
        "mime_type": record.mime_type,
        "status": record.status,
        "error_message": record.error_message,
        "reviewed": record.reviewed,
        "model_name": record.model_name,
        "taxonomy_hash": record.taxonomy_hash,
        "has_override": any(res.has_override for res in effective.values()),
        "thumbnail_url": thumbnail_url,
        "file_url": file_url,
        "classifications": {
            q_id: {
                "question_type": res.question_type,
                "effective_answers": res.effective_answers,
                "has_override": res.has_override,
                "confidence": res.confidence,
                "skipped": res.skipped,
                "skip_reason": res.skip_reason,
            }
            for q_id, res in effective.items()
        },
    }


def _serialize_image_detail(
    record: ImageRecord,
    effective: dict[str, EffectiveQuestionResult],
) -> dict[str, Any]:
    """Build a full detail payload including per-option probabilities and overrides."""
    thumbnail_url, file_url = _media_urls(record)
    return {
        "id": record.id,
        "source": record.source,
        "external_id": record.external_id,
        "relative_path": record.relative_path,
        "filename": record.filename,
        "file_size": record.file_size,
        "width": record.width,
        "height": record.height,
        "mime_type": record.mime_type,
        "sha256": record.sha256,
        "sha1": record.sha1,
        "status": record.status,
        "error_message": record.error_message,
        "reviewed": record.reviewed,
        "model_name": record.model_name,
        "taxonomy_hash": record.taxonomy_hash,
        "classified_at": record.classified_at.isoformat() if record.classified_at else None,
        "created_at": record.created_at.isoformat() if record.created_at else None,
        "updated_at": record.updated_at.isoformat() if record.updated_at else None,
        "thumbnail_url": thumbnail_url,
        "file_url": file_url,
        "classifications": _serialize_effective(effective),
    }


def _serialize_taxonomy(taxonomy: TaxonomyConfig) -> dict[str, Any]:
    """Return taxonomy metadata, parsed questions, and original YAML text."""
    return {
        "version": taxonomy.version,
        "name": taxonomy.name,
        "description": taxonomy.description,
        "state_prompt": taxonomy.state_prompt,
        "default_threshold": taxonomy.default_threshold,
        "content_hash": taxonomy.content_hash,
        "raw_yaml": taxonomy.raw_yaml,
        "questions": [
            {
                **q.model_dump(mode="json"),
                "when_description": q.when.describe() if q.when is not None else None,
            }
            for q in taxonomy.questions
        ],
    }


def create_app(
    *,
    settings: Settings | None = None,
    backend: ClassifierBackend | None = None,
    source: ImageSource | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application (supports test dependency injection)."""
    cfg = settings or Settings()
    taxonomy = load_taxonomy(cfg.taxonomy_path)
    root_images_dir = cfg.images_dir.resolve()
    root_host_label = cfg.effective_images_label.replace("\\", "/").rstrip("/") or "/"
    active_subpath = ""

    # Restore last selected subfolder for this mounted root when using per-dataset SQLite DBs.
    if source is None and cfg.database_url is None:
        state_file = cfg.data_dir / "active_folder.json"
        if state_file.is_file():
            try:
                saved = json.loads(state_file.read_text(encoding="utf-8"))
                saved_root = str(saved.get("root_dir", "")).replace("\\", "/").rstrip("/") or "/"
                saved_sub = _normalize_subpath(str(saved.get("subpath", "")))
                if saved_root == root_host_label:
                    _resolve_folder_target(root_images_dir, saved_sub)
                    active_subpath = saved_sub
            except (OSError, json.JSONDecodeError, ValueError, FileNotFoundError):
                active_subpath = ""

    active_dir = (
        (root_images_dir / active_subpath).resolve() if active_subpath else root_images_dir
    )
    active_source_dir = _join_source_label(root_host_label, active_subpath)
    active_settings = cfg.model_copy(
        update={
            "images_dir": active_dir,
            "host_images_dir": active_source_dir,
            "dataset_name": cfg.dataset_name if not active_subpath else None,
        }
    )
    active_dataset_id = active_settings.resolved_dataset_id
    active_database_url = active_settings.resolved_database_url
    engine = create_db_engine(active_database_url)
    init_db(engine)
    session_factory = create_session_factory(engine)
    img_source = source or LocalFilesystemSource(active_dir)
    cls_backend = backend or OllamaClefFlashBackend(
        base_url=cfg.ollama_base_url,
        model=cfg.ollama_model,
        timeout_seconds=cfg.ollama_timeout_seconds,
        max_questions_per_request=cfg.max_questions_per_request,
    )
    state = AppState(
        settings=cfg,
        taxonomy=taxonomy,
        engine=engine,
        session_factory=session_factory,
        source=img_source,
        backend=cls_backend,
        root_images_dir=root_images_dir,
        root_host_label=root_host_label,
        active_subpath=active_subpath,
        active_source_dir=active_source_dir,
        active_dataset_id=active_dataset_id,
        active_database_url=active_database_url,
        custom_source_injected=source is not None,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        state.jobs.wait_for_idle(timeout=2.0)
        state.engine.dispose()

    app = FastAPI(
        title="Photo Taxon Triage",
        version=__version__,
        description="Multi-question closed-set image classification API powered by Clef-Flash.",
        lifespan=lifespan,
    )
    app.state.classifier = state

    router = APIRouter(prefix="/api")

    @router.get("/health")
    def health() -> dict[str, Any]:
        """Return app version, library stats, active dataset, taxonomy, and Ollama status."""
        active_taxonomy = state.get_taxonomy()
        with state.session_factory() as session:
            stats = ImageRepository(session).get_stats(active_taxonomy)
        backend_health = state.backend.check_health()
        return {
            "status": "ok",
            "version": __version__,
            "images_dir": state.active_source_dir,
            "images_dir_writable": state.is_images_dir_writable(),
            "dataset": state.dataset_payload(),
            "taxonomy": {
                "name": active_taxonomy.name,
                "version": active_taxonomy.version,
                "content_hash": active_taxonomy.content_hash,
                "question_count": len(active_taxonomy.questions),
            },
            "stats": stats,
            "backend": {
                "model": state.backend.model_name,
                "base_url": cfg.ollama_base_url,
                "ok": backend_health.ok,
                "model_ready": backend_health.model_ready,
                "detail": backend_health.detail,
                "available_models": backend_health.available_models,
            },
            "active_job": state.jobs.get_active_job(),
        }

    @router.get("/datasets")
    def list_datasets() -> dict[str, Any]:
        """Return the active dataset info and any other isolated dataset DBs on disk."""
        return state.dataset_payload()

    @router.get("/folders")
    def browse_folders(parent: str = Query(default="")) -> dict[str, Any]:
        """List child folders and saved datasets inside the mounted ``IMAGES_DIR`` root."""
        try:
            return state.browse_folders(parent=parent)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.post("/folders/select")
    def select_folder(body: FolderSelectRequest) -> dict[str, Any]:
        """Switch the active folder and isolated SQLite database at runtime."""
        try:
            dataset = state.switch_folder(body.subpath)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        active_taxonomy = state.get_taxonomy()
        with state.session_factory() as session:
            stats = ImageRepository(session).get_stats(active_taxonomy)

        active_job = None
        if body.auto_scan and stats["total"] == 0:
            try:
                active_job = state.jobs.start_scan()
            except RuntimeError:
                active_job = state.jobs.get_active_job()

        return {
            "dataset": dataset,
            "stats": stats,
            "active_job": active_job,
        }

    @router.post("/ollama/pull")
    def pull_ollama_model() -> dict[str, Any]:
        """Request Ollama to pull the configured Clef-Flash model tag."""
        try:
            result = state.backend.ensure_model()
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Model pull failed: {exc}") from exc
        return {"status": "ok", "model": state.backend.model_name, "response": result}

    @router.get("/taxonomy")
    def get_taxonomy() -> dict[str, Any]:
        """Return the active closed-set multi-question YAML taxonomy."""
        return _serialize_taxonomy(state.get_taxonomy())

    @router.post("/taxonomy/reload")
    def reload_taxonomy() -> dict[str, Any]:
        """Reload and validate the YAML taxonomy file from disk."""
        try:
            updated = state.reload_taxonomy()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid taxonomy YAML: {exc}") from exc
        return _serialize_taxonomy(updated)

    @router.get("/taxonomy/mermaid")
    def get_taxonomy_mermaid(
        direction: str = Query(default="LR", pattern="^(LR|TD)$"),
        relations_only: bool = Query(default=False),
        format: str = Query(default="mmd", pattern="^(mmd|md)$"),
        download: bool = Query(default=False),
    ) -> Response:
        """Export the active taxonomy as a pure-schema Mermaid diagram (``.mmd`` or ``.md``)."""
        active_taxonomy = state.get_taxonomy()
        dir_val: DiagramDirection = "TD" if direction == "TD" else "LR"
        body = render_taxonomy_mermaid(
            active_taxonomy,
            direction=dir_val,
            relations_only=relations_only,
            fenced=(format == "md"),
        )
        media_type = (
            "text/markdown; charset=utf-8" if format == "md" else "text/plain; charset=utf-8"
        )
        headers: dict[str, str] = {}
        if download:
            headers["Content-Disposition"] = f'attachment; filename="taxonomy.{format}"'
        return Response(content=body, media_type=media_type, headers=headers)

    @router.get("/images")
    def list_images(
        search: str | None = Query(default=None),
        status: str | None = Query(default=None),
        reviewed: bool | None = Query(default=None),
        question_id: str | None = Query(default=None),
        answer_id: str | None = Query(default=None),
        min_confidence: float | None = Query(default=None, ge=0.0, le=1.0),
        max_confidence: float | None = Query(default=None, ge=0.0, le=1.0),
        page: int = Query(default=1, ge=1),
        page_size: int = Query(default=40, ge=1, le=200),
    ) -> dict[str, Any]:
        """Return paginated images filtered by metadata, review flag, or effective answers."""
        active_taxonomy = state.get_taxonomy()
        filters = ImageFilterParams(
            search=search,
            status=status,
            reviewed=reviewed,
            question_id=question_id,
            answer_id=answer_id,
            min_confidence=min_confidence,
            max_confidence=max_confidence,
            page=page,
            page_size=page_size,
        )
        with state.session_factory() as session:
            result = ImageRepository(session).list_images(filters, active_taxonomy)
        return {
            "items": [_serialize_image_summary(img, eff) for img, eff in result.items],
            "total": result.total,
            "page": result.page,
            "page_size": result.page_size,
            "matching_ids": result.matching_ids,
        }

    @router.get("/images/{image_id}")
    def get_image(image_id: int) -> dict[str, Any]:
        """Return detailed metadata, AI probabilities, and overrides for one image."""
        active_taxonomy = state.get_taxonomy()
        with state.session_factory() as session:
            record = ImageRepository(session).get_image(image_id)
            if record is None:
                raise HTTPException(status_code=404, detail="Image not found.")
            effective = resolve_effective_classifications(record, active_taxonomy)
            return _serialize_image_detail(record, effective)

    @router.get("/images/{image_id}/thumbnail")
    def get_image_thumbnail(
        image_id: int,
        v: str | None = Query(default=None),
    ) -> FileResponse:
        """Serve the cached WebP thumbnail for an image (generating it if missing)."""
        with state.session_factory() as session:
            record = ImageRepository(session).get_image(image_id)
            if record is None:
                raise HTTPException(status_code=404, detail="Image not found.")
            sha256 = record.sha256
            rel_path = record.relative_path

        try:
            src_path = state.source.resolve_path(rel_path)
            if not src_path.exists():
                raise FileNotFoundError(f"Image file missing on disk: {rel_path}")
            thumb_path = ensure_thumbnail(
                src_path, sha256, cfg.thumbnail_dir, size=cfg.thumbnail_size
            )
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        cache_control = (
            "public, max-age=86400, immutable"
            if v and sha256.startswith(v)
            else "no-cache"
        )
        return FileResponse(
            thumb_path,
            media_type="image/webp",
            headers={"Cache-Control": cache_control},
        )

    @router.get("/images/{image_id}/file")
    def get_image_file(
        image_id: int,
        v: str | None = Query(default=None),
    ) -> FileResponse:
        """Stream the original image file safely from the configured source."""
        with state.session_factory() as session:
            record = ImageRepository(session).get_image(image_id)
            if record is None:
                raise HTTPException(status_code=404, detail="Image not found.")
            sha256 = record.sha256
            rel_path = record.relative_path
            mime_type = record.mime_type

        try:
            src_path = state.source.resolve_path(rel_path)
        except ValueError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        if not src_path.exists():
            raise HTTPException(status_code=404, detail="Image file missing on disk.")
        cache_control = (
            "public, max-age=86400, immutable"
            if v and sha256.startswith(v)
            else "no-cache"
        )
        return FileResponse(
            src_path,
            media_type=mime_type,
            headers={"Cache-Control": cache_control},
        )

    @router.put("/images/{image_id}/overrides")
    def update_overrides(image_id: int, body: OverridesUpdateRequest) -> dict[str, Any]:
        """Save manual overrides for one or more questions without overwriting AI results."""
        active_taxonomy = state.get_taxonomy()
        updates: list[tuple[str, list[str]]] = []
        if body.overrides is not None:
            updates.extend((item.question_id, item.selected_answers) for item in body.overrides)
        elif body.question_id is not None:
            updates.append((body.question_id, body.selected_answers or []))
        else:
            raise HTTPException(
                status_code=422,
                detail="Provide either 'question_id' or 'overrides'.",
            )

        with state.session_factory() as session:
            repo = ImageRepository(session)
            record = repo.get_image(image_id)
            if record is None:
                raise HTTPException(status_code=404, detail="Image not found.")
            try:
                for q_id, selected in updates:
                    question = active_taxonomy.get_question(q_id)
                    if question is None:
                        raise ValueError(f"Unknown question_id '{q_id}'.")
                    repo.set_question_override(
                        image_id,
                        question,
                        selected,
                        taxonomy=active_taxonomy,
                    )
                session.commit()
            except ValueError as exc:
                session.rollback()
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            refreshed = repo.get_image(image_id)
            assert refreshed is not None
            effective = resolve_effective_classifications(refreshed, active_taxonomy)
            return _serialize_image_detail(refreshed, effective)

    @router.delete("/images/{image_id}/overrides")
    def reset_overrides(
        image_id: int,
        question_id: str | None = Query(default=None),
    ) -> dict[str, Any]:
        """Reset manual overrides for one question or the entire image back to AI output."""
        active_taxonomy = state.get_taxonomy()
        with state.session_factory() as session:
            repo = ImageRepository(session)
            try:
                repo.reset_overrides(
                    image_id,
                    question_id=question_id,
                    taxonomy=active_taxonomy,
                )
                session.commit()
            except ValueError as exc:
                session.rollback()
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            refreshed = repo.get_image(image_id)
            assert refreshed is not None
            effective = resolve_effective_classifications(refreshed, active_taxonomy)
            return _serialize_image_detail(refreshed, effective)

    @router.post("/images/{image_id}/review")
    def update_review(image_id: int, body: ReviewUpdateRequest) -> dict[str, Any]:
        """Set or clear the reviewed flag for an image."""
        active_taxonomy = state.get_taxonomy()
        with state.session_factory() as session:
            repo = ImageRepository(session)
            try:
                repo.set_reviewed(image_id, body.reviewed)
                session.commit()
            except ValueError as exc:
                session.rollback()
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            refreshed = repo.get_image(image_id)
            assert refreshed is not None
            effective = resolve_effective_classifications(refreshed, active_taxonomy)
            return _serialize_image_detail(refreshed, effective)

    @router.post("/images/{image_id}/reclassify")
    def reclassify_image(
        image_id: int,
        body: ReclassifyImageRequest | None = None,
    ) -> dict[str, Any]:
        """Re-run Clef-Flash on a single image for all or selected questions."""
        active_taxonomy = state.get_taxonomy()
        raw_q_ids = body.question_ids if body else None
        try:
            target_taxonomy = active_taxonomy.subset(raw_q_ids)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        q_ids = [q.id for q in target_taxonomy.questions] if raw_q_ids else None

        try:
            state.pipeline.classify_single_image(image_id, question_ids=q_ids)
        except ImageNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Classification failed: {exc}") from exc

        with state.session_factory() as session:
            refreshed = ImageRepository(session).get_image(image_id)
            assert refreshed is not None
            effective = resolve_effective_classifications(refreshed, active_taxonomy)
            return _serialize_image_detail(refreshed, effective)

    @router.post("/jobs/scan", status_code=202)
    def start_scan_job() -> dict[str, Any]:
        """Start a background scan of the mounted images directory."""
        try:
            return state.jobs.start_scan()
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @router.post("/jobs/classify", status_code=202)
    def start_classify_job(body: ClassifyJobRequest | None = None) -> dict[str, Any]:
        """Start a background batch classification job."""
        mode = body.mode if body else "new_only"
        question_ids = body.question_ids if body else None
        try:
            return state.jobs.start_classify(mode=mode, question_ids=question_ids)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.get("/jobs")
    def list_jobs(limit: int = Query(default=25, ge=1, le=100)) -> dict[str, Any]:
        """Return recent background jobs and the currently active job snapshot."""
        return {
            "active_job": state.jobs.get_active_job(),
            "jobs": state.jobs.list_jobs(limit=limit),
        }

    @router.get("/jobs/{job_id}")
    def get_job(job_id: int) -> dict[str, Any]:
        """Fetch live progress details for a specific job."""
        job = state.jobs.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found.")
        return job

    @router.post("/jobs/{job_id}/pause")
    def pause_job(job_id: int) -> dict[str, Any]:
        """Pause an active job between items."""
        try:
            return state.jobs.pause(job_id)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.post("/jobs/{job_id}/resume")
    def resume_job(job_id: int) -> dict[str, Any]:
        """Resume a paused job."""
        try:
            return state.jobs.resume(job_id)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.post("/jobs/{job_id}/cancel")
    def cancel_job(job_id: int) -> dict[str, Any]:
        """Cancel an active job cleanly after the current item completes."""
        try:
            return state.jobs.cancel(job_id)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.get("/export")
    def export_classifications(
        format: str = Query(default="json", pattern="^(json|csv|xmp)$"),
        tag_prefix: str = Query(default="ai", max_length=128),
        only_reviewed: bool = Query(default=False),
        include_rating: bool = Query(default=True),
        overwrite: bool = Query(default=False),
    ) -> Response:
        """Stream all resolved classifications as downloadable JSON, CSV, or XMP ZIP."""
        active_taxonomy = state.get_taxonomy()
        with state.session_factory() as session:
            rows = ImageRepository(session).list_all_for_export(active_taxonomy)
            records = [build_export_record(img, eff) for img, eff in rows]

        if format == "json":
            body = export_to_json(records, active_taxonomy)
            return Response(
                content=body,
                media_type="application/json",
                headers={
                    "Content-Disposition": 'attachment; filename="classifications.json"',
                },
            )
        if format == "xmp":
            try:
                normalized_prefix = normalize_tag_prefix(tag_prefix)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            options = XmpExportOptions(
                tag_prefix=normalized_prefix,
                only_reviewed=only_reviewed,
                include_rating=include_rating,
                overwrite=overwrite,
            )
            source_dir = (
                state.source.root_dir
                if isinstance(state.source, LocalFilesystemSource)
                else None
            )
            zip_bytes, _summary = export_to_xmp_zip(
                records,
                active_taxonomy,
                options=options,
                source_dir=source_dir,
            )
            return Response(
                content=zip_bytes,
                media_type="application/zip",
                headers={
                    "Content-Disposition": 'attachment; filename="classifications-xmp.zip"',
                },
            )
        body = export_to_csv(records, active_taxonomy)
        return Response(
            content=body,
            media_type="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": 'attachment; filename="classifications.csv"',
            },
        )

    @router.post("/export/xmp")
    def export_xmp_in_place(body: XmpExportRequest | None = None) -> dict[str, Any]:
        """Write Immich-compatible ``.xmp`` sidecar files next to source images."""
        req = body or XmpExportRequest()
        try:
            normalized_prefix = normalize_tag_prefix(req.tag_prefix)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if not isinstance(state.source, LocalFilesystemSource):
            raise HTTPException(
                status_code=409,
                detail="In-place XMP export is only available for local filesystem sources.",
            )
        if not state.is_images_dir_writable():
            raise HTTPException(
                status_code=403,
                detail=(
                    "Active images directory is read-only. Set IMAGES_MOUNT_MODE=rw "
                    "or download the XMP (.zip) archive."
                ),
            )

        active_taxonomy = state.get_taxonomy()
        with state.session_factory() as session:
            rows = ImageRepository(session).list_all_for_export(active_taxonomy)
            records = [build_export_record(img, eff) for img, eff in rows]

        options = XmpExportOptions(
            tag_prefix=normalized_prefix,
            only_reviewed=req.only_reviewed,
            include_rating=req.include_rating,
            overwrite=req.overwrite,
        )
        summary = write_xmp_sidecars(
            records,
            active_taxonomy,
            state.source.root_dir,
            options=options,
        )
        return {
            "target_dir": state.active_source_dir,
            "total_candidates": summary.total_candidates,
            "written": summary.written,
            "merged": summary.merged,
            "overwritten": summary.overwritten,
            "skipped": summary.skipped,
            "errors": summary.errors,
        }

    app.include_router(router)

    dist_dir = Path(cfg.frontend_dist_dir)
    if dist_dir.exists() and (dist_dir / "index.html").exists():
        assets_dir = dist_dir / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        index_file = dist_dir / "index.html"

        @app.get("/{full_path:path}", include_in_schema=False)
        def serve_spa(full_path: str) -> Response:
            """Serve static SPA files or fall back to ``index.html`` for client routes."""
            if full_path.startswith("api/"):
                return JSONResponse(status_code=404, content={"detail": "Not found."})
            candidate = (dist_dir / full_path).resolve()
            if full_path and candidate.is_file() and candidate.is_relative_to(dist_dir.resolve()):
                return FileResponse(candidate)
            return FileResponse(index_file, headers={"Cache-Control": "no-cache"})

    return app
