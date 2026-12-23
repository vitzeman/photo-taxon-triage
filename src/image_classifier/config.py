"""Environment-driven application configuration and per-dataset DB resolution."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def slugify_dataset_name(value: str) -> str:
    """Convert an arbitrary folder or dataset name into a safe filename slug."""
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", value).strip("._-")
    return cleaned or "dataset"


def derive_dataset_id(source_label: str, explicit_name: str | None = None) -> str:
    """Derive a collision-resistant dataset identifier from a folder path or explicit name."""
    if explicit_name:
        return slugify_dataset_name(explicit_name)
    normalized = source_label.replace("\\", "/").rstrip("/") or "/"
    base = slugify_dataset_name(PurePosixPath(normalized).name or "root")
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:8]
    return f"{base}-{digest}"


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or a local ``.env`` file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    images_dir: Path = Field(
        default=Path("/images"),
        description="Root directory scanned for images.",
    )
    host_images_dir: str | None = Field(
        default=None,
        description="Host IMAGES_DIR path (passed by Docker Compose) used to derive dataset IDs.",
    )
    dataset_name: str | None = Field(
        default=None,
        description="Optional explicit dataset name isolating the SQLite database.",
    )
    data_dir: Path = Field(
        default=Path("/data"),
        description="Base directory holding per-dataset SQLite databases and shared thumbnails.",
    )
    taxonomy_path: Path = Field(
        default=Path("/config/taxonomy.example.yaml"),
        description="Path to the YAML classification taxonomy.",
    )
    database_url: str | None = Field(
        default=None,
        description=(
            "Optional explicit SQLAlchemy URL override. When unset, an isolated SQLite DB "
            "per dataset is created under ``<data_dir>/datasets/<dataset_id>.db``."
        ),
    )
    thumbnail_dir: Path = Field(
        default=Path("/data/thumbnails"),
        description="Directory where cached WebP thumbnails are stored.",
    )
    ollama_base_url: str = Field(
        default="http://ollama:11434",
        description="Base URL for the Ollama server serving Clef-Flash.",
    )
    ollama_model: str = Field(
        default="clef-flash",
        description="Ollama model tag used for /v1/systemone classification.",
    )
    ollama_timeout_seconds: float = Field(
        default=180.0,
        gt=0,
        description="HTTP timeout for Ollama inference requests.",
    )
    max_inference_dim: int = Field(
        default=1024,
        ge=128,
        le=4096,
        description="Maximum width/height sent to Clef-Flash to keep VRAM bounded.",
    )
    thumbnail_size: int = Field(
        default=384,
        ge=64,
        le=1024,
        description="Maximum width/height for cached gallery thumbnails.",
    )
    max_questions_per_request: int = Field(
        default=24,
        ge=1,
        le=128,
        description="Maximum compiled SystemOne questions sent per Ollama request.",
    )
    frontend_dist_dir: Path = Field(
        default=Path("/app/frontend/dist"),
        description="Built React SPA directory served by FastAPI when present.",
    )
    host: str = Field(default="0.0.0.0", description="HTTP server bind host.")
    port: int = Field(default=8000, ge=1, le=65535, description="HTTP server bind port.")

    @field_validator("database_url", "dataset_name", "host_images_dir", mode="before")
    @classmethod
    def _empty_to_none(cls, value: Any) -> Any:
        """Treat empty or whitespace-only optional env vars as unset (``None``)."""
        if isinstance(value, str) and not value.strip():
            return None
        return value.strip() if isinstance(value, str) else value

    @property
    def effective_images_label(self) -> str:
        """Return the human-readable source directory (host path inside Docker)."""
        if self.host_images_dir:
            return self.host_images_dir
        return str(self.images_dir)

    @property
    def resolved_dataset_id(self) -> str:
        """Derive a collision-resistant dataset identifier for the active folder."""
        return derive_dataset_id(self.effective_images_label, self.dataset_name)

    @property
    def resolved_dataset_db_path(self) -> Path | None:
        """Return the per-dataset SQLite file path when ``database_url`` is unset."""
        if self.database_url is not None:
            return None
        return self.data_dir / "datasets" / f"{self.resolved_dataset_id}.db"

    @property
    def resolved_database_url(self) -> str:
        """Return the effective SQLAlchemy database URL for the active dataset."""
        if self.database_url is not None:
            return self.database_url
        db_path = self.resolved_dataset_db_path
        assert db_path is not None
        return f"sqlite:///{db_path.resolve()}"

    def list_saved_datasets(
        self,
        *,
        active_dataset_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """List saved per-dataset SQLite database files under ``<data_dir>/datasets``."""
        datasets_dir = self.data_dir / "datasets"
        if not datasets_dir.is_dir():
            return []
        effective_active = (
            active_dataset_id
            if active_dataset_id is not None
            else (self.resolved_dataset_id if self.database_url is None else None)
        )
        items: list[dict[str, Any]] = []
        for entry in sorted(datasets_dir.glob("*.db")):
            if not entry.is_file():
                continue
            stat = entry.stat()
            dataset_id = entry.stem
            meta: dict[str, Any] = {}
            meta_file = datasets_dir / f"{dataset_id}.meta.json"
            if meta_file.is_file():
                try:
                    loaded = json.loads(meta_file.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        meta = loaded
                except (OSError, json.JSONDecodeError):
                    meta = {}
            item: dict[str, Any] = {
                "dataset_id": dataset_id,
                "db_path": str(entry),
                "size_bytes": stat.st_size,
                "updated_at": datetime.fromtimestamp(stat.st_mtime, tz=UTC).isoformat(),
                "is_active": dataset_id == effective_active,
            }
            if isinstance(meta.get("subpath"), str):
                item["subpath"] = meta["subpath"]
            if isinstance(meta.get("source_dir"), str):
                item["source_dir"] = meta["source_dir"]
            items.append(item)
        return items
