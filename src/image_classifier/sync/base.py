"""Abstract sync target interface and export DTOs for downstream integrations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ExportRecord:
    """Self-contained classification record passed to exporters or sync targets."""

    id: int
    source: str
    external_id: str | None
    relative_path: str
    filename: str
    sha256: str
    sha1: str
    width: int
    height: int
    mime_type: str
    status: str
    reviewed: bool
    model_name: str | None
    taxonomy_hash: str | None
    effective: dict[str, dict[str, Any]]
    ai_predictions: list[dict[str, Any]]
    manual_overrides: list[dict[str, Any]]


@dataclass(frozen=True)
class SyncResult:
    """Summary returned after running a ``SyncTarget``."""

    target: str
    synced: int
    skipped: int
    errors: list[str] = field(default_factory=list)


class SyncTarget(ABC):
    """Contract for pushing resolved image classifications to external systems."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable identifier of the sync target."""

    @abstractmethod
    def sync(self, records: Iterable[ExportRecord]) -> SyncResult:
        """Export or synchronize classification records to the destination."""
