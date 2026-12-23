"""Abstract image source interface enabling future Immich or remote storage ingestion."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SourceAsset:
    """Descriptor for an image discovered from an ``ImageSource``."""

    source: str
    external_id: str | None
    relative_path: str
    filename: str
    local_path: Path


class ImageSource(ABC):
    """Contract for enumerating images to scan and classify."""

    @property
    @abstractmethod
    def source_name(self) -> str:
        """Short identifier persisted in ``images.source`` (e.g., ``local``, ``immich``)."""

    @abstractmethod
    def iter_assets(self) -> Iterator[SourceAsset]:
        """Yield available image assets in deterministic order."""

    @abstractmethod
    def resolve_path(self, relative_path: str) -> Path:
        """Resolve a stored relative path to a readable local file path safely."""
