"""Placeholder adapter classes documenting the planned Immich integration.

Future implementation notes:
- ``ImmichImageSource`` will call ``POST /api/search/metadata`` or ``GET /api/assets``
  using an ``x-api-key`` header, store the Immich asset UUID in ``images.external_id``
  and checksum in ``images.sha1``, and download preview thumbnails for inference.
- ``ImmichSyncTarget`` will match records by ``external_id`` (or fallback ``sha1``
  checksum lookup) and push effective multi-question answers as hierarchical Immich
  tags (e.g., ``subjects/person``, ``scene_type/outdoor_nature``) via ``PUT /api/tags``
  or optionally add assets to Immich albums via ``PUT /api/albums/{id}/assets``.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path

from image_classifier.sources.base import ImageSource, SourceAsset
from image_classifier.sync.base import ExportRecord, SyncResult, SyncTarget


class ImmichImageSource(ImageSource):
    """Stub ``ImageSource`` reserved for future Immich asset ingestion."""

    def __init__(self, base_url: str, api_key: str) -> None:
        """Store Immich connection parameters for future implementation."""
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key

    @property
    def source_name(self) -> str:
        """Return ``'immich'`` as the persisted source identifier."""
        return "immich"

    def iter_assets(self) -> Iterator[SourceAsset]:
        """Not yet implemented; will enumerate assets via the Immich REST API."""
        raise NotImplementedError("Immich asset ingestion is not implemented yet.")

    def resolve_path(self, relative_path: str) -> Path:
        """Not yet implemented; will resolve cached Immich preview paths."""
        raise NotImplementedError("Immich path resolution is not implemented yet.")


class ImmichSyncTarget(SyncTarget):
    """Stub ``SyncTarget`` reserved for future Immich tag/album synchronization."""

    def __init__(self, base_url: str, api_key: str, *, tag_prefix: str = "ai") -> None:
        """Store Immich connection parameters and optional hierarchical tag prefix."""
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.tag_prefix = tag_prefix

    @property
    def name(self) -> str:
        """Return ``'immich'`` as the sync target name."""
        return "immich"

    def sync(self, records: Iterable[ExportRecord]) -> SyncResult:
        """Not yet implemented; will upsert Immich tags and attach matching assets."""
        raise NotImplementedError("Immich tag/album synchronization is not implemented yet.")
