"""Read-only recursive local directory image source."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

from image_classifier.media.processor import SUPPORTED_EXTENSIONS
from image_classifier.sources.base import ImageSource, SourceAsset


class LocalFilesystemSource(ImageSource):
    """Scans a local directory tree for supported image files while skipping hidden entries."""

    def __init__(self, root_dir: Path) -> None:
        """Initialize the source rooted at ``root_dir``."""
        self.root_dir = root_dir.resolve()

    @property
    def source_name(self) -> str:
        """Return ``'local'`` as the persisted asset source identifier."""
        return "local"

    def iter_assets(self) -> Iterator[SourceAsset]:
        """Walk ``root_dir`` recursively and yield supported images sorted by relative path."""
        if not self.root_dir.exists():
            return

        discovered: list[SourceAsset] = []
        for dirpath, dirnames, filenames in os.walk(self.root_dir):
            dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
            current_dir = Path(dirpath)
            for fname in sorted(filenames):
                if fname.startswith("."):
                    continue
                full_path = current_dir / fname
                if full_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                    continue
                rel_path = full_path.relative_to(self.root_dir).as_posix()
                discovered.append(
                    SourceAsset(
                        source=self.source_name,
                        external_id=None,
                        relative_path=rel_path,
                        filename=fname,
                        local_path=full_path,
                    )
                )

        discovered.sort(key=lambda asset: asset.relative_path)
        yield from discovered

    def resolve_path(self, relative_path: str) -> Path:
        """Resolve ``relative_path`` safely inside ``root_dir``, blocking path traversal."""
        candidate = (self.root_dir / relative_path).resolve()
        if not candidate.is_relative_to(self.root_dir):
            raise ValueError(f"Path '{relative_path}' escapes root directory.")
        return candidate
