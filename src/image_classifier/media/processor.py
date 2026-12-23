"""Image hashing, EXIF-aware thumbnailing, and bounded base64 inference encoding."""

from __future__ import annotations

import base64
import hashlib
import io
import mimetypes
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageOps

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except ImportError:  # pragma: no cover - optional runtime dependency
    pillow_heif = None

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"}
)

_MIME_OVERRIDES: dict[str, str] = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".heic": "image/heic",
    ".heif": "image/heif",
}


@dataclass(frozen=True)
class ImageMetadata:
    """Basic dimensions and file metadata extracted from an image file."""

    width: int
    height: int
    mime_type: str
    file_size: int


def compute_hashes(path: Path, chunk_size: int = 65536) -> tuple[str, str]:
    """Compute streaming ``(sha256_hex, sha1_hex)`` digests for a file.

    Both SHA-256 (internal deduplication/move tracking) and SHA-1 (Immich checksum
    matching) are calculated in a single read pass.
    """
    sha256 = hashlib.sha256()
    sha1 = hashlib.sha1()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            sha256.update(chunk)
            sha1.update(chunk)
    return sha256.hexdigest(), sha1.hexdigest()


def _detect_mime_type(path: Path) -> str:
    """Infer MIME type for supported image extensions."""
    suffix = path.suffix.lower()
    if suffix in _MIME_OVERRIDES:
        return _MIME_OVERRIDES[suffix]
    guessed, _ = mimetypes.guess_type(path.name)
    return guessed or "application/octet-stream"


def _open_rgb_oriented(path: Path) -> Image.Image:
    """Open an image, apply EXIF orientation, and convert to RGB."""
    with Image.open(path) as img:
        oriented = ImageOps.exif_transpose(img)
        if oriented.mode in {"RGBA", "LA"} or (
            oriented.mode == "P" and "transparency" in oriented.info
        ):
            rgba = oriented.convert("RGBA")
            background = Image.new("RGB", rgba.size, (24, 24, 27))
            background.paste(rgba, mask=rgba.split()[3])
            return background
        return oriented.convert("RGB")


def inspect_image(path: Path) -> ImageMetadata:
    """Read image dimensions (accounting for EXIF rotation), MIME type, and file size."""
    stat = path.stat()
    with Image.open(path) as img:
        width, height = img.size
        orientation = img.getexif().get(274)
        if orientation in {5, 6, 7, 8}:
            width, height = height, width
    return ImageMetadata(
        width=width,
        height=height,
        mime_type=_detect_mime_type(path),
        file_size=stat.st_size,
    )


def ensure_thumbnail(
    source_path: Path,
    sha256: str,
    thumbnail_dir: Path,
    size: int = 384,
) -> Path:
    """Create a cached WebP thumbnail if missing and return its path."""
    subdir = thumbnail_dir / sha256[:2]
    thumb_path = subdir / f"{sha256}.webp"
    if thumb_path.exists():
        return thumb_path

    subdir.mkdir(parents=True, exist_ok=True)
    image = _open_rgb_oriented(source_path)
    image.thumbnail((size, size), Image.Resampling.LANCZOS)
    temp_path = thumb_path.with_suffix(".tmp")
    image.save(temp_path, format="WEBP", quality=82, method=4)
    temp_path.replace(thumb_path)
    return thumb_path


def encode_for_inference(
    source_path: Path,
    max_dim: int = 1024,
    jpeg_quality: int = 88,
) -> str:
    """Downscale an image to ``max_dim`` and return a base64-encoded JPEG string."""
    image = _open_rgb_oriented(source_path)
    if max(image.size) > max_dim:
        image.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=jpeg_quality, optimize=True)
    return base64.b64encode(buffer.getvalue()).decode("ascii")
