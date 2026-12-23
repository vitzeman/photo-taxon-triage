"""Pydantic request and response models for the image classifier REST API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class SingleOverridePayload(BaseModel):
    """Manual override update for a single question."""

    question_id: str
    selected_answers: list[str] = Field(default_factory=list)


class OverridesUpdateRequest(BaseModel):
    """Accepts either a single question override or a batch of question overrides."""

    question_id: str | None = None
    selected_answers: list[str] | None = None
    overrides: list[SingleOverridePayload] | None = None


class ReviewUpdateRequest(BaseModel):
    """Request body toggling an image's reviewed status."""

    reviewed: bool


class ClassifyJobRequest(BaseModel):
    """Request body starting a batch classification job."""

    mode: Literal["new_only", "failed_only", "unreviewed", "taxonomy_changed", "all"] = "new_only"
    question_ids: list[str] | None = Field(
        default=None,
        description="Optional subset of question IDs to evaluate (omit for all questions).",
    )


class ReclassifyImageRequest(BaseModel):
    """Optional request body restricting single-image re-classification to chosen questions."""

    question_ids: list[str] | None = Field(
        default=None,
        description="Optional subset of question IDs to re-evaluate (omit for all questions).",
    )


class FolderSelectRequest(BaseModel):
    """Request body selecting an active folder inside the mounted ``IMAGES_DIR`` root."""

    subpath: str = Field(
        default="",
        description="Relative POSIX path inside IMAGES_DIR (empty string selects the root).",
    )
    auto_scan: bool = Field(
        default=False,
        description="Automatically start a scan job if the selected dataset DB has 0 images.",
    )


class XmpExportRequest(BaseModel):
    """Request options for writing .xmp sidecar files into the active images folder."""

    tag_prefix: str = Field(default="ai", max_length=128)
    only_reviewed: bool = False
    include_rating: bool = True
    overwrite: bool = False
