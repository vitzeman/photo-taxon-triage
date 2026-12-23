"""End-to-end tests for PipelineService scan and selective classification modes."""

from __future__ import annotations

from pathlib import Path

from conftest import MockClassifierBackend
from image_classifier.db.session import create_db_engine, create_session_factory, init_db
from image_classifier.pipeline.service import PipelineService
from image_classifier.sources.local import LocalFilesystemSource
from image_classifier.taxonomy import TaxonomyConfig


def test_scan_and_classify_modes(
    tmp_path: Path,
    sample_images_dir: Path,
    example_taxonomy: TaxonomyConfig,
) -> None:
    engine = create_db_engine(f"sqlite:///{tmp_path / 'pipeline.db'}")
    init_db(engine)
    sf = create_session_factory(engine)
    backend = MockClassifierBackend(fail_paths={2})
    taxonomy_ref = [example_taxonomy]

    service = PipelineService(
        session_factory=sf,
        source=LocalFilesystemSource(sample_images_dir),
        backend=backend,
        taxonomy_provider=lambda: taxonomy_ref[0],
        thumbnail_dir=tmp_path / "thumbs",
    )

    scan = service.scan_images()
    assert scan.total_found == 2
    assert scan.created == 2
    assert scan.failed == 0

    # First run: image 1 succeeds, image 2 fails.
    res1 = service.classify_batch(mode="new_only")
    assert res1.total_selected == 2
    assert res1.processed == 1
    assert res1.failed == 1

    # Incremental new_only skips both already-classified and failed.
    res2 = service.classify_batch(mode="new_only")
    assert res2.total_selected == 0

    # Retry failed_only fixes image 2.
    res3 = service.classify_batch(mode="failed_only")
    assert res3.total_selected == 1
    assert res3.processed == 1
    assert res3.failed == 0

    # Changing taxonomy hash triggers taxonomy_changed mode for all images.
    updated_tax = example_taxonomy.model_copy(update={"content_hash": "changed-hash-123"})
    taxonomy_ref[0] = updated_tax
    res4 = service.classify_batch(mode="taxonomy_changed")
    assert res4.total_selected == 2
    assert res4.processed == 2
