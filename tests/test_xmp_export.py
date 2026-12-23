"""Tests for Immich-compatible XMP sidecar export, XML merge, scan safety, and CLI."""

from __future__ import annotations

import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

from conftest import EXAMPLE_TAXONOMY_PATH, MockClassifierBackend
from image_classifier.cli import main as cli_main
from image_classifier.db.session import create_db_engine, create_session_factory, init_db
from image_classifier.pipeline.service import PipelineService
from image_classifier.sources.local import LocalFilesystemSource
from image_classifier.sync.base import ExportRecord
from image_classifier.sync.xmp import (
    NS_DC,
    NS_DIGIKAM,
    NS_LR,
    NS_RDF,
    NS_XMP,
    XmpExportOptions,
    XmpSidecarSyncTarget,
    export_to_xmp_zip,
    normalize_tag_prefix,
    render_xmp_sidecar,
    write_xmp_sidecars,
)
from image_classifier.taxonomy import TaxonomyConfig, load_taxonomy


def _make_record(
    *,
    image_id: int = 1,
    relative_path: str = "trips/photo.jpg",
    status: str = "classified",
    reviewed: bool = False,
    effective: dict[str, dict] | None = None,
    manual_overrides: list[dict] | None = None,
) -> ExportRecord:
    filename = Path(relative_path).name
    return ExportRecord(
        id=image_id,
        source="local",
        external_id=None,
        relative_path=relative_path,
        filename=filename,
        sha256="a" * 64,
        sha1="b" * 40,
        width=800,
        height=600,
        mime_type="image/jpeg",
        status=status,
        reviewed=reviewed,
        model_name="clef-flash-mock" if status == "classified" else None,
        taxonomy_hash="c" * 64 if status == "classified" else None,
        effective=effective or {},
        ai_predictions=[],
        manual_overrides=manual_overrides or [],
    )


def _extract_li_values(xml_text: str, ns: str, local: str, container_local: str) -> list[str]:
    root = ET.fromstring(xml_text)
    container = root.find(f".//{{{ns}}}{local}/{{{NS_RDF}}}{container_local}")
    if container is None:
        return []
    return [li.text for li in container.findall(f"{{{NS_RDF}}}li") if li.text is not None]


def _extract_rating(xml_text: str) -> tuple[str | None, list[str]]:
    root = ET.fromstring(xml_text)
    descs = root.findall(f".//{{{NS_RDF}}}Description")
    attr_val = None
    elem_vals: list[str] = []
    for desc in descs:
        if f"{{{NS_XMP}}}Rating" in desc.attrib:
            attr_val = desc.attrib[f"{{{NS_XMP}}}Rating"]
        for el in desc.findall(f"{{{NS_XMP}}}Rating"):
            if el.text is not None:
                elem_vals.append(el.text)
    return attr_val, elem_vals


def test_normalize_tag_prefix_and_validation() -> None:
    assert normalize_tag_prefix(" /ai//photos/ ") == "ai/photos"
    assert normalize_tag_prefix("") == ""
    assert normalize_tag_prefix("///") == ""
    with pytest.raises(ValueError, match="cannot contain"):
        normalize_tag_prefix("ai|bad")
    with pytest.raises(ValueError, match="cannot contain"):
        normalize_tag_prefix("ai\nbad")


def test_render_xmp_all_question_types(example_taxonomy: TaxonomyConfig) -> None:
    record = _make_record(
        effective={
            "subjects": {"answers": ["person", "nature_landscape"]},
            "scene_type": {"answers": ["outdoor_nature"]},
            "is_blurry_or_unusable": {"answers": ["true"]},
            "aesthetic_score": {"answers": ["4"]},
        }
    )
    xml_text = render_xmp_sidecar(record, example_taxonomy)
    assert xml_text.startswith('<?xpacket begin="\ufeff"')
    assert xml_text.rstrip().endswith('<?xpacket end="w"?>')

    expected_slash = [
        "ai/subjects/person",
        "ai/subjects/nature_landscape",
        "ai/scene_type/outdoor_nature",
        "ai/is_blurry_or_unusable",
        "ai/aesthetic_score/4",
    ]
    expected_pipe = [t.replace("/", "|") for t in expected_slash]

    assert _extract_li_values(xml_text, NS_DIGIKAM, "TagsList", "Seq") == expected_slash
    assert _extract_li_values(xml_text, NS_LR, "hierarchicalSubject", "Bag") == expected_pipe
    assert _extract_li_values(xml_text, NS_DC, "subject", "Bag") == expected_slash

    attr_rating, elem_ratings = _extract_rating(xml_text)
    assert attr_rating is None
    assert elem_ratings == ["4"]


def test_render_xmp_boolean_false_omitted_and_prefix_rating_options(
    example_taxonomy: TaxonomyConfig,
) -> None:
    record = _make_record(
        effective={
            "subjects": {"answers": ["vehicle"]},
            "is_blurry_or_unusable": {"answers": ["false"]},
            "aesthetic_score": {"answers": ["5"]},
        }
    )
    xml_text = render_xmp_sidecar(
        record,
        example_taxonomy,
        options=XmpExportOptions(tag_prefix="", include_rating=False),
    )
    assert _extract_li_values(xml_text, NS_DIGIKAM, "TagsList", "Seq") == [
        "subjects/vehicle",
        "aesthetic_score/5",
    ]
    assert _extract_li_values(xml_text, NS_LR, "hierarchicalSubject", "Bag") == [
        "subjects|vehicle",
        "aesthetic_score|5",
    ]
    attr_rating, elem_ratings = _extract_rating(xml_text)
    assert attr_rating is None
    assert elem_ratings == []


def test_render_xmp_respects_yaml_xmp_export_and_xmp_rating(tmp_path: Path) -> None:
    tax_path = tmp_path / "custom.yaml"
    tax_path.write_text(
        """
questions:
  - id: hidden_q
    type: choice
    instructions: "Hidden"
    xmp_export: false
    options:
      a: "Option A"
      b: "Option B"
  - id: auto_score
    type: score
    instructions: "Auto score ignored when explicit exists"
    options:
      "1": "Low"
      "5": "High"
  - id: explicit_score
    type: score
    instructions: "Explicit rating"
    xmp_rating: true
    options:
      "1": "1"
      "2": "2"
      "3": "3"
      "4": "4"
      "5": "5"
""",
        encoding="utf-8",
    )
    tax = load_taxonomy(tax_path)
    record = _make_record(
        effective={
            "hidden_q": {"answers": ["a"]},
            "auto_score": {"answers": ["5"]},
            "explicit_score": {"answers": ["2"]},
        }
    )
    xml_text = render_xmp_sidecar(record, tax)
    tags = _extract_li_values(xml_text, NS_DIGIKAM, "TagsList", "Seq")
    assert tags == ["ai/auto_score/5", "ai/explicit_score/2"]
    assert _extract_rating(xml_text) == (None, ["2"])

    # If explicit xmp_rating=true question has no valid rating, do NOT fall back to auto_score.
    record_no_explicit = _make_record(
        effective={
            "auto_score": {"answers": ["5"]},
            "explicit_score": {"answers": []},
        }
    )
    xml_no_rating = render_xmp_sidecar(record_no_explicit, tax)
    assert _extract_rating(xml_no_rating) == (None, [])


def test_merge_preserves_third_party_namespaces_and_external_tags(
    example_taxonomy: TaxonomyConfig,
) -> None:
    existing_xmp = """<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/">
  <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
    <rdf:Description rdf:about=""
        xmlns:xmp="http://ns.adobe.com/xap/1.0/"
        xmlns:dc="http://purl.org/dc/elements/1.1/"
        xmlns:digiKam="http://www.digikam.org/ns/1.0/"
        xmlns:lr="http://ns.adobe.com/lightroom/1.0/"
        xmlns:darktable="http://darktable.sf.net/"
        xmlns:exif="http://ns.adobe.com/exif/1.0/"
        xmp:Rating="2"
        exif:ISOSpeedRatings="400"
        darktable:xmp_version="5">
      <dc:description>
        <rdf:Alt>
          <rdf:li xml:lang="x-default">Sunset over the ridge</rdf:li>
        </rdf:Alt>
      </dc:description>
      <digiKam:TagsList>
        <rdf:Seq>
          <rdf:li>Travel/Italy</rdf:li>
          <rdf:li>ai/subjects/stale_old</rdf:li>
        </rdf:Seq>
      </digiKam:TagsList>
      <lr:hierarchicalSubject>
        <rdf:Bag>
          <rdf:li>Travel|Italy</rdf:li>
          <rdf:li>ai|subjects|stale_old</rdf:li>
        </rdf:Bag>
      </lr:hierarchicalSubject>
      <dc:subject>
        <rdf:Bag>
          <rdf:li>Family</rdf:li>
          <rdf:li>ai/subjects/stale_old</rdf:li>
        </rdf:Bag>
      </dc:subject>
    </rdf:Description>
  </rdf:RDF>
</x:xmpmeta>
<?xpacket end="w"?>
"""
    record = _make_record(
        effective={
            "subjects": {"answers": ["person"]},
            "aesthetic_score": {"answers": ["5"]},
        }
    )
    merged = render_xmp_sidecar(record, example_taxonomy, existing_xml=existing_xmp)

    # Third-party prefixes, attributes, and description survive intact.
    assert "darktable:xmp_version" in merged
    assert "exif:ISOSpeedRatings" in merged
    assert "Sunset over the ridge" in merged

    # External tags preserved; stale ai/... tag replaced with new tags.
    assert _extract_li_values(merged, NS_DIGIKAM, "TagsList", "Seq") == [
        "Travel/Italy",
        "ai/subjects/person",
        "ai/aesthetic_score/5",
    ]
    assert _extract_li_values(merged, NS_LR, "hierarchicalSubject", "Bag") == [
        "Travel|Italy",
        "ai|subjects|person",
        "ai|aesthetic_score|5",
    ]
    assert _extract_li_values(merged, NS_DC, "subject", "Bag") == [
        "Family",
        "ai/subjects/person",
        "ai/aesthetic_score/5",
    ]
    # Rating attribute replaced cleanly by element with no duplication.
    assert _extract_rating(merged) == (None, ["5"])

    # Overwrite=True replaces everything cleanly.
    overwritten = render_xmp_sidecar(
        record,
        example_taxonomy,
        options=XmpExportOptions(overwrite=True),
        existing_xml=existing_xmp,
    )
    assert "Travel/Italy" not in overwritten
    assert "darktable:xmp_version" not in overwritten
    assert _extract_li_values(overwritten, NS_DIGIKAM, "TagsList", "Seq") == [
        "ai/subjects/person",
        "ai/aesthetic_score/5",
    ]


def test_eligibility_filtering_and_sync_target(
    tmp_path: Path, example_taxonomy: TaxonomyConfig
) -> None:
    records = [
        _make_record(
            image_id=1,
            relative_path="a.jpg",
            status="classified",
            reviewed=True,
            effective={"subjects": {"answers": ["person"]}},
        ),
        _make_record(
            image_id=2,
            relative_path="b.jpg",
            status="classified",
            reviewed=False,
            effective={"subjects": {"answers": ["vehicle"]}},
        ),
        _make_record(
            image_id=3,
            relative_path="c.jpg",
            status="pending",
            reviewed=False,
            effective={"subjects": {"answers": ["food_or_drink"], "has_override": True}},
            manual_overrides=[
                {
                    "question_id": "subjects",
                    "answer_id": "food_or_drink",
                    "action": "set",
                }
            ],
        ),
        _make_record(image_id=4, relative_path="d.jpg", status="pending", reviewed=False),
        _make_record(image_id=5, relative_path="e.jpg", status="failed", reviewed=False),
    ]

    out_dir = tmp_path / "xmp_out"
    summary = write_xmp_sidecars(records, example_taxonomy, out_dir)
    assert summary.written == 3
    assert summary.skipped == 2
    assert (out_dir / "a.jpg.xmp").is_file()
    assert (out_dir / "b.jpg.xmp").is_file()
    assert (out_dir / "c.jpg.xmp").is_file()
    assert not (out_dir / "d.jpg.xmp").exists()
    assert not (out_dir / "e.jpg.xmp").exists()

    # Re-running merges all 3 existing files.
    target = XmpSidecarSyncTarget(
        out_dir,
        example_taxonomy,
        options=XmpExportOptions(only_reviewed=True),
    )
    sync_res = target.sync(records)
    assert sync_res.synced == 1
    assert sync_res.skipped == 4
    assert sync_res.errors == []

    # ZIP export returns only eligible files.
    zip_bytes, zip_summary = export_to_xmp_zip(records, example_taxonomy)
    assert zip_summary.written == 3
    assert zip_summary.skipped == 2
    import io

    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        assert sorted(zf.namelist()) == ["a.jpg.xmp", "b.jpg.xmp", "c.jpg.xmp"]


def test_scan_ignores_xmp_sidecar_files(
    tmp_path: Path, sample_images_dir: Path, example_taxonomy: TaxonomyConfig
) -> None:
    (sample_images_dir / "cat.png.xmp").write_text("<x:xmpmeta/>", encoding="utf-8")
    (sample_images_dir / "trips" / "mountain.jpg.xmp").write_text("<x:xmpmeta/>", encoding="utf-8")
    engine = create_db_engine(f"sqlite:///{tmp_path / 'scan.db'}")
    init_db(engine)
    sf = create_session_factory(engine)
    service = PipelineService(
        session_factory=sf,
        source=LocalFilesystemSource(sample_images_dir),
        backend=MockClassifierBackend(),
        taxonomy_provider=lambda: example_taxonomy,
        thumbnail_dir=tmp_path / "thumbs",
    )
    summary = service.scan_images()
    assert summary.total_found == 2
    assert summary.created == 2
    assert summary.failed == 0


def test_cli_export_xmp_modes(
    tmp_path: Path,
    sample_images_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_dir = tmp_path / "data"
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    monkeypatch.setenv("THUMBNAIL_DIR", str(tmp_path / "thumbs"))
    monkeypatch.setenv("IMAGES_DIR", str(sample_images_dir))
    monkeypatch.setenv("TAXONOMY_PATH", str(EXAMPLE_TAXONOMY_PATH))
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("HOST_IMAGES_DIR", raising=False)

    # Populate DB directly via pipeline using MockClassifierBackend.
    from image_classifier.config import Settings

    settings = Settings(images_dir=sample_images_dir, taxonomy_path=EXAMPLE_TAXONOMY_PATH)
    engine = create_db_engine(settings.resolved_database_url)
    init_db(engine)
    sf = create_session_factory(engine)
    tax = load_taxonomy(EXAMPLE_TAXONOMY_PATH)
    pipeline = PipelineService(
        session_factory=sf,
        source=LocalFilesystemSource(sample_images_dir),
        backend=MockClassifierBackend(),
        taxonomy_provider=lambda: tax,
        thumbnail_dir=tmp_path / "thumbs",
    )
    pipeline.scan_images()
    pipeline.classify_batch(mode="new_only")

    # 1. Invalid combinations return exit code 2.
    assert cli_main(["export", "--format", "xmp"]) == 2
    assert (
        cli_main(
            [
                "export",
                "--format",
                "xmp",
                "--in-place",
                "--output",
                str(tmp_path / "out"),
            ]
        )
        == 2
    )

    # 2. --output <dir>
    out_dir = tmp_path / "dir_out"
    assert cli_main(["export", "--format", "xmp", "--output", str(out_dir)]) == 0
    assert (out_dir / "cat.png.xmp").is_file()
    assert (out_dir / "trips" / "mountain.jpg.xmp").is_file()

    # 3. --output <file.zip>
    out_zip = tmp_path / "archive.zip"
    assert (
        cli_main(
            [
                "export",
                "--format",
                "xmp",
                "--output",
                str(out_zip),
                "--tag-prefix",
                "clf",
                "--no-rating",
            ]
        )
        == 0
    )
    with zipfile.ZipFile(out_zip, "r") as zf:
        assert sorted(zf.namelist()) == ["cat.png.xmp", "trips/mountain.jpg.xmp"]
        xml_text = zf.read("cat.png.xmp").decode("utf-8")
        assert "clf/subjects/" in xml_text
        assert _extract_rating(xml_text) == (None, [])

    # 4. --in-place
    assert cli_main(["export", "--format", "xmp", "--in-place"]) == 0
    assert (sample_images_dir / "cat.png.xmp").is_file()
    assert (sample_images_dir / "trips" / "mountain.jpg.xmp").is_file()
