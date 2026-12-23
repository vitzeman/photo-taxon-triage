"""Immich-compatible XMP sidecar renderer, non-destructive XML merger, ZIP, and disk writers."""

from __future__ import annotations

import io
import zipfile
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from xml.etree import ElementTree as ET

from image_classifier.sync.base import ExportRecord, SyncResult, SyncTarget
from image_classifier.taxonomy import QuestionType, TaxonomyConfig

NS_X = "adobe:ns:meta/"
NS_RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
NS_XMP = "http://ns.adobe.com/xap/1.0/"
NS_DIGIKAM = "http://www.digikam.org/ns/1.0/"
NS_LR = "http://ns.adobe.com/lightroom/1.0/"
NS_DC = "http://purl.org/dc/elements/1.1/"

_STANDARD_NAMESPACES: dict[str, str] = {
    "x": NS_X,
    "rdf": NS_RDF,
    "xmp": NS_XMP,
    "digiKam": NS_DIGIKAM,
    "lr": NS_LR,
    "dc": NS_DC,
}
_STANDARD_PREFIXES: frozenset[str] = frozenset(_STANDARD_NAMESPACES.keys())
_STANDARD_URIS: frozenset[str] = frozenset(_STANDARD_NAMESPACES.values())

for _prefix, _uri in _STANDARD_NAMESPACES.items():
    ET.register_namespace(_prefix, _uri)

_XMPMETA_TAG = f"{{{NS_X}}}xmpmeta"
_RDF_TAG = f"{{{NS_RDF}}}RDF"
_DESC_TAG = f"{{{NS_RDF}}}Description"
_ABOUT_ATTR = f"{{{NS_RDF}}}about"
_SEQ_TAG = f"{{{NS_RDF}}}Seq"
_BAG_TAG = f"{{{NS_RDF}}}Bag"
_LI_TAG = f"{{{NS_RDF}}}li"
_RATING_TAG = f"{{{NS_XMP}}}Rating"
_DIGIKAM_TAGS_TAG = f"{{{NS_DIGIKAM}}}TagsList"
_LR_HIER_TAG = f"{{{NS_LR}}}hierarchicalSubject"
_DC_SUBJECT_TAG = f"{{{NS_DC}}}subject"

_TAG_CONTAINERS: tuple[tuple[str, str, str], ...] = (
    (_DIGIKAM_TAGS_TAG, _SEQ_TAG, "/"),
    (_LR_HIER_TAG, _BAG_TAG, "|"),
    (_DC_SUBJECT_TAG, _BAG_TAG, "/"),
)

_XPACKET_HEADER = '<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>'
_XPACKET_FOOTER = '<?xpacket end="w"?>'


@dataclass(frozen=True)
class XmpExportOptions:
    """Configuration controlling XMP sidecar generation and merge behavior."""

    tag_prefix: str = "ai"
    only_reviewed: bool = False
    include_rating: bool = True
    overwrite: bool = False


@dataclass(frozen=True)
class XmpWriteSummary:
    """Counters returned after exporting a batch of XMP sidecar files."""

    total_candidates: int = 0
    written: int = 0
    merged: int = 0
    overwritten: int = 0
    skipped: int = 0
    errors: list[dict[str, str]] = field(default_factory=list)


def normalize_tag_prefix(raw: str) -> str:
    """Validate and normalize a hierarchical XMP tag prefix.

    Leading/trailing slashes and redundant separators are collapsed. An empty string is
    permitted and disables the root prefix.
    """
    if "|" in raw or any(ch in raw for ch in ("\r", "\n", "\x00")):
        raise ValueError("tag_prefix cannot contain '|' or control characters.")
    parts = [part.strip() for part in raw.strip().split("/") if part.strip()]
    return "/".join(parts)


def xmp_sidecar_relpath(image_relative_path: str) -> str:
    """Return Immich's preferred sidecar path (``<filename>.<ext>.xmp``)."""
    return f"{image_relative_path}.xmp"


def is_record_eligible_for_xmp(record: ExportRecord, options: XmpExportOptions) -> bool:
    """Return whether a record should produce an ``.xmp`` sidecar under ``options``."""
    if record.status == "missing":
        return False
    if options.only_reviewed and not record.reviewed:
        return False
    return (
        record.status == "classified"
        or bool(record.manual_overrides)
        or any(bool(entry.get("has_override")) for entry in record.effective.values())
    )


def _parse_star_rating(value: str | None) -> int | None:
    """Parse an integer rating strictly in ``1..5``."""
    if value is None:
        return None
    stripped = value.strip()
    if stripped.isdigit():
        num = int(stripped)
        if 1 <= num <= 5:
            return num
    return None


def extract_xmp_metadata(
    record: ExportRecord,
    taxonomy: TaxonomyConfig,
    options: XmpExportOptions,
) -> tuple[list[list[str]], int | None]:
    """Extract hierarchical tag segments and optional 1–5 star rating for ``record``."""
    normalized_prefix = normalize_tag_prefix(options.tag_prefix)
    prefix_parts = [p for p in normalized_prefix.split("/") if p]

    tag_paths: list[list[str]] = []
    seen_paths: set[tuple[str, ...]] = set()

    for question in taxonomy.questions:
        if not question.xmp_export:
            continue
        eff = record.effective.get(question.id)
        answers = eff.get("answers", []) if eff else []
        if question.type in {QuestionType.MULTILABEL, QuestionType.CHOICE, QuestionType.SCORE}:
            for ans_id in answers:
                segments = [*prefix_parts, question.id, str(ans_id)]
                key = tuple(segments)
                if key not in seen_paths:
                    seen_paths.add(key)
                    tag_paths.append(segments)
        elif question.type == QuestionType.BOOLEAN:
            if "true" in answers:
                segments = [*prefix_parts, question.id]
                key = tuple(segments)
                if key not in seen_paths:
                    seen_paths.add(key)
                    tag_paths.append(segments)

    rating: int | None = None
    if options.include_rating:
        explicit_questions = [
            q
            for q in taxonomy.questions
            if q.type == QuestionType.SCORE and q.xmp_export and q.xmp_rating is True
        ]
        if explicit_questions:
            target_q = explicit_questions[0]
            eff = record.effective.get(target_q.id)
            answers = eff.get("answers", []) if eff else []
            if answers:
                rating = _parse_star_rating(str(answers[0]))
        else:
            for q in taxonomy.questions:
                if q.type != QuestionType.SCORE or not q.xmp_export or q.xmp_rating is False:
                    continue
                if q.options and all(_parse_star_rating(opt.id) is not None for opt in q.options):
                    eff = record.effective.get(q.id)
                    answers = eff.get("answers", []) if eff else []
                    if answers:
                        rating = _parse_star_rating(str(answers[0]))
                    break

    return tag_paths, rating


def _register_existing_namespaces(existing_xml: str) -> None:
    """Register non-standard namespace prefixes from existing XMP XML to preserve them."""
    try:
        for _event, (prefix, uri) in ET.iterparse(
            io.StringIO(existing_xml), events=("start-ns",)
        ):
            if (
                prefix
                and uri
                and prefix not in _STANDARD_PREFIXES
                and uri not in _STANDARD_URIS
            ):
                ET.register_namespace(prefix, uri)
    except ET.ParseError:
        # Let ET.fromstring raise the parse error cleanly in the caller.
        return


def _make_managed_tag_predicate(
    prefix_parts: list[str],
    taxonomy: TaxonomyConfig,
    delim: str,
):
    """Return a predicate identifying tags owned by this classifier for ``delim``."""
    if prefix_parts:
        prefix_str = delim.join(prefix_parts)
        prefix_with_delim = f"{prefix_str}{delim}"
        return lambda tag: tag == prefix_str or tag.startswith(prefix_with_delim)

    all_qids = [q.id for q in taxonomy.questions]
    bool_qids = {q.id for q in taxonomy.questions if q.type == QuestionType.BOOLEAN}
    return lambda tag: (
        tag in bool_qids or any(tag.startswith(f"{qid}{delim}") for qid in all_qids)
    )


def _create_empty_xmpmeta() -> tuple[ET.Element, ET.Element, ET.Element]:
    """Create a fresh ``x:xmpmeta`` containing one empty ``rdf:Description`` element."""
    xmpmeta = ET.Element(_XMPMETA_TAG)
    rdf = ET.SubElement(xmpmeta, _RDF_TAG)
    desc = ET.SubElement(rdf, _DESC_TAG, {_ABOUT_ATTR: ""})
    return xmpmeta, rdf, desc


def _parse_existing_xmp(existing_xml: str) -> tuple[ET.Element, ET.Element, list[ET.Element]]:
    """Parse an existing XMP XML string into ``(xmpmeta, rdf, descriptions)``."""
    _register_existing_namespaces(existing_xml)
    root = ET.fromstring(existing_xml)
    if root.tag == _XMPMETA_TAG:
        xmpmeta = root
        rdf = xmpmeta.find(_RDF_TAG)
        if rdf is None:
            rdf = ET.SubElement(xmpmeta, _RDF_TAG)
    elif root.tag == _RDF_TAG:
        xmpmeta = ET.Element(_XMPMETA_TAG)
        xmpmeta.append(root)
        rdf = root
    else:
        raise ValueError("Unsupported root element in existing XMP sidecar.")

    descriptions = rdf.findall(_DESC_TAG)
    if not descriptions:
        descriptions = [ET.SubElement(rdf, _DESC_TAG, {_ABOUT_ATTR: ""})]
    return xmpmeta, rdf, descriptions


def render_xmp_sidecar(
    record: ExportRecord,
    taxonomy: TaxonomyConfig,
    *,
    options: XmpExportOptions = XmpExportOptions(),
    existing_xml: str | None = None,
) -> str:
    """Render an Immich-compatible XMP sidecar XML string for ``record``.

    When ``existing_xml`` is provided and ``options.overwrite`` is ``False``, unmanaged
    elements, attributes, namespaces, and external tags are preserved while
    classifier-managed tags (and ``xmp:Rating`` when applicable) are replaced cleanly.
    """
    normalized_prefix = normalize_tag_prefix(options.tag_prefix)
    prefix_parts = [p for p in normalized_prefix.split("/") if p]
    tag_paths, rating = extract_xmp_metadata(record, taxonomy, options)

    merging = existing_xml is not None and not options.overwrite
    if merging:
        assert existing_xml is not None
        xmpmeta, _rdf, descriptions = _parse_existing_xmp(existing_xml)
        primary_desc = descriptions[0]
    else:
        xmpmeta, _rdf, primary_desc = _create_empty_xmpmeta()
        descriptions = [primary_desc]

    # Update rating cleanly without leaving duplicate attribute + element declarations.
    if options.include_rating and rating is not None:
        for desc in descriptions:
            desc.attrib.pop(_RATING_TAG, None)
            for existing_rating in list(desc.findall(_RATING_TAG)):
                desc.remove(existing_rating)
        rating_el = ET.SubElement(primary_desc, _RATING_TAG)
        rating_el.text = str(rating)

    # Merge or write all three tag containers.
    for container_tag, seq_or_bag_tag, delim in _TAG_CONTAINERS:
        new_tags = [delim.join(segments) for segments in tag_paths]
        if merging:
            is_managed = _make_managed_tag_predicate(prefix_parts, taxonomy, delim)
            preserved: list[str] = []
            for desc in descriptions:
                for container in list(desc.findall(container_tag)):
                    for li in container.iter(_LI_TAG):
                        if li.text:
                            text = li.text.strip()
                            if text and not is_managed(text):
                                preserved.append(text)
                    desc.remove(container)
            merged_tags = _dedupe_preserve_order([*preserved, *new_tags])
        else:
            merged_tags = _dedupe_preserve_order(new_tags)

        if merged_tags:
            container_el = ET.SubElement(primary_desc, container_tag)
            list_el = ET.SubElement(container_el, seq_or_bag_tag)
            for tag_value in merged_tags:
                li_el = ET.SubElement(list_el, _LI_TAG)
                li_el.text = tag_value

    ET.indent(xmpmeta, space="  ")
    body = ET.tostring(xmpmeta, encoding="unicode")
    return f"{_XPACKET_HEADER}\n{body}\n{_XPACKET_FOOTER}\n"


def _dedupe_preserve_order(items: Iterable[str]) -> list[str]:
    """Deduplicate strings while preserving first-seen order."""
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


def _read_existing_sidecar_if_safe(base_dir: Path, rel_xmp: str) -> str | None:
    """Read an existing sidecar file inside ``base_dir`` if it exists."""
    resolved_base = base_dir.resolve()
    candidate = (resolved_base / rel_xmp).resolve()
    if not candidate.is_relative_to(resolved_base):
        raise ValueError(f"Sidecar path '{rel_xmp}' escapes directory.")
    if not candidate.is_file():
        return None
    return candidate.read_text(encoding="utf-8")


def write_xmp_sidecars(
    records: Iterable[ExportRecord],
    taxonomy: TaxonomyConfig,
    output_dir: Path,
    *,
    options: XmpExportOptions = XmpExportOptions(),
    source_dir: Path | None = None,
) -> XmpWriteSummary:
    """Write ``.xmp`` sidecars mirroring relative image paths into ``output_dir``."""
    normalize_tag_prefix(options.tag_prefix)
    resolved_out = output_dir.resolve()
    resolved_src = source_dir.resolve() if source_dir is not None else None

    total_candidates = 0
    written = 0
    merged = 0
    overwritten = 0
    skipped = 0
    errors: list[dict[str, str]] = []

    for record in records:
        total_candidates += 1
        if not is_record_eligible_for_xmp(record, options):
            skipped += 1
            continue

        rel_xmp = xmp_sidecar_relpath(record.relative_path)
        dest_path = (resolved_out / rel_xmp).resolve()
        try:
            if not dest_path.is_relative_to(resolved_out):
                raise ValueError(f"Sidecar path '{rel_xmp}' escapes output directory.")

            existed_at_dest = dest_path.is_file()
            existing_xml: str | None = None
            if not options.overwrite:
                if existed_at_dest:
                    existing_xml = dest_path.read_text(encoding="utf-8")
                elif resolved_src is not None:
                    existing_xml = _read_existing_sidecar_if_safe(resolved_src, rel_xmp)

            xml_text = render_xmp_sidecar(
                record,
                taxonomy,
                options=options,
                existing_xml=existing_xml,
            )

            dest_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = dest_path.with_name(f".{dest_path.name}.tmp")
            try:
                tmp_path.write_text(xml_text, encoding="utf-8")
                tmp_path.replace(dest_path)
            except Exception:
                if tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)
                raise

            if existed_at_dest and options.overwrite:
                overwritten += 1
            elif existing_xml is not None and not options.overwrite:
                merged += 1
            else:
                written += 1
        except (OSError, ET.ParseError, ValueError) as exc:
            errors.append({"path": rel_xmp, "error": str(exc)})

    return XmpWriteSummary(
        total_candidates=total_candidates,
        written=written,
        merged=merged,
        overwritten=overwritten,
        skipped=skipped,
        errors=errors,
    )


def export_to_xmp_zip(
    records: Iterable[ExportRecord],
    taxonomy: TaxonomyConfig,
    *,
    options: XmpExportOptions = XmpExportOptions(),
    source_dir: Path | None = None,
) -> tuple[bytes, XmpWriteSummary]:
    """Build an in-memory ``.zip`` archive of Immich-compatible ``.xmp`` sidecar files."""
    normalize_tag_prefix(options.tag_prefix)
    resolved_src = source_dir.resolve() if source_dir is not None else None

    total_candidates = 0
    written = 0
    merged = 0
    skipped = 0
    errors: list[dict[str, str]] = []

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for record in records:
            total_candidates += 1
            if not is_record_eligible_for_xmp(record, options):
                skipped += 1
                continue

            rel_xmp = xmp_sidecar_relpath(record.relative_path)
            try:
                existing_xml: str | None = None
                if not options.overwrite and resolved_src is not None:
                    existing_xml = _read_existing_sidecar_if_safe(resolved_src, rel_xmp)

                xml_text = render_xmp_sidecar(
                    record,
                    taxonomy,
                    options=options,
                    existing_xml=existing_xml,
                )
                zf.writestr(rel_xmp, xml_text.encode("utf-8"))
                if existing_xml is not None and not options.overwrite:
                    merged += 1
                else:
                    written += 1
            except (OSError, ET.ParseError, ValueError) as exc:
                errors.append({"path": rel_xmp, "error": str(exc)})

    summary = XmpWriteSummary(
        total_candidates=total_candidates,
        written=written,
        merged=merged,
        overwritten=0,
        skipped=skipped,
        errors=errors,
    )
    return buffer.getvalue(), summary


class XmpSidecarSyncTarget(SyncTarget):
    """``SyncTarget`` implementation writing Immich-compatible ``.xmp`` sidecar files."""

    def __init__(
        self,
        output_dir: Path,
        taxonomy: TaxonomyConfig,
        *,
        options: XmpExportOptions = XmpExportOptions(),
        source_dir: Path | None = None,
    ) -> None:
        """Bind output directory, taxonomy, and XMP export options."""
        self.output_dir = output_dir
        self.taxonomy = taxonomy
        self.options = options
        self.source_dir = source_dir

    @property
    def name(self) -> str:
        """Return ``'xmp'`` as the sync target identifier."""
        return "xmp"

    def sync(self, records: Iterable[ExportRecord]) -> SyncResult:
        """Write or merge XMP sidecars for eligible records and return a ``SyncResult``."""
        summary = write_xmp_sidecars(
            records,
            self.taxonomy,
            self.output_dir,
            options=self.options,
            source_dir=self.source_dir,
        )
        return SyncResult(
            target=self.name,
            synced=summary.written + summary.merged + summary.overwritten,
            skipped=summary.skipped,
            errors=[f"{err['path']}: {err['error']}" for err in summary.errors],
        )
