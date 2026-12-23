"""Command-line interface for scanning, classifying, exporting, and serving the pipeline."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import uvicorn

from image_classifier.backends.ollama_clef import OllamaClefFlashBackend
from image_classifier.config import Settings
from image_classifier.db.repository import ImageRepository
from image_classifier.db.session import (
    create_db_engine,
    create_session_factory,
    init_db,
)
from image_classifier.pipeline.service import PipelineService
from image_classifier.sources.local import LocalFilesystemSource
from image_classifier.sync.export import build_export_record, export_to_csv, export_to_json
from image_classifier.sync.xmp import (
    XmpExportOptions,
    export_to_xmp_zip,
    normalize_tag_prefix,
    write_xmp_sidecars,
)
from image_classifier.taxonomy import compile_systemone_batches, load_taxonomy
from image_classifier.taxonomy_diagram import render_taxonomy_mermaid


def _build_pipeline(settings: Settings) -> tuple[PipelineService, object]:
    """Wire settings into a ready-to-use ``PipelineService`` and session factory."""
    taxonomy = load_taxonomy(settings.taxonomy_path)
    engine = create_db_engine(settings.resolved_database_url)
    init_db(engine)
    session_factory = create_session_factory(engine)
    source = LocalFilesystemSource(settings.images_dir)
    backend = OllamaClefFlashBackend(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model,
        timeout_seconds=settings.ollama_timeout_seconds,
        max_questions_per_request=settings.max_questions_per_request,
    )
    service = PipelineService(
        session_factory=session_factory,
        source=source,
        backend=backend,
        taxonomy_provider=lambda: taxonomy,
        thumbnail_dir=settings.thumbnail_dir,
        thumbnail_size=settings.thumbnail_size,
        max_inference_dim=settings.max_inference_dim,
    )
    return service, session_factory


def _cmd_validate_taxonomy(args: argparse.Namespace) -> int:
    """Validate a YAML taxonomy file and print compiled Clef-Flash batch stats."""
    settings = Settings()
    path = Path(args.config) if args.config else settings.taxonomy_path
    taxonomy = load_taxonomy(path)
    batches = compile_systemone_batches(taxonomy, max_questions=settings.max_questions_per_request)
    waves = taxonomy.execution_waves()
    compiled_total = sum(len(batch.questions) for batch in batches)
    print(f"Taxonomy OK: {taxonomy.name} (v{taxonomy.version})")
    print(f"Content hash: {taxonomy.content_hash[:12]}")
    print(
        f"Questions: {len(taxonomy.questions)} -> {compiled_total} SystemOne checks "
        f"in {len(batches)} batch(es), {len(waves)} wave(s)"
    )
    for question in taxonomy.questions:
        opt_count = len(question.options) if question.options else 2
        line = f"  - {question.id} [{question.type.value}] ({opt_count} options)"
        if question.when is not None:
            line += f" [when: {question.when.describe()}]"
            if question.default_answer is not None:
                line += f" default={question.default_answer}"
        print(line)
    return 0


def _cmd_scan(args: argparse.Namespace) -> int:
    """Scan the configured images directory and update the SQLite database."""
    settings = Settings()
    if args.images_dir:
        settings.images_dir = Path(args.images_dir)
    if args.config:
        settings.taxonomy_path = Path(args.config)
    if args.dataset:
        settings.dataset_name = args.dataset
    service, _ = _build_pipeline(settings)
    summary = service.scan_images(
        progress_cb=lambda path, total, done, _skip, fail: print(
            f"[{done + fail}/{total}] scanned {path}"
        )
    )
    print(
        f"Scan complete: found={summary.total_found}, created={summary.created}, "
        f"updated={summary.updated}, moved={summary.moved}, unchanged={summary.unchanged}, "
        f"missing={summary.missing_marked}, failed={summary.failed}"
    )
    return 0 if summary.failed == 0 else 1


def _cmd_classify(args: argparse.Namespace) -> int:
    """Classify images matching ``--mode`` using Ollama Clef-Flash."""
    settings = Settings()
    if args.images_dir:
        settings.images_dir = Path(args.images_dir)
    if args.config:
        settings.taxonomy_path = Path(args.config)
    if args.dataset:
        settings.dataset_name = args.dataset
    service, _ = _build_pipeline(settings)
    summary = service.classify_batch(
        mode=args.mode,
        question_ids=args.questions,
        progress_cb=lambda path, total, done, skip, fail: print(
            f"[{done + skip + fail}/{total}] classified {path}"
        ),
    )
    print(
        f"Classification complete: selected={summary.total_selected}, "
        f"processed={summary.processed}, skipped={summary.skipped}, failed={summary.failed}"
    )
    return 0 if summary.failed == 0 else 1


def _cmd_export(args: argparse.Namespace) -> int:
    """Export effective classifications to JSON, CSV, or Immich-compatible XMP sidecars."""
    settings = Settings()
    if args.images_dir:
        settings.images_dir = Path(args.images_dir)
    if args.config:
        settings.taxonomy_path = Path(args.config)
    if args.dataset:
        settings.dataset_name = args.dataset

    if args.format in {"json", "csv"}:
        if not args.output or args.in_place:
            print(
                f"Error: --format {args.format} requires --output <file> and cannot use "
                f"--in-place.",
                file=sys.stderr,
            )
            return 2
    else:  # xmp
        if bool(args.in_place) == bool(args.output):
            print(
                "Error: --format xmp requires exactly one of --in-place or --output <dir|.zip>.",
                file=sys.stderr,
            )
            return 2

    taxonomy = load_taxonomy(settings.taxonomy_path)
    engine = create_db_engine(settings.resolved_database_url)
    init_db(engine)
    session_factory = create_session_factory(engine)

    with session_factory() as session:
        repo = ImageRepository(session)
        rows = repo.list_all_for_export(taxonomy)
        records = [build_export_record(img, eff) for img, eff in rows]

    if args.format == "xmp":
        try:
            prefix = normalize_tag_prefix(args.tag_prefix)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2
        options = XmpExportOptions(
            tag_prefix=prefix,
            only_reviewed=args.reviewed_only,
            include_rating=not args.no_rating,
            overwrite=args.overwrite,
        )
        if args.in_place:
            target_dir = settings.images_dir.resolve()
            summary = write_xmp_sidecars(records, taxonomy, target_dir, options=options)
            print(
                f"XMP export to {target_dir}: written={summary.written}, "
                f"merged={summary.merged}, overwritten={summary.overwritten}, "
                f"skipped={summary.skipped}, failed={len(summary.errors)}"
            )
        else:
            output_path = Path(args.output)
            if output_path.suffix.lower() == ".zip":
                source_dir = settings.images_dir.resolve()
                zip_bytes, summary = export_to_xmp_zip(
                    records,
                    taxonomy,
                    options=options,
                    source_dir=source_dir if source_dir.is_dir() else None,
                )
                output_path.parent.mkdir(parents=True, exist_ok=True)
                output_path.write_bytes(zip_bytes)
                print(
                    f"XMP ZIP export to {output_path}: written={summary.written}, "
                    f"merged={summary.merged}, skipped={summary.skipped}, "
                    f"failed={len(summary.errors)}"
                )
            else:
                source_dir = settings.images_dir.resolve()
                summary = write_xmp_sidecars(
                    records,
                    taxonomy,
                    output_path,
                    options=options,
                    source_dir=source_dir if source_dir.is_dir() else None,
                )
                print(
                    f"XMP export to {output_path}: written={summary.written}, "
                    f"merged={summary.merged}, overwritten={summary.overwritten}, "
                    f"skipped={summary.skipped}, failed={len(summary.errors)}"
                )
        for err in summary.errors:
            print(f"  ERROR {err['path']}: {err['error']}", file=sys.stderr)
        return 0 if not summary.errors else 1

    content = (
        export_to_json(records, taxonomy)
        if args.format == "json"
        else export_to_csv(records, taxonomy)
    )
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(content, encoding="utf-8")
    print(f"Exported {len(records)} image(s) to {output_path}")
    return 0


def _cmd_taxonomy_mermaid(args: argparse.Namespace) -> int:
    """Export a YAML taxonomy as a pure-schema Mermaid flowchart without touching any DB."""
    settings = Settings()
    path = Path(args.config) if args.config else settings.taxonomy_path
    taxonomy = load_taxonomy(path)
    rendered = render_taxonomy_mermaid(
        taxonomy,
        direction=args.direction,
        relations_only=args.relations_only,
        fenced=args.fenced,
    )
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(rendered, encoding="utf-8")
        print(f"Wrote Mermaid diagram to {output_path}")
    else:
        print(rendered, end="")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    """Run the FastAPI server (and bundled React UI)."""
    if args.dataset:
        os.environ["DATASET_NAME"] = args.dataset
    settings = Settings()
    uvicorn.run(
        "image_classifier.api.app:create_app",
        factory=True,
        host=args.host or settings.host,
        port=args.port or settings.port,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="ptt",
        description=(
            "Photo Taxon Triage (PTT) — customizable closed-set multi-question "
            "image classification pipeline."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate-taxonomy", help="Validate a YAML taxonomy configuration.")
    p_val.add_argument("--config", help="Path to taxonomy YAML file.")
    p_val.set_defaults(func=_cmd_validate_taxonomy)

    p_mmd = sub.add_parser(
        "taxonomy-mermaid",
        help="Export a YAML taxonomy as a Mermaid flowchart (short class IDs & relations).",
    )
    p_mmd.add_argument("--config", help="Path to taxonomy YAML file.")
    p_mmd.add_argument(
        "--direction",
        choices=["LR", "TD"],
        default="LR",
        help="Flowchart layout direction (default: LR).",
    )
    p_mmd.add_argument(
        "--relations-only",
        action="store_true",
        help="Include only questions participating in 'when' relations.",
    )
    p_mmd.add_argument(
        "--fenced",
        action="store_true",
        help="Wrap output in Markdown with a ```mermaid code fence.",
    )
    p_mmd.add_argument("--output", help="Optional output file path (prints to stdout if omitted).")
    p_mmd.set_defaults(func=_cmd_taxonomy_mermaid)

    p_scan = sub.add_parser("scan", help="Scan images directory and refresh thumbnails/DB.")
    p_scan.add_argument("--images-dir", help="Override IMAGES_DIR.")
    p_scan.add_argument("--dataset", help="Override DATASET_NAME for isolated SQLite storage.")
    p_scan.add_argument("--config", help="Override TAXONOMY_PATH.")
    p_scan.set_defaults(func=_cmd_scan)

    p_cls = sub.add_parser("classify", help="Run Clef-Flash classification on selected images.")
    p_cls.add_argument(
        "--mode",
        default="new_only",
        choices=["new_only", "failed_only", "unreviewed", "taxonomy_changed", "all"],
        help="Selection mode for batch classification.",
    )
    p_cls.add_argument(
        "-q",
        "--question",
        action="append",
        dest="questions",
        default=None,
        help="Specific question ID to classify (repeatable; omit for all questions).",
    )
    p_cls.add_argument("--images-dir", help="Override IMAGES_DIR.")
    p_cls.add_argument("--dataset", help="Override DATASET_NAME for isolated SQLite storage.")
    p_cls.add_argument("--config", help="Override TAXONOMY_PATH.")
    p_cls.set_defaults(func=_cmd_classify)

    p_exp = sub.add_parser("export", help="Export effective classifications as JSON, CSV, or XMP.")
    p_exp.add_argument("--format", choices=["json", "csv", "xmp"], required=True)
    p_exp.add_argument(
        "--output",
        required=False,
        help="Output file path (for json/csv or xmp .zip) or output directory (for xmp).",
    )
    p_exp.add_argument(
        "--in-place",
        action="store_true",
        help="Write .xmp sidecars directly next to source images in IMAGES_DIR.",
    )
    p_exp.add_argument("--images-dir", help="Override IMAGES_DIR.")
    p_exp.add_argument("--dataset", help="Override DATASET_NAME for isolated SQLite storage.")
    p_exp.add_argument("--config", help="Override TAXONOMY_PATH.")
    p_exp.add_argument(
        "--tag-prefix",
        default="ai",
        help="Root tag prefix for XMP hierarchical tags (default: 'ai'; use '' for none).",
    )
    p_exp.add_argument(
        "--reviewed-only",
        action="store_true",
        help="Export only human-reviewed images when generating XMP sidecars.",
    )
    p_exp.add_argument(
        "--no-rating",
        action="store_true",
        help="Omit <xmp:Rating> star ratings from XMP sidecars.",
    )
    p_exp.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing .xmp files instead of merging XML.",
    )
    p_exp.set_defaults(func=_cmd_export)

    p_srv = sub.add_parser("serve", help="Start the FastAPI web server.")
    p_srv.add_argument("--host", help="Bind host.")
    p_srv.add_argument("--port", type=int, help="Bind port.")
    p_srv.add_argument("--dataset", help="Override DATASET_NAME for isolated SQLite storage.")
    p_srv.set_defaults(func=_cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint invoked by the ``ptt`` (or ``image-classifier``) script."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
