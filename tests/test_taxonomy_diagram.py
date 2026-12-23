"""Offline tests for pure-schema Mermaid diagram generation, API endpoint, and CLI."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from conftest import EXAMPLE_TAXONOMY_PATH, MockClassifierBackend
from image_classifier.api.app import create_app
from image_classifier.cli import main as cli_main
from image_classifier.config import Settings
from image_classifier.taxonomy import TaxonomyConfig, load_taxonomy
from image_classifier.taxonomy_diagram import render_taxonomy_mermaid


def test_example_taxonomy_mermaid_lr_td_and_no_prose() -> None:
    taxonomy = load_taxonomy(EXAMPLE_TAXONOMY_PATH)
    lr = render_taxonomy_mermaid(taxonomy, direction="LR")
    assert lr.startswith("flowchart LR\n")
    assert "q_subjects[" in lr
    assert "q_nudity_exposure_score[" in lr
    assert "person" in lr
    assert "pet_or_animal" in lr
    assert "1, 2, 3, 4, 5" in lr
    assert 'q_subjects -->|"in: person"| q_nudity_exposure_score' in lr
    # Prose descriptions must NOT leak into the short-class diagram.
    assert "One or more people or human faces" not in lr
    assert "Rate the overall level of skin exposure" not in lr
    # No raw HTML tags in labels.
    assert "<br" not in lr
    assert "<b>" not in lr

    td = render_taxonomy_mermaid(taxonomy, direction="TD")
    assert td.startswith("flowchart TD\n")


def test_relations_only_and_fenced_modes() -> None:
    taxonomy = load_taxonomy(EXAMPLE_TAXONOMY_PATH)
    rel = render_taxonomy_mermaid(taxonomy, direction="LR", relations_only=True)
    assert "q_subjects[" in rel
    assert "q_nudity_exposure_score[" in rel
    for standalone in (
        "q_scene_type[",
        "q_lighting[",
        "q_moods[",
        "q_is_blurry_or_unusable[",
        "q_aesthetic_score[",
    ):
        assert standalone not in rel

    fenced = render_taxonomy_mermaid(taxonomy, direction="TD", relations_only=True, fenced=True)
    assert fenced.startswith(f"# {taxonomy.name} (v{taxonomy.version})\n\n```mermaid\nflowchart TD")
    assert fenced.rstrip().endswith("```")


def test_relations_only_empty_placeholder() -> None:
    no_rel_tax = TaxonomyConfig.model_validate(
        {
            "version": "1.0",
            "name": "Flat",
            "questions": [
                {
                    "id": "scene",
                    "type": "choice",
                    "instructions": "Pick scene.",
                    "options": {"in": "Indoor", "out": "Outdoor"},
                }
            ],
        }
    )
    rendered = render_taxonomy_mermaid(no_rel_tax, relations_only=True)
    assert 'empty["No conditional \'when\' relations defined"]' in rendered


def test_compound_gates_single_parent_not_and_default_answer() -> None:
    raw = """
version: "1.0"
name: "Compound"
questions:
  - id: subjects
    type: multilabel
    instructions: "Subjects"
    options:
      person: "Person"
      dog: "Dog"
  - id: blurry
    type: boolean
    instructions: "Blurry?"
  - id: quality
    type: score
    instructions: "Quality?"
    options:
      "1": "Bad"
      "2": "Mid"
      "3": "Good"
  - id: end
    type: choice
    instructions: "Reserved keyword id test"
    when:
      not:
        question: blurry
        equals: true
    options:
      ok: "OK"
      bad: "Bad"
  - id: portrait_ok
    type: boolean
    default_answer: false
    when:
      all:
        - question: subjects
          in: [person]
        - question: quality
          gte: 2
    instructions: "Good portrait?"
  - id: alert_any
    type: boolean
    when:
      any:
        - question: subjects
          in: [dog]
        - question: blurry
          equals: true
    instructions: "Alert?"
  - id: negated_multi
    type: boolean
    when:
      not:
        all:
          - question: subjects
            in: [person]
          - question: blurry
            equals: true
    instructions: "Negated multi?"
"""
    taxonomy = TaxonomyConfig.model_validate(yaml.safe_load(raw))
    mmd = render_taxonomy_mermaid(taxonomy, direction="LR")
    # Reserved keyword IDs are safely prefixed.
    assert 'q_end["end [choice]' in mmd
    # Single-parent NOT uses direct labeled edge without a gate node.
    assert 'q_blurry -->|"NOT (= true)"| q_end' in mmd
    # Multi-parent AND, OR, and NOT emit diamond gate nodes.
    assert '{"AND"}' in mmd
    assert '{"OR"}' in mmd
    assert '{"NOT"}' in mmd
    assert "default: false" in mmd
    assert 'q_quality -->|">= 2"|' in mmd


def test_invalid_direction_raises_value_error() -> None:
    taxonomy = load_taxonomy(EXAMPLE_TAXONOMY_PATH)
    with pytest.raises(ValueError, match="Unsupported diagram direction"):
        render_taxonomy_mermaid(taxonomy, direction="RL")  # type: ignore[arg-type]


def test_api_taxonomy_mermaid_endpoint(tmp_path: Path, sample_images_dir: Path) -> None:
    cfg = Settings(
        images_dir=sample_images_dir,
        taxonomy_path=EXAMPLE_TAXONOMY_PATH,
        database_url=f"sqlite:///{tmp_path / 'mermaid.db'}",
        thumbnail_dir=tmp_path / "thumbs",
        frontend_dist_dir=tmp_path / "none",
    )
    app = create_app(settings=cfg, backend=MockClassifierBackend())

    with TestClient(app) as client:
        resp_mmd = client.get("/api/taxonomy/mermaid")
        assert resp_mmd.status_code == 200
        assert resp_mmd.headers["content-type"].startswith("text/plain")
        assert "flowchart LR" in resp_mmd.text
        assert "content-disposition" not in resp_mmd.headers

        resp_md = client.get(
            "/api/taxonomy/mermaid",
            params={
                "direction": "TD",
                "relations_only": "true",
                "format": "md",
                "download": "true",
            },
        )
        assert resp_md.status_code == 200
        assert resp_md.headers["content-type"].startswith("text/markdown")
        assert 'filename="taxonomy.md"' in resp_md.headers["content-disposition"]
        assert "```mermaid\nflowchart TD" in resp_md.text
        assert "q_scene_type[" not in resp_md.text

        resp_bad = client.get("/api/taxonomy/mermaid", params={"direction": "RL"})
        assert resp_bad.status_code == 422


def test_cli_taxonomy_mermaid_stdout_and_file(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_stdout = cli_main(
        [
            "taxonomy-mermaid",
            "--config",
            str(EXAMPLE_TAXONOMY_PATH),
            "--relations-only",
        ]
    )
    assert exit_stdout == 0
    stdout_text = capsys.readouterr().out
    assert "flowchart LR" in stdout_text
    assert 'q_subjects -->|"in: person"| q_nudity_exposure_score' in stdout_text

    out_file = tmp_path / "nested" / "taxonomy.md"
    exit_file = cli_main(
        [
            "taxonomy-mermaid",
            "--config",
            str(EXAMPLE_TAXONOMY_PATH),
            "--direction",
            "TD",
            "--relations-only",
            "--fenced",
            "--output",
            str(out_file),
        ]
    )
    assert exit_file == 0
    assert out_file.is_file()
    content = out_file.read_text(encoding="utf-8")
    assert "```mermaid\nflowchart TD" in content
    assert "q_aesthetic_score[" not in content
