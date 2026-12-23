"""Tests for YAML taxonomy validation, hashing, and Clef-Flash compilation."""

from __future__ import annotations

from pathlib import Path

import pytest

from image_classifier.taxonomy import (
    QuestionType,
    TaxonomyConfig,
    compile_systemone_batches,
    load_taxonomy,
)


def test_example_taxonomy_loads_all_question_types(example_taxonomy: TaxonomyConfig) -> None:
    types = {q.type for q in example_taxonomy.questions}
    assert types == {
        QuestionType.MULTILABEL,
        QuestionType.CHOICE,
        QuestionType.BOOLEAN,
        QuestionType.SCORE,
    }
    assert len(example_taxonomy.content_hash) == 64


def test_duplicate_question_id_rejected(tmp_path: Path) -> None:
    yaml_path = tmp_path / "bad.yaml"
    yaml_path.write_text(
        """
questions:
  - id: scene
    type: boolean
    instructions: "Is this indoor?"
  - id: scene
    type: boolean
    instructions: "Duplicate id"
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate question id"):
        load_taxonomy(yaml_path)


def test_reserved_separator_rejected(tmp_path: Path) -> None:
    yaml_path = tmp_path / "bad_sep.yaml"
    yaml_path.write_text(
        """
questions:
  - id: foo__bar
    type: boolean
    instructions: "Should fail."
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="cannot contain '__'"):
        load_taxonomy(yaml_path)


def test_compile_batches_chunks_large_taxonomy(example_taxonomy: TaxonomyConfig) -> None:
    batches = compile_systemone_batches(example_taxonomy, max_questions=5)
    assert len(batches) > 1
    assert all(len(batch.questions) <= 5 for batch in batches)

    all_keys = {k for b in batches for k in b.questions}
    assert "subjects__person" in all_keys
    assert "scene_type" in all_keys
    assert "is_blurry_or_unusable" in all_keys
    assert "aesthetic_score" in all_keys


def test_taxonomy_hash_changes_on_schema_edit(tmp_path: Path) -> None:
    yaml_path = tmp_path / "t.yaml"
    content_a = """
questions:
  - id: blurry
    type: boolean
    instructions: "Is the photo blurry?"
"""
    content_b = """
questions:
  - id: blurry
    type: boolean
    instructions: "Is the photo out of focus?"
"""
    yaml_path.write_text(content_a, encoding="utf-8")
    tax_a = load_taxonomy(yaml_path)
    yaml_path.write_text(content_b, encoding="utf-8")
    tax_b = load_taxonomy(yaml_path)
    assert tax_a.content_hash != tax_b.content_hash


def test_xmp_fields_excluded_from_taxonomy_hash(tmp_path: Path) -> None:
    yaml_path = tmp_path / "xmp_hash.yaml"
    yaml_a = """
questions:
  - id: subjects
    type: multilabel
    instructions: "Select visible subjects."
    options:
      person: "A person is visible."
  - id: quality
    type: score
    instructions: "Rate quality."
    options:
      "1": "Poor"
      "5": "Great"
"""
    yaml_b = """
questions:
  - id: subjects
    type: multilabel
    instructions: "Select visible subjects."
    xmp_export: false
    options:
      person: "A person is visible."
  - id: quality
    type: score
    instructions: "Rate quality."
    xmp_rating: true
    options:
      "1": "Poor"
      "5": "Great"
"""
    yaml_path.write_text(yaml_a, encoding="utf-8")
    tax_a = load_taxonomy(yaml_path)
    yaml_path.write_text(yaml_b, encoding="utf-8")
    tax_b = load_taxonomy(yaml_path)
    assert tax_a.content_hash == tax_b.content_hash
    assert tax_b.get_question("subjects").xmp_export is False  # type: ignore[union-attr]
    assert tax_b.get_question("quality").xmp_rating is True  # type: ignore[union-attr]


def test_xmp_rating_on_non_score_rejected(tmp_path: Path) -> None:
    yaml_path = tmp_path / "bad_rating.yaml"
    yaml_path.write_text(
        """
questions:
  - id: blurry
    type: boolean
    instructions: "Is it blurry?"
    xmp_rating: true
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="xmp_rating=true"):
        load_taxonomy(yaml_path)
