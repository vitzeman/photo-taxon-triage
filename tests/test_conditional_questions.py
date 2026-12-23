"""Comprehensive offline tests for conditional follow-up questions across all layers."""

from __future__ import annotations

import asyncio
import csv
import io
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from conftest import EXAMPLE_TAXONOMY_PATH, MockClassifierBackend
from image_classifier import (
    AsyncClefClient,
    BoolQuestion,
    ChoiceQuestion,
    ClefClient,
    MultiLabelQuestion,
    ScoreQuestion,
    SkippedAnswer,
)
from image_classifier.api.app import create_app
from image_classifier.backends.base import AnswerPrediction
from image_classifier.config import Settings
from image_classifier.db.models import ManualOverride
from image_classifier.db.repository import ImageRepository
from image_classifier.db.session import create_db_engine, create_session_factory, init_db
from image_classifier.pipeline.service import PipelineService
from image_classifier.sources.local import LocalFilesystemSource
from image_classifier.taxonomy import (
    SKIPPED_FILTER_VALUE,
    ConditionSpec,
    QuestionType,
    TaxonomyConfig,
    compute_question_hash,
    load_taxonomy,
)


def _write_yaml(path: Path, text: str) -> TaxonomyConfig:
    path.write_text(text, encoding="utf-8")
    return load_taxonomy(path)


class DynamicMockBackend(MockClassifierBackend):
    """Mock backend returning configurable per-question answers and recording wave calls."""

    def __init__(self, answers_by_q: dict[str, list[str]] | None = None) -> None:
        super().__init__()
        self.answers_by_q = answers_by_q or {}
        self.requested_waves: list[list[str]] = []
        self.seen_state_prompts: list[str] = []

    def classify_image(
        self,
        image_base64: str,
        taxonomy: TaxonomyConfig,
    ) -> list[AnswerPrediction]:
        self.calls += 1
        assert len(image_base64) > 0
        self.requested_waves.append([q.id for q in taxonomy.questions])
        self.seen_state_prompts.append(taxonomy.state_prompt)
        preds: list[AnswerPrediction] = []
        for q in taxonomy.questions:
            override = self.answers_by_q.get(q.id)
            if q.type == QuestionType.MULTILABEL:
                chosen = set(override) if override is not None else {q.options[0].id}
                for opt in q.options:
                    is_on = opt.id in chosen
                    prob = 0.9 if is_on else 0.1
                    preds.append(
                        AnswerPrediction(
                            question_id=q.id,
                            question_type=q.type.value,
                            answer_id=opt.id,
                            probability=prob,
                            confidence=0.9,
                            is_predicted=is_on,
                        )
                    )
            elif q.type in {QuestionType.CHOICE, QuestionType.SCORE}:
                chosen_id = override[0] if override else q.options[0].id
                for opt in q.options:
                    is_on = opt.id == chosen_id
                    preds.append(
                        AnswerPrediction(
                            question_id=q.id,
                            question_type=q.type.value,
                            answer_id=opt.id,
                            probability=0.85 if is_on else 0.05,
                            confidence=0.85,
                            is_predicted=is_on,
                        )
                    )
            else:  # BOOLEAN
                is_true = (override[0] == "true") if override else False
                prob = 0.9 if is_true else 0.1
                preds.append(
                    AnswerPrediction(
                        question_id=q.id,
                        question_type=q.type.value,
                        answer_id="true",
                        probability=prob,
                        confidence=0.9,
                        is_predicted=is_true,
                    )
                )
        return preds


def test_condition_operators_and_coercion() -> None:
    answers = {
        "subjects": ["person", "food"],
        "scene": ["outdoor_nature"],
        "blurry": ["false"],
        "score": ["4"],
    }
    assert ConditionSpec.model_validate({"question": "scene", "equals": "outdoor_nature"}).evaluate(
        answers
    )
    assert ConditionSpec.model_validate({"question": "blurry", "equals": False}).evaluate(answers)
    assert ConditionSpec.model_validate({"question": "blurry", "not_equals": True}).evaluate(
        answers
    )
    assert ConditionSpec.model_validate({"question": "subjects", "in": ["dog", "person"]}).evaluate(
        answers
    )
    assert ConditionSpec.model_validate(
        {"question": "subjects", "not_in": ["vehicle", "dog"]}
    ).evaluate(answers)
    assert ConditionSpec.model_validate(
        {"question": "subjects", "contains_all": ["person", "food"]}
    ).evaluate(answers)
    assert not ConditionSpec.model_validate(
        {"question": "subjects", "contains_all": ["person", "vehicle"]}
    ).evaluate(answers)
    assert ConditionSpec.model_validate({"question": "score", "gte": 4}).evaluate(answers)
    assert not ConditionSpec.model_validate({"question": "score", "gt": 4}).evaluate(answers)
    assert ConditionSpec.model_validate({"question": "score", "lte": 4}).evaluate(answers)
    assert ConditionSpec.model_validate({"question": "score", "lt": 5}).evaluate(answers)

    # Compound all / any / not
    compound = ConditionSpec.model_validate(
        {
            "all": [
                {"question": "subjects", "in": ["person"]},
                {
                    "any": [
                        {"question": "score", "gte": 5},
                        {"question": "scene", "equals": "outdoor_nature"},
                    ]
                },
                {"not": {"question": "blurry", "equals": True}},
            ]
        }
    )
    assert compound.evaluate(answers)
    assert "AND" in compound.describe()
    assert "OR" in compound.describe()
    assert "NOT" in compound.describe()


@pytest.mark.parametrize(
    "bad_yaml_suffix,expected_error",
    [
        (
            """
  - id: child
    type: boolean
    when:
      question: nonexistent
      equals: true
    instructions: "Bad ref"
""",
            "unknown question",
        ),
        (
            """
  - id: child
    type: boolean
    when:
      question: child
      equals: true
    instructions: "Self dep"
""",
            "cannot depend on itself",
        ),
        (
            """
  - id: child
    type: boolean
    when:
      question: subjects
      in: [unknown_opt]
    instructions: "Bad option"
""",
            "unknown answer",
        ),
        (
            """
  - id: child
    type: boolean
    when:
      question: scene
      gte: 2
    instructions: "Numeric on choice"
""",
            "score",
        ),
        (
            """
  - id: child
    type: boolean
    default_answer: false
    instructions: "Default without when"
""",
            "without a 'when' condition",
        ),
        (
            """
  - id: child
    type: choice
    when:
      question: subjects
      in: [person]
    default_answer: bad_choice
    instructions: "Bad default"
    options:
      a: "A"
      b: "B"
""",
            "default_answer must be one of",
        ),
        (
            """
  - id: cycle_a
    type: boolean
    when:
      question: cycle_b
      equals: true
    instructions: "A"
  - id: cycle_b
    type: boolean
    when:
      question: cycle_a
      equals: true
    instructions: "B"
""",
            "Circular 'when' dependency",
        ),
        (
            """
  - id: c1
    type: boolean
    when:
      question: c3
      equals: true
    instructions: "1"
  - id: c2
    type: boolean
    when:
      question: c1
      equals: true
    instructions: "2"
  - id: c3
    type: boolean
    when:
      question: c2
      equals: true
    instructions: "3"
""",
            "Circular 'when' dependency",
        ),
    ],
)
def test_taxonomy_validation_rejects_invalid_conditions(
    bad_yaml_suffix: str,
    expected_error: str,
) -> None:
    base = """
version: "1.0"
name: "Test"
questions:
  - id: subjects
    type: multilabel
    instructions: "Subjects"
    options:
      person: "Person"
      pet: "Pet"
  - id: scene
    type: choice
    instructions: "Scene"
    options:
      indoor: "Indoor"
      outdoor: "Outdoor"
"""
    import yaml

    with pytest.raises(ValueError, match=expected_error):
        TaxonomyConfig.model_validate(yaml.safe_load(base + bad_yaml_suffix))


def test_execution_waves_and_hash_sensitivity(tmp_path: Path) -> None:
    tax_yaml = """
version: "1.0"
name: "Waves"
state_prompt: "Inspect."
questions:
  - id: grand_child
    type: boolean
    when:
      question: child
      equals: high
    instructions: "Grandchild?"
  - id: root
    type: multilabel
    instructions: "Root?"
    options:
      person: "Person"
      car: "Car"
  - id: child
    type: choice
    when:
      question: root
      in: [person]
    instructions: "Child?"
    options:
      low: "Low"
      high: "High"
"""
    tax_v1 = _write_yaml(tmp_path / "waves.yaml", tax_yaml)
    assert [[q.id for q in w] for w in tax_v1.execution_waves()] == [
        ["root"],
        ["child"],
        ["grand_child"],
    ]

    # Hash changes when `when` changes.
    tax_v2 = _write_yaml(
        tmp_path / "waves2.yaml",
        tax_yaml.replace("in: [person]", "in: [car]"),
    )
    h1 = tax_v1.question_hashes()
    h2 = tax_v2.question_hashes()
    assert h1["root"] == h2["root"]
    assert h1["child"] != h2["child"]

    # Unconditional question hash ignores missing `when`/`default_answer`.
    root_q = tax_v1.get_question("root")
    assert root_q is not None
    expected_root_hash = compute_question_hash(
        root_q,
        default_threshold=tax_v1.default_threshold,
        state_prompt=tax_v1.state_prompt,
    )
    assert expected_root_hash == h1["root"]


def test_pipeline_wave_execution_skip_and_multihop_default(
    tmp_path: Path,
    sample_images_dir: Path,
) -> None:
    yaml_text = """
version: "1.0"
name: "Conditional Pipeline"
state_prompt: "Constant visual prompt."
questions:
  - id: subjects
    type: multilabel
    instructions: "Subjects?"
    options:
      person: "Person"
      pet: "Pet"
  - id: detail_score
    type: score
    when:
      question: subjects
      in: [person]
    default_answer: "1"
    instructions: "Score?"
    options:
      "1": "One"
      "2": "Two"
      "3": "Three"
  - id: follow_on_default
    type: boolean
    when:
      question: detail_score
      equals: "1"
    instructions: "Triggered when detail_score is 1 (including default)."
  - id: pure_skip
    type: boolean
    when:
      question: subjects
      in: [person]
    instructions: "Skipped without default."
"""
    tax = _write_yaml(tmp_path / "cond.yaml", yaml_text)
    engine = create_db_engine(f"sqlite:///{tmp_path / 'cond.db'}")
    init_db(engine)
    sf = create_session_factory(engine)
    backend = DynamicMockBackend(answers_by_q={"subjects": ["pet"], "follow_on_default": ["true"]})

    service = PipelineService(
        session_factory=sf,
        source=LocalFilesystemSource(sample_images_dir),
        backend=backend,
        taxonomy_provider=lambda: tax,
        thumbnail_dir=tmp_path / "thumbs",
    )
    service.scan_images()
    summary = service.classify_batch(mode="new_only")
    assert summary.processed == 2
    assert summary.failed == 0

    # Wave 1: subjects; Wave 2: skipped (0 calls for detail_score/pure_skip);
    # Wave 3: follow_on_default runs because detail_score defaulted to "1"!
    assert backend.requested_waves == [
        ["subjects"],
        ["follow_on_default"],
        ["subjects"],
        ["follow_on_default"],
    ]
    assert set(backend.seen_state_prompts) == {"Constant visual prompt."}

    with sf() as session:
        repo = ImageRepository(session)
        stats = repo.get_stats(tax)
        assert stats["classified"] == 2
        assert stats["pending"] == 0
        assert stats["question_missing_counts"]["detail_score"] == 0
        assert stats["question_missing_counts"]["pure_skip"] == 0
        assert stats["question_skipped_counts"]["detail_score"] == 2
        assert stats["question_skipped_counts"]["pure_skip"] == 2
        assert stats["question_skipped_counts"]["follow_on_default"] == 0

        listed = repo.list_images(
            filters=__import__(
                "image_classifier.db.repository", fromlist=["ImageFilterParams"]
            ).ImageFilterParams(question_id="pure_skip", answer_id=SKIPPED_FILTER_VALUE),
            taxonomy=tax,
        )
        assert listed.total == 2


def test_override_transitions_targeted_runs_api_and_exports(
    tmp_path: Path,
    sample_images_dir: Path,
) -> None:
    yaml_path = tmp_path / "taxonomy.yaml"
    _write_yaml(
        yaml_path,
        """
version: "1.0"
name: "Override Conditional"
state_prompt: "Inspect."
questions:
  - id: subjects
    type: multilabel
    instructions: "Subjects?"
    options:
      person: "Person"
      pet: "Pet"
  - id: exposure
    type: score
    when:
      question: subjects
      in: [person]
    instructions: "Exposure level?"
    options:
      "1": "Covered"
      "2": "Casual"
      "3": "High"
""",
    )
    data_dir = tmp_path / "data"
    cfg = Settings(
        data_dir=data_dir,
        images_dir=sample_images_dir,
        taxonomy_path=yaml_path,
        thumbnail_dir=data_dir / "thumbnails",
        frontend_dist_dir=tmp_path / "none",
    )
    backend = DynamicMockBackend(answers_by_q={"subjects": ["pet"], "exposure": ["2"]})
    app = create_app(settings=cfg, backend=backend)

    with TestClient(app) as client:
        # Taxonomy API exposes when_description
        tax_resp = client.get("/api/taxonomy").json()
        exp_q = next(q for q in tax_resp["questions"] if q["id"] == "exposure")
        assert exp_q["when"] == {"question": "subjects", "in": ["person"]}
        assert exp_q["when_description"] == "subjects: person"

        client.post("/api/jobs/scan")
        app.state.classifier.jobs.wait_for_idle(timeout=5.0)

        # Targeted child run on brand-new images auto-runs missing ancestor `subjects`.
        backend.requested_waves.clear()
        client.post("/api/jobs/classify", json={"mode": "new_only", "question_ids": ["exposure"]})
        app.state.classifier.jobs.wait_for_idle(timeout=5.0)
        assert backend.requested_waves == [["subjects"], ["subjects"]]

        imgs = client.get("/api/images").json()["items"]
        img_id = imgs[0]["id"]
        assert imgs[0]["status"] == "classified"
        assert imgs[0]["classifications"]["exposure"]["skipped"] is True

        # Gallery filter `__skipped__` returns both images.
        skipped_list = client.get(
            f"/api/images?question_id=exposure&answer_id={SKIPPED_FILTER_VALUE}"
        ).json()
        assert skipped_list["total"] == 2

        # Cannot manually override a currently skipped question (HTTP 400).
        bad_ovr = client.put(
            f"/api/images/{img_id}/overrides",
            json={"question_id": "exposure", "selected_answers": ["2"]},
        )
        assert bad_ovr.status_code == 400

        # Flip parent false -> true via override: status becomes pending (non-blocking!).
        flip_on = client.put(
            f"/api/images/{img_id}/overrides",
            json={"question_id": "subjects", "selected_answers": ["person"]},
        )
        assert flip_on.status_code == 200
        assert flip_on.json()["status"] == "pending"
        assert flip_on.json()["classifications"]["exposure"]["skipped"] is False

        health = client.get("/api/health").json()
        assert health["stats"]["question_missing_counts"]["exposure"] == 1
        assert health["stats"]["question_skipped_counts"]["exposure"] == 1

        # Next new_only targeted run executes ONLY `exposure` for the flipped image.
        backend.requested_waves.clear()
        client.post("/api/jobs/classify", json={"mode": "new_only", "question_ids": ["exposure"]})
        app.state.classifier.jobs.wait_for_idle(timeout=5.0)
        assert backend.requested_waves == [["exposure"]]

        after_exp = client.get(f"/api/images/{img_id}").json()
        assert after_exp["status"] == "classified"
        assert after_exp["classifications"]["exposure"]["effective_answers"] == ["2"]

        # Manually override exposure to "3", then flip parent back to "pet" (skip!).
        client.put(
            f"/api/images/{img_id}/overrides",
            json={"question_id": "exposure", "selected_answers": ["3"]},
        )
        flip_off = client.put(
            f"/api/images/{img_id}/overrides",
            json={"question_id": "subjects", "selected_answers": ["pet"]},
        )
        assert flip_off.status_code == 200
        assert flip_off.json()["classifications"]["exposure"]["skipped"] is True
        assert flip_off.json()["classifications"]["exposure"]["effective_answers"] == []

        # Full re-classify clears stale AI rows on exposure while keeping child manual_overrides!
        backend.requested_waves.clear()
        recls = client.post(f"/api/images/{img_id}/reclassify")
        assert recls.status_code == 200
        assert backend.requested_waves == [["subjects"]]
        with app.state.classifier.session_factory() as session:
            ovrs = (
                session.query(ManualOverride)
                .filter_by(image_id=img_id, question_id="exposure")
                .all()
            )
            assert len(ovrs) == 1 and ovrs[0].answer_id == "3"

        # JSON & CSV exports reflect skipped state accurately.
        exp_json = client.get("/api/export?format=json").json()
        target_json = next(item for item in exp_json["images"] if item["id"] == img_id)
        assert target_json["effective"]["exposure"]["skipped"] is True
        assert target_json["effective"]["exposure"]["skip_reason"] == "subjects: person"

        exp_csv = client.get("/api/export?format=csv").text
        rows = list(csv.DictReader(io.StringIO(exp_csv)))
        target_row = next(r for r in rows if int(r["id"]) == img_id)
        assert target_row["q:exposure"] == ""
        assert target_row["q:exposure:skipped"] == "True"

        # Restoring parent to person resurfaces the preserved manual override "3"!
        restore = client.put(
            f"/api/images/{img_id}/overrides",
            json={"question_id": "subjects", "selected_answers": ["person"]},
        )
        assert restore.status_code == 200
        assert restore.json()["classifications"]["exposure"]["effective_answers"] == ["3"]
        assert restore.json()["classifications"]["exposure"]["has_override"] is True

        # Resetting parent override returns image to AI output (pet -> skipped).
        reset_parent = client.delete(f"/api/images/{img_id}/overrides?question_id=subjects")
        assert reset_parent.status_code == 200
        assert reset_parent.json()["classifications"]["exposure"]["skipped"] is True
        assert reset_parent.json()["status"] == "classified"


def test_sdk_conditional_waves_sync_async_and_yaml(sample_images_dir: Path) -> None:
    def make_handler(person_prob: float, captured: list[dict[str, Any]]):
        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            captured.append(body)
            answers: dict[str, dict[str, Any]] = {}
            for key, spec in body["questions"].items():
                if spec["type"] == "noul":
                    prob = person_prob if key == "subjects__person" else 0.1
                    answers[key] = {"type": "noul", "noul": prob, "confidence": 0.9}
                elif spec["type"] == "choice":
                    opts = list(spec["criteria"].keys())
                    answers[key] = {
                        "type": "choice",
                        "choice": opts[0],
                        "probabilities": {o: (0.8 if o == opts[0] else 0.2) for o in opts},
                        "confidence": 0.8,
                    }
                elif spec["type"] == "score":
                    n = len(spec["criteria"])
                    answers[key] = {
                        "type": "score",
                        "score": 1.0,
                        "probabilities": {
                            str(i): (0.7 if i == 1 else 0.3 / (n - 1)) for i in range(n)
                        },
                        "confidence": 0.75,
                    }
            return httpx.Response(
                200,
                json={"model": body["model"], "answers": answers, "usage": {"input_tokens": 10}},
            )

        return handler

    questions = {
        "subjects": MultiLabelQuestion(
            instructions="Subjects?",
            options={"person": "Person", "vehicle": "Vehicle"},
        ),
        "exposure": ScoreQuestion(
            instructions="Exposure?",
            when={"question": "subjects", "in": ["person"]},
            options={"1": "Low", "2": "Mid", "3": "High"},
        ),
        "vehicle_type": ChoiceQuestion(
            instructions="Vehicle?",
            when={"question": "subjects", "in": ["vehicle"]},
            default_answer="none",
            options={"car": "Car", "none": "None"},
        ),
        "portrait_check": BoolQuestion(
            instructions="Portrait?",
            when={"question": "subjects", "in": ["person"]},
            default_answer=False,
        ),
    }

    # Case 1: person NOT detected -> wave 2 skipped completely (1 HTTP request).
    cap_skip: list[dict[str, Any]] = []
    with ClefClient(transport=httpx.MockTransport(make_handler(0.1, cap_skip))) as client:
        res_skip = client.decide(questions, state="scene")
    assert len(cap_skip) == 1
    assert set(cap_skip[0]["questions"].keys()) == {"subjects__person", "subjects__vehicle"}
    assert res_skip.is_skipped("exposure")
    assert res_skip.is_skipped("vehicle_type")
    assert isinstance(res_skip["exposure"], SkippedAnswer)
    assert res_skip.values_dict() == {
        "subjects": [],
        "exposure": None,
        "vehicle_type": "none",
        "portrait_check": False,
    }
    assert res_skip.to_dict()["skipped"]["exposure"] == "subjects: person"

    # Case 2: person detected -> wave 2 runs only exposure & portrait_check.
    cap_run: list[dict[str, Any]] = []
    with ClefClient(transport=httpx.MockTransport(make_handler(0.9, cap_run))) as client:
        res_run = client.decide(questions, state="scene")
    assert len(cap_run) == 2
    assert set(cap_run[1]["questions"].keys()) == {"exposure", "portrait_check"}
    assert not res_run.is_skipped("exposure")
    assert res_run.is_skipped("vehicle_type")
    assert res_run["exposure"].value == "2"

    # Case 3: AsyncClefClient + classify_from_yaml(EXAMPLE_TAXONOMY_PATH)
    async def run_async() -> None:
        cap_yaml_skip: list[dict[str, Any]] = []
        async with AsyncClefClient(
            transport=httpx.MockTransport(make_handler(0.1, cap_yaml_skip))
        ) as client:
            res_yaml = await client.classify_from_yaml(
                EXAMPLE_TAXONOMY_PATH,
                images=sample_images_dir / "cat.png",
            )
        assert len(cap_yaml_skip) == 1
        assert "nudity_exposure_score" not in cap_yaml_skip[0]["questions"]
        assert res_yaml.is_skipped("nudity_exposure_score")

    asyncio.run(run_async())
