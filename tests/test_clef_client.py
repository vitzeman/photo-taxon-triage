"""Tests for the standalone synchronous and asynchronous Clef-Flash Python SDK."""

from __future__ import annotations

import asyncio
import base64
import io
import json
from pathlib import Path

import httpx
import pytest
from PIL import Image

from conftest import EXAMPLE_TAXONOMY_PATH
from image_classifier import (
    AsyncClefClient,
    BoolQuestion,
    ChoiceQuestion,
    ClefClient,
    MultiLabelQuestion,
    ScoreQuestion,
)
from image_classifier.clef import normalize_images, prepare_image_base64


def _mock_systemone_response(body: dict) -> httpx.Response:
    answers: dict[str, dict] = {}
    for key, spec in body["questions"].items():
        if spec["type"] == "noul":
            prob = 0.88 if key in {"subjects__person", "urgent", "check"} else 0.22
            answers[key] = {"type": "noul", "noul": prob, "confidence": 0.9}
        elif spec["type"] == "choice":
            opts = list(spec["criteria"].keys())
            pick = opts[1] if len(opts) > 1 else opts[0]
            answers[key] = {
                "type": "choice",
                "choice": pick,
                "probabilities": {o: (0.78 if o == pick else 0.05) for o in opts},
                "confidence": 0.82,
            }
        elif spec["type"] == "score":
            criteria = spec["criteria"]
            if not isinstance(criteria, list) or not (2 <= len(criteria) <= 10):
                return httpx.Response(
                    400,
                    json={"error": "score criteria must be an array of 2–10 levels"},
                )
            pick_idx = 3 if len(criteria) > 3 else len(criteria) - 1
            probs = {
                str(i): (0.7 if i == pick_idx else 0.3 / max(1, len(criteria) - 1))
                for i in range(len(criteria))
            }
            answers[key] = {
                "type": "score",
                "score": float(pick_idx),
                "legend": {str(i): desc for i, desc in enumerate(criteria)},
                "probabilities": probs,
                "confidence": 0.75,
            }
    return httpx.Response(
        200,
        json={
            "model": body["model"],
            "answers": answers,
            "usage": {"input_tokens": 100, "output_tokens": 1},
        },
    )


def test_sync_text_and_json_decide_omits_images_key() -> None:
    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "clef-flash:latest"}]})
        if request.url.path == "/api/pull":
            return httpx.Response(200, json={"status": "success"})
        if request.url.path == "/v1/systemone":
            body = json.loads(request.content.decode("utf-8"))
            captured.append(body)
            return _mock_systemone_response(body)
        return httpx.Response(404)

    with ClefClient(
        base_url="http://ollama.local:11434",
        model="clef-flash",
        max_questions_per_request=3,
        transport=httpx.MockTransport(handler),
    ) as client:
        health = client.check_health()
        assert health.ok and health.model_ready
        assert client.pull_model() == {"status": "success"}

        result = client.decide(
            state={"ticket": "Crash on export"},
            questions={
                "team": ChoiceQuestion(
                    instructions="Pick owning team.",
                    options={"billing": "Billing", "engineering": "Engineering"},
                ),
                "urgent": BoolQuestion(instructions="Is it urgent?", threshold=0.6),
                "subjects": MultiLabelQuestion(
                    instructions="Applicable tags.",
                    threshold=0.5,
                    options={
                        "person": "Person mentioned",
                        "doc": {"description": "Document attached", "threshold": 0.3},
                    },
                ),
                "severity": ScoreQuestion(
                    instructions="Rate severity.",
                    options={"1": "Low", "4": "High"},
                ),
                "raw_check": {
                    "type": "noul",
                    "instructions": "Raw dict check.",
                    "threshold": 0.5,
                },
            },
        )

    assert len(captured) == 2  # 6 compiled checks chunked by 3
    assert all("images" not in req for req in captured)
    assert captured[0]["state"] == {"ticket": "Crash on export"}
    assert result.usage == {"input_tokens": 200, "output_tokens": 2}
    assert result.values_dict() == {
        "team": "engineering",
        "urgent": True,
        "subjects": ["person"],
        "severity": "4",
        "raw_check": False,
    }
    as_dict = result.to_dict()
    assert as_dict["answers"]["subjects"]["selected"] == ["person"]
    # Expected value on {"1", "4"} with probs {"1": 0.3, "4": 0.7} == 3.1
    assert as_dict["answers"]["severity"]["numeric_score"] == pytest.approx(3.1)


def test_convenience_methods_and_yaml(sample_images_dir: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        return _mock_systemone_response(body)

    img_path = sample_images_dir / "cat.png"
    with ClefClient(transport=httpx.MockTransport(handler)) as client:
        choice = client.classify_choice(
            {"a": "Option A", "b": "Option B"},
            state="hello",
            images=img_path,
        )
        assert choice.choice == "b"

        flag = client.check_bool("Is this valid?", state="hello")
        assert flag.value is True

        ml = client.classify_multilabel(
            {"doc": "Document", "receipt": "Receipt"},
            threshold=0.2,
            images=img_path,
        )
        assert ml.selected == ["doc", "receipt"]

        sc = client.score({"1": "Bad", "4": "Good"}, images=img_path)
        assert sc.score == "4"
        assert sc.numeric_score == pytest.approx(3.1)

        # Ordered list rubric maps to 0-based keys "0", "1", "2".
        sc_list = client.score(["Routine", "Soon", "Immediate"], state="urgent")
        assert sc_list.score == "2"
        assert sc_list.probabilities["2"] == pytest.approx(0.7)

        yaml_res = client.classify_from_yaml(EXAMPLE_TAXONOMY_PATH, images=img_path)
        assert "subjects" in yaml_res
        assert "scene_type" in yaml_res
        assert "aesthetic_score" in yaml_res
        assert yaml_res["subjects"].value == ["person"]
        # Ollama 0-based index "3" maps to YAML option "4".
        assert yaml_res["aesthetic_score"].value == "4"


def test_prepare_and_normalize_all_image_input_types(sample_images_dir: Path) -> None:
    img_path = sample_images_dir / "cat.png"
    pil_img = Image.new("RGBA", (64, 64), (10, 200, 30, 128))
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    raw_bytes = buf.getvalue()
    data_uri = f"data:image/png;base64,{base64.b64encode(raw_bytes).decode('ascii')}"
    long_b64 = "A" * 2500  # Must not be passed to Path.is_file()

    assert len(prepare_image_base64(img_path)) > 0
    assert len(prepare_image_base64(str(img_path))) > 0
    assert len(prepare_image_base64(pil_img)) > 0
    assert len(prepare_image_base64(raw_bytes)) > 0
    assert prepare_image_base64(data_uri) == data_uri.split(",", 1)[1]
    assert prepare_image_base64(long_b64) == long_b64

    assert normalize_images(None) == []
    assert len(normalize_images(img_path)) == 1
    assert len(normalize_images([img_path, pil_img])) == 2


def test_client_surfaces_ollama_error_detail() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": "invalid score criteria"})

    with ClefClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(httpx.HTTPStatusError, match="invalid score criteria"):
            client.check_bool("Is this valid?", state="hello")


def test_async_client_decide_and_helpers() -> None:
    captured: list[dict] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/systemone":
            body = json.loads(request.content.decode("utf-8"))
            captured.append(body)
            return _mock_systemone_response(body)
        return httpx.Response(404)

    async def run() -> None:
        async with AsyncClefClient(transport=httpx.MockTransport(handler)) as client:
            choice = await client.classify_choice(
                {"pos": "Positive", "neg": "Negative"},
                state="Great product!",
            )
            assert choice.choice == "neg"

            flag = await client.check_bool("Is check true?", state="ok")
            assert flag.value is True

            res = await client.decide(
                state="Async batch",
                questions={
                    "team": ChoiceQuestion(
                        instructions="Pick team",
                        options={"a": "A", "b": "B"},
                    ),
                    "urgent": BoolQuestion(instructions="Urgent?"),
                },
            )
            assert res.values_dict() == {"team": "b", "urgent": True}

    asyncio.run(run())
    assert len(captured) == 3
    assert all("images" not in req for req in captured)
