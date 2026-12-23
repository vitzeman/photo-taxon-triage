"""Tests for OllamaClefFlashBackend request formatting and response parsing."""

from __future__ import annotations

import json

import httpx
import pytest

from image_classifier.backends.ollama_clef import OllamaClefFlashBackend
from image_classifier.taxonomy import TaxonomyConfig, compile_systemone_batches


def test_ollama_clef_payload_and_response_parsing(example_taxonomy: TaxonomyConfig) -> None:
    captured_requests: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "clef-flash:latest"}]})
        if request.url.path == "/v1/systemone":
            body = json.loads(request.content.decode("utf-8"))
            captured_requests.append(body)
            answers: dict[str, dict] = {}
            for key, spec in body["questions"].items():
                if spec["type"] == "noul":
                    prob = 0.91 if key in {"subjects__person", "moods__candid_moment"} else 0.12
                    answers[key] = {"type": "noul", "noul": prob, "confidence": 0.9}
                elif spec["type"] == "choice":
                    opts = list(spec["criteria"].keys())
                    answers[key] = {
                        "type": "choice",
                        "choice": opts[1],
                        "probabilities": {o: (0.75 if o == opts[1] else 0.05) for o in opts},
                        "confidence": 0.81,
                    }
                elif spec["type"] == "score":
                    # Mirror real Ollama /v1/systemone validation and 0-based output.
                    criteria = spec["criteria"]
                    if not isinstance(criteria, list) or not (2 <= len(criteria) <= 10):
                        return httpx.Response(
                            400,
                            json={"error": "score criteria must be an array of 2–10 levels"},
                        )
                    probs = {str(i): (0.70 if i == 3 else 0.075) for i in range(len(criteria))}
                    answers[key] = {
                        "type": "score",
                        "score": 2.775,
                        "legend": {str(i): desc for i, desc in enumerate(criteria)},
                        "probabilities": probs,
                        "confidence": 0.77,
                    }
            return httpx.Response(200, json={"model": "clef-flash", "answers": answers})
        return httpx.Response(404)

    backend = OllamaClefFlashBackend(
        base_url="http://ollama.local:11434",
        model="clef-flash",
        max_questions_per_request=6,
        transport=httpx.MockTransport(handler),
    )

    health = backend.check_health()
    assert health.ok is True
    assert health.model_ready is True

    preds = backend.classify_image("BASE64DATA", example_taxonomy)
    expected_batches = compile_systemone_batches(example_taxonomy, max_questions=6)
    assert len(captured_requests) == len(expected_batches)
    assert captured_requests[0]["images"] == ["BASE64DATA"]
    assert captured_requests[0]["model"] == "clef-flash"

    by_qa = {(p.question_id, p.answer_id): p for p in preds}
    assert by_qa[("subjects", "person")].is_predicted is True
    assert by_qa[("subjects", "pet_or_animal")].is_predicted is False
    assert by_qa[("scene_type", "outdoor_urban")].is_predicted is True
    # 0-based index "3" from Ollama must map to YAML option "4" (4th level).
    assert by_qa[("aesthetic_score", "4")].is_predicted is True
    assert by_qa[("aesthetic_score", "4")].probability == pytest.approx(0.70)
    assert by_qa[("aesthetic_score", "3")].is_predicted is False
    assert by_qa[("is_blurry_or_unusable", "true")].is_predicted is False


def test_ollama_error_detail_surfaced(example_taxonomy: TaxonomyConfig) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={"error": 'question "aesthetic_score": score criteria must be an array'},
        )

    backend = OllamaClefFlashBackend(
        base_url="http://ollama.local:11434",
        model="clef-flash",
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(httpx.HTTPStatusError, match="score criteria must be an array"):
        backend.classify_image("BASE64DATA", example_taxonomy)
