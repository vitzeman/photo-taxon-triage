"""Ollama ``/v1/systemone`` backend adapter for Cloudflare Clef-Flash."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import httpx

from image_classifier.backends.base import AnswerPrediction, BackendHealth, ClassifierBackend
from image_classifier.taxonomy import (
    CompiledQuestionMeta,
    QuestionType,
    TaxonomyConfig,
    compile_systemone_batches,
)


def _clamp_prob(value: Any, default: float = 0.0) -> float:
    """Coerce a raw numeric probability into the closed interval ``[0.0, 1.0]``."""
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    if num < 0.0:
        return 0.0
    if num > 1.0:
        return 1.0
    return num


def _extract_noul_probability(answer: dict[str, Any]) -> float:
    """Defensively read the yes-probability from a SystemOne ``noul`` answer."""
    if "noul" in answer and answer["noul"] is not None:
        return _clamp_prob(answer["noul"])
    if "probability" in answer and answer["probability"] is not None:
        return _clamp_prob(answer["probability"])
    probs = answer.get("probabilities")
    if isinstance(probs, dict):
        if "true" in probs:
            return _clamp_prob(probs["true"])
        if "yes" in probs:
            return _clamp_prob(probs["yes"])
    return 0.0


def _raise_for_ollama_status(response: httpx.Response) -> None:
    """Raise ``HTTPStatusError`` enriched with Ollama's JSON error detail when available."""
    if response.is_success:
        return
    detail = ""
    try:
        data = response.json()
        if isinstance(data, dict) and data.get("error"):
            detail = str(data["error"])
    except ValueError:
        pass
    if not detail:
        detail = response.text.strip()
    message = f"Ollama HTTP {response.status_code} for {response.request.url}"
    if detail:
        message = f"{message}: {detail}"
    raise httpx.HTTPStatusError(message, request=response.request, response=response)


def parse_score_answer(
    raw: Mapping[str, Any],
    option_ids: Sequence[str],
) -> tuple[str, float | None, dict[str, float]]:
    """Parse an Ollama ``/v1/systemone`` ``score`` answer onto caller ``option_ids``.

    Ollama returns 0-based level indices (``"0"``, ``"1"``, ...) in ``probabilities`` and
    a continuous expected ``score`` on that 0-based scale. When the caller defines custom
    keys (for example YAML levels ``"1".."5"``), probabilities are mapped positionally.
    """
    ordered_ids = [str(oid) for oid in option_ids]
    n_levels = len(ordered_ids)
    index_list = [str(i) for i in range(n_levels)]
    index_keys = set(index_list)

    probs: dict[str, float] = {}
    probs_raw = raw.get("probabilities")
    if isinstance(probs_raw, Sequence) and not isinstance(probs_raw, (str, bytes, bytearray)):
        for idx, val in enumerate(probs_raw):
            if idx < n_levels:
                probs[ordered_ids[idx]] = _clamp_prob(val)
    elif isinstance(probs_raw, Mapping):
        raw_map = {str(k): _clamp_prob(v) for k, v in probs_raw.items()}
        if n_levels > 0 and set(raw_map.keys()) == index_keys and ordered_ids != index_list:
            probs = {ordered_ids[i]: raw_map[str(i)] for i in range(n_levels)}
        else:
            probs = raw_map

    raw_choice = raw.get("choice")
    raw_score_val = raw.get("score", raw.get("value"))
    chosen_str: str | None = None

    if raw_choice is not None and (not ordered_ids or str(raw_choice) in ordered_ids):
        chosen_str = str(raw_choice)
    elif ordered_ids and any(oid in probs for oid in ordered_ids):
        chosen_str = max(ordered_ids, key=lambda oid: probs.get(oid, 0.0))
    elif raw_score_val is not None:
        if n_levels > 0:
            try:
                clamped_idx = max(0, min(n_levels - 1, round(float(raw_score_val))))
                chosen_str = ordered_ids[clamped_idx]
            except (TypeError, ValueError):
                chosen_str = str(raw_score_val)
        else:
            chosen_str = str(raw_score_val)
    elif probs:
        chosen_str = max(probs, key=lambda key: probs[key])

    if chosen_str is None:
        raise ValueError("Score answer missing 'score'/'choice'/'probabilities'.")

    numeric_score: float | None = None
    if ordered_ids and probs:
        try:
            numeric_ids = [float(oid) for oid in ordered_ids]
            total_weight = sum(probs.get(oid, 0.0) for oid in ordered_ids)
            if total_weight > 0.0:
                numeric_score = sum(
                    num * probs.get(oid, 0.0)
                    for num, oid in zip(numeric_ids, ordered_ids, strict=True)
                )
        except ValueError:
            numeric_score = None

    if numeric_score is None and raw_score_val is not None:
        try:
            numeric_score = float(raw_score_val)
        except (TypeError, ValueError):
            numeric_score = None
    if numeric_score is None:
        try:
            numeric_score = float(chosen_str)
        except ValueError:
            numeric_score = None

    if not probs and ordered_ids:
        probs = {oid: (1.0 if oid == chosen_str else 0.0) for oid in ordered_ids}

    return chosen_str, numeric_score, probs


def _model_matches(requested: str, available: list[str]) -> bool:
    """Check whether ``requested`` matches an Ollama tag (with or without ``:latest``)."""
    req_norm = requested.strip()
    if req_norm in available:
        return True
    if ":" not in req_norm:
        return f"{req_norm}:latest" in available
    return any(name.split(":", 1)[0] == req_norm and name.endswith(":latest") for name in available)


class OllamaClefFlashBackend(ClassifierBackend):
    """Runs closed-set multimodal decision queries against Ollama's ``/v1/systemone`` API."""

    def __init__(
        self,
        base_url: str,
        model: str = "clef-flash",
        *,
        timeout_seconds: float = 180.0,
        max_questions_per_request: int = 24,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        """Configure the Ollama HTTP client and batching limits."""
        self.base_url = base_url.rstrip("/")
        self._model = model
        self.timeout_seconds = timeout_seconds
        self.max_questions_per_request = max_questions_per_request
        self._transport = transport

    @property
    def model_name(self) -> str:
        """Return the configured Ollama model tag."""
        return self._model

    def _client(self, timeout: float | None = None) -> httpx.Client:
        """Create an ``httpx.Client`` honoring optional injected mock transports."""
        return httpx.Client(
            base_url=self.base_url,
            timeout=timeout if timeout is not None else self.timeout_seconds,
            transport=self._transport,
        )

    def check_health(self) -> BackendHealth:
        """Query ``GET /api/tags`` to confirm Ollama connectivity and model availability."""
        try:
            with self._client(timeout=5.0) as client:
                response = client.get("/api/tags")
                _raise_for_ollama_status(response)
                data = response.json()
        except httpx.HTTPError as exc:
            return BackendHealth(
                ok=False,
                model_ready=False,
                detail=f"Cannot reach Ollama at {self.base_url}: {exc}",
            )

        models = [
            str(entry.get("name"))
            for entry in data.get("models", [])
            if isinstance(entry, dict) and entry.get("name")
        ]
        ready = _model_matches(self._model, models)
        detail = (
            f"Connected to Ollama; model '{self._model}' is ready."
            if ready
            else f"Connected to Ollama, but model '{self._model}' is not pulled yet."
        )
        return BackendHealth(ok=True, model_ready=ready, detail=detail, available_models=models)

    def ensure_model(self) -> dict[str, Any]:
        """Pull the configured model tag via ``POST /api/pull`` (non-streaming)."""
        with self._client(timeout=600.0) as client:
            response = client.post(
                "/api/pull",
                json={"model": self._model, "stream": False},
            )
            _raise_for_ollama_status(response)
            return response.json()

    def classify_image(
        self,
        image_base64: str,
        taxonomy: TaxonomyConfig,
    ) -> list[AnswerPrediction]:
        """Evaluate every compiled batch in ``taxonomy`` via ``POST /v1/systemone``."""
        batches = compile_systemone_batches(
            taxonomy,
            max_questions=self.max_questions_per_request,
        )
        predictions: list[AnswerPrediction] = []

        with self._client() as client:
            for batch in batches:
                payload = {
                    "model": self._model,
                    "state": taxonomy.state_prompt,
                    "images": [image_base64],
                    "questions": batch.questions,
                }
                response = client.post("/v1/systemone", json=payload)
                _raise_for_ollama_status(response)
                body = response.json()
                answers = body.get("answers")
                if not isinstance(answers, dict):
                    raise ValueError("Ollama /v1/systemone response missing 'answers' object.")
                predictions.extend(self._parse_batch_answers(answers, batch.metadata, taxonomy))

        return predictions

    def _parse_batch_answers(
        self,
        answers: dict[str, Any],
        metadata: dict[str, CompiledQuestionMeta],
        taxonomy: TaxonomyConfig,
    ) -> list[AnswerPrediction]:
        """Translate raw SystemOne answers into normalized ``AnswerPrediction`` rows."""
        parsed: list[AnswerPrediction] = []
        for compiled_key, meta in metadata.items():
            raw = answers.get(compiled_key)
            if not isinstance(raw, dict):
                raise ValueError(f"Missing answer for compiled question '{compiled_key}'.")

            raw_conf = raw.get("confidence")
            confidence = _clamp_prob(raw_conf) if raw_conf is not None else None

            if meta.question_type in {QuestionType.MULTILABEL, QuestionType.BOOLEAN}:
                prob = _extract_noul_probability(raw)
                answer_id = meta.option_id or "true"
                parsed.append(
                    AnswerPrediction(
                        question_id=meta.question_id,
                        question_type=meta.question_type.value,
                        answer_id=answer_id,
                        probability=prob,
                        confidence=confidence if confidence is not None else max(prob, 1.0 - prob),
                        is_predicted=prob >= meta.threshold,
                    )
                )
            elif meta.question_type == QuestionType.CHOICE:
                question = taxonomy.get_question(meta.question_id)
                if question is None:
                    continue
                chosen = raw.get("choice")
                chosen_str = str(chosen) if chosen is not None else None

                probs_raw = raw.get("probabilities")
                probs: dict[str, float] = {}
                if isinstance(probs_raw, dict):
                    probs = {str(k): _clamp_prob(v) for k, v in probs_raw.items()}

                if chosen_str is None and probs:
                    chosen_str = max(probs, key=lambda key: probs[key])

                for opt in question.options:
                    prob = probs.get(opt.id, 1.0 if opt.id == chosen_str else 0.0)
                    parsed.append(
                        AnswerPrediction(
                            question_id=meta.question_id,
                            question_type=meta.question_type.value,
                            answer_id=opt.id,
                            probability=prob,
                            confidence=confidence,
                            is_predicted=(opt.id == chosen_str),
                        )
                    )
            else:  # SCORE
                question = taxonomy.get_question(meta.question_id)
                if question is None:
                    continue
                option_ids = [opt.id for opt in question.options]
                chosen_str, _numeric, probs = parse_score_answer(raw, option_ids)

                for opt in question.options:
                    prob = probs.get(opt.id, 1.0 if opt.id == chosen_str else 0.0)
                    parsed.append(
                        AnswerPrediction(
                            question_id=meta.question_id,
                            question_type=meta.question_type.value,
                            answer_id=opt.id,
                            probability=prob,
                            confidence=confidence,
                            is_predicted=(opt.id == chosen_str),
                        )
                    )
        return parsed
