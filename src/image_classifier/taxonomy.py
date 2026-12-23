"""YAML taxonomy models, validation, hashing, and SystemOne batch compilation."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_serializer,
    model_validator,
)

ID_PATTERN = re.compile(r"^[a-zA-Z0-9_-]+$")
COMPOSITE_SEPARATOR = "__"
SKIPPED_FILTER_VALUE = "__skipped__"


def _coerce_answer_scalar(value: Any) -> str:
    """Coerce YAML scalar answer literals (str, bool, int, float) to canonical answer IDs."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return str(int(value)) if value.is_integer() else str(value)
    if isinstance(value, str):
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Answer identifier cannot be empty.")
        return cleaned
    raise ValueError(
        f"Expected a string, boolean, or numeric answer id, got {type(value).__name__}."
    )


def _format_number(value: float) -> str:
    """Format a numeric threshold compactly for human-readable condition descriptions."""
    return str(int(value)) if float(value).is_integer() else str(value)


class ConditionSpec(BaseModel):
    """Structured boolean/predicate tree gating whether a follow-up question runs."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    # Compound combinators
    all: list[ConditionSpec] | None = None
    any: list[ConditionSpec] | None = None
    not_: ConditionSpec | None = Field(default=None, alias="not")

    # Leaf predicate
    question: str | None = None
    equals: str | None = None
    not_equals: str | None = None
    in_: list[str] | None = Field(default=None, alias="in")
    not_in: list[str] | None = None
    contains_all: list[str] | None = None
    gte: float | None = None
    gt: float | None = None
    lte: float | None = None
    lt: float | None = None

    @field_validator("equals", "not_equals", mode="before")
    @classmethod
    def _coerce_single_answer(cls, value: Any) -> str | None:
        if value is None:
            return None
        return _coerce_answer_scalar(value)

    @field_validator("in_", "not_in", "contains_all", mode="before")
    @classmethod
    def _coerce_answer_list(cls, value: Any) -> list[str] | None:
        if value is None:
            return None
        if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
            raise ValueError(
                "List match operators ('in', 'not_in', 'contains_all') require a list."
            )
        items = [_coerce_answer_scalar(item) for item in value]
        if not items:
            raise ValueError("List match operators must contain at least one value.")
        return list(dict.fromkeys(items))

    @field_validator("gte", "gt", "lte", "lt", mode="before")
    @classmethod
    def _reject_bool_numeric(cls, value: Any) -> float | None:
        if value is None:
            return None
        if isinstance(value, bool):
            raise ValueError("Numeric comparison operators require a number, not a boolean.")
        return float(value)

    @model_validator(mode="after")
    def _validate_structure(self) -> ConditionSpec:
        """Ensure each node is either a single combinator or a leaf with one operator."""
        combinators = [
            name
            for name, val in (("all", self.all), ("any", self.any), ("not", self.not_))
            if val is not None
        ]
        leaf_ops = [
            name
            for name, val in (
                ("equals", self.equals),
                ("not_equals", self.not_equals),
                ("in", self.in_),
                ("not_in", self.not_in),
                ("contains_all", self.contains_all),
                ("gte", self.gte),
                ("gt", self.gt),
                ("lte", self.lte),
                ("lt", self.lt),
            )
            if val is not None
        ]

        if combinators:
            if len(combinators) > 1 or self.question is not None or leaf_ops:
                raise ValueError(
                    "Condition combinators ('all', 'any', 'not') cannot be combined with "
                    "other combinators or leaf predicates in the same mapping."
                )
            if self.all is not None and not self.all:
                raise ValueError("'all' condition must contain at least one sub-condition.")
            if self.any is not None and not self.any:
                raise ValueError("'any' condition must contain at least one sub-condition.")
            return self

        if self.question is None:
            raise ValueError(
                "Condition must specify either a combinator ('all', 'any', 'not') or a "
                "leaf 'question' predicate."
            )
        if len(leaf_ops) != 1:
            raise ValueError(
                f"Leaf condition on '{self.question}' must specify exactly one operator "
                "(equals, not_equals, in, not_in, contains_all, gte, gt, lte, lt)."
            )
        return self

    @model_serializer(mode="plain")
    def _serialize(self) -> dict[str, Any]:
        """Serialize compactly using YAML field names ('in', 'not') without null fields."""
        if self.all is not None:
            return {"all": [child._serialize() for child in self.all]}
        if self.any is not None:
            return {"any": [child._serialize() for child in self.any]}
        if self.not_ is not None:
            return {"not": self.not_._serialize()}
        out: dict[str, Any] = {"question": self.question}
        for key, val in (
            ("equals", self.equals),
            ("not_equals", self.not_equals),
            ("in", self.in_),
            ("not_in", self.not_in),
            ("contains_all", self.contains_all),
            ("gte", self.gte),
            ("gt", self.gt),
            ("lte", self.lte),
            ("lt", self.lt),
        ):
            if val is not None:
                out[key] = val
        return out

    def referenced_questions(self) -> set[str]:
        """Return all parent question IDs referenced anywhere in this condition tree."""
        if self.all is not None:
            refs: set[str] = set()
            for child in self.all:
                refs.update(child.referenced_questions())
            return refs
        if self.any is not None:
            refs = set()
            for child in self.any:
                refs.update(child.referenced_questions())
            return refs
        if self.not_ is not None:
            return self.not_.referenced_questions()
        return {self.question} if self.question is not None else set()

    def evaluate(self, answers_by_question: Mapping[str, Sequence[str]]) -> bool:
        """Evaluate this condition against resolved effective answers per question ID."""
        if self.all is not None:
            return all(child.evaluate(answers_by_question) for child in self.all)
        if self.any is not None:
            return any(child.evaluate(answers_by_question) for child in self.any)
        if self.not_ is not None:
            return not self.not_.evaluate(answers_by_question)

        assert self.question is not None
        answers = list(answers_by_question.get(self.question, ()))
        if self.equals is not None:
            return self.equals in answers
        if self.not_equals is not None:
            return self.not_equals not in answers
        if self.in_ is not None:
            return any(val in answers for val in self.in_)
        if self.not_in is not None:
            return all(val not in answers for val in self.not_in)
        if self.contains_all is not None:
            return all(val in answers for val in self.contains_all)

        # Numeric score comparison operators
        if not answers:
            return False
        try:
            numeric_val = float(answers[0])
        except ValueError:
            return False
        if self.gte is not None:
            return numeric_val >= self.gte
        if self.gt is not None:
            return numeric_val > self.gt
        if self.lte is not None:
            return numeric_val <= self.lte
        if self.lt is not None:
            return numeric_val < self.lt
        return False

    def describe(self) -> str:
        """Render a concise human-readable description of this condition."""
        if self.all is not None:
            parts = [
                f"({c.describe()})" if (c.any is not None) else c.describe()
                for c in self.all
            ]
            return " AND ".join(parts)
        if self.any is not None:
            parts = [
                f"({c.describe()})" if (c.all is not None) else c.describe()
                for c in self.any
            ]
            return " OR ".join(parts)
        if self.not_ is not None:
            return f"NOT ({self.not_.describe()})"

        assert self.question is not None
        if self.equals is not None:
            return f"{self.question} = {self.equals}"
        if self.not_equals is not None:
            return f"{self.question} != {self.not_equals}"
        if self.in_ is not None:
            if len(self.in_) == 1:
                return f"{self.question}: {self.in_[0]}"
            return f"{self.question} in [{', '.join(self.in_)}]"
        if self.not_in is not None:
            return f"{self.question} not in [{', '.join(self.not_in)}]"
        if self.contains_all is not None:
            return f"{self.question} has all [{', '.join(self.contains_all)}]"
        if self.gte is not None:
            return f"{self.question} >= {_format_number(self.gte)}"
        if self.gt is not None:
            return f"{self.question} > {_format_number(self.gt)}"
        if self.lte is not None:
            return f"{self.question} <= {_format_number(self.lte)}"
        if self.lt is not None:
            return f"{self.question} < {_format_number(self.lt)}"
        return self.question

    def validate_against(
        self,
        question_meta: Mapping[str, tuple[QuestionType, set[str], bool]],
        *,
        owner_id: str,
    ) -> None:
        """Strictly validate referenced question IDs, option IDs, and numeric score operators.

        ``question_meta`` maps each ``question_id`` to
        ``(question_type, valid_answer_ids, has_numeric_options)``.
        """
        if self.all is not None:
            for child in self.all:
                child.validate_against(question_meta, owner_id=owner_id)
            return
        if self.any is not None:
            for child in self.any:
                child.validate_against(question_meta, owner_id=owner_id)
            return
        if self.not_ is not None:
            self.not_.validate_against(question_meta, owner_id=owner_id)
            return

        assert self.question is not None
        if self.question == owner_id:
            raise ValueError(f"Question '{owner_id}' cannot depend on itself in 'when'.")
        if self.question not in question_meta:
            raise ValueError(
                f"Question '{owner_id}' references unknown question '{self.question}' in 'when'."
            )
        parent_type, valid_ids, is_numeric_score = question_meta[self.question]

        if self.equals is not None and self.equals not in valid_ids:
            raise ValueError(
                f"Question '{owner_id}' references unknown answer '{self.equals}' for "
                f"parent '{self.question}' (valid: {sorted(valid_ids)})."
            )
        if self.not_equals is not None and self.not_equals not in valid_ids:
            raise ValueError(
                f"Question '{owner_id}' references unknown answer '{self.not_equals}' for "
                f"parent '{self.question}' (valid: {sorted(valid_ids)})."
            )
        for op_name, values in (
            ("in", self.in_),
            ("not_in", self.not_in),
            ("contains_all", self.contains_all),
        ):
            if values is not None:
                unknown = [v for v in values if v not in valid_ids]
                if unknown:
                    raise ValueError(
                        f"Question '{owner_id}' operator '{op_name}' references unknown "
                        f"answer(s) {unknown} for parent '{self.question}' "
                        f"(valid: {sorted(valid_ids)})."
                    )
        if any(op is not None for op in (self.gte, self.gt, self.lte, self.lt)):
            if parent_type != QuestionType.SCORE or not is_numeric_score:
                raise ValueError(
                    f"Question '{owner_id}' uses numeric comparison on '{self.question}', "
                    "which must be a 'score' question with numeric option IDs."
                )


ConditionSpec.model_rebuild()


def compute_dag_waves(
    ordered_ids: Sequence[str],
    deps_by_id: Mapping[str, set[str]],
) -> list[list[str]]:
    """Topologically group ``ordered_ids`` into parallel execution waves, rejecting cycles."""
    id_set = set(ordered_ids)
    in_degree: dict[str, int] = {}
    children: dict[str, list[str]] = {q_id: [] for q_id in ordered_ids}

    for q_id in ordered_ids:
        deps = deps_by_id.get(q_id, set()) & id_set
        in_degree[q_id] = len(deps)
        for dep in deps:
            children[dep].append(q_id)

    waves: list[list[str]] = []
    remaining = set(ordered_ids)
    while remaining:
        wave = [q_id for q_id in ordered_ids if q_id in remaining and in_degree[q_id] == 0]
        if not wave:
            cycle_ids = sorted(remaining)
            raise ValueError(
                "Circular 'when' dependency detected involving question(s): "
                f"{', '.join(cycle_ids)}."
            )
        waves.append(wave)
        for q_id in wave:
            remaining.remove(q_id)
            for child in children[q_id]:
                in_degree[child] -= 1
    return waves


def _all_numeric_ids(option_ids: Sequence[str]) -> bool:
    """Return True if ``option_ids`` is non-empty and every ID parses as a float."""
    if not option_ids:
        return False
    for opt_id in option_ids:
        try:
            float(opt_id)
        except ValueError:
            return False
    return True


class QuestionType(StrEnum):
    """Supported classification question types within a single taxonomy YAML."""

    MULTILABEL = "multilabel"
    CHOICE = "choice"
    BOOLEAN = "boolean"
    SCORE = "score"


class OptionSpec(BaseModel):
    """Single answer option within a ``multilabel``, ``choice``, or ``score`` question."""

    id: str
    description: str
    threshold: float | None = Field(default=None, ge=0.0, le=1.0)

    @field_validator("id")
    @classmethod
    def _validate_id(cls, value: str) -> str:
        """Ensure option IDs are safe identifiers without the reserved separator."""
        if not ID_PATTERN.match(value) or COMPOSITE_SEPARATOR in value:
            raise ValueError(
                f"Option id '{value}' must match {ID_PATTERN.pattern} and cannot contain "
                f"'{COMPOSITE_SEPARATOR}'."
            )
        return value


class QuestionSpec(BaseModel):
    """One closed-set question evaluated against every image (optionally gated by ``when``)."""

    id: str
    title: str | None = None
    type: QuestionType
    instructions: str
    threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    options: list[OptionSpec] = Field(default_factory=list)
    true_criteria: str | None = None
    false_criteria: str | None = None
    when: ConditionSpec | None = None
    default_answer: list[str] | None = None
    xmp_export: bool = Field(
        default=True,
        description="Whether to include this question when exporting XMP sidecars.",
    )
    xmp_rating: bool | None = Field(
        default=None,
        description="Explicitly enable or disable mapping a 1-5 score question to xmp:Rating.",
    )

    @field_validator("id")
    @classmethod
    def _validate_id(cls, value: str) -> str:
        """Ensure question IDs are safe identifiers without the reserved separator."""
        if not ID_PATTERN.match(value) or COMPOSITE_SEPARATOR in value:
            raise ValueError(
                f"Question id '{value}' must match {ID_PATTERN.pattern} and cannot contain "
                f"'{COMPOSITE_SEPARATOR}'."
            )
        return value

    @field_validator("default_answer", mode="before")
    @classmethod
    def _parse_default_answer(cls, value: Any) -> list[str] | None:
        """Normalize scalar or sequence ``default_answer`` into a list of canonical IDs."""
        if value is None:
            return None
        if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
            return [_coerce_answer_scalar(value)]
        return list(dict.fromkeys(_coerce_answer_scalar(item) for item in value))

    @field_validator("options", mode="before")
    @classmethod
    def _parse_options(cls, value: Any) -> list[dict[str, Any]]:
        """Accept options as a YAML mapping (str or dict values) or list of option dicts."""
        if value is None:
            return []
        if isinstance(value, dict):
            parsed: list[dict[str, Any]] = []
            for raw_key, raw_val in value.items():
                key = str(raw_key)
                if isinstance(raw_val, str):
                    parsed.append({"id": key, "description": raw_val})
                elif isinstance(raw_val, dict):
                    item = {"id": key, **raw_val}
                    parsed.append(item)
                else:
                    raise ValueError(f"Option '{key}' must be a string or mapping.")
            return parsed
        if isinstance(value, list):
            parsed_list: list[dict[str, Any]] = []
            for idx, item in enumerate(value):
                if isinstance(item, str):
                    parsed_list.append({"id": str(idx + 1), "description": item})
                else:
                    parsed_list.append(item)
            return parsed_list
        raise ValueError("Question 'options' must be a mapping or list.")

    @model_validator(mode="after")
    def _validate_question(self) -> QuestionSpec:
        """Validate option presence, uniqueness, and optional ``default_answer``."""
        if self.title is None:
            self.title = self.id.replace("_", " ").replace("-", " ").title()

        if self.type in {QuestionType.MULTILABEL, QuestionType.CHOICE, QuestionType.SCORE}:
            if not self.options:
                raise ValueError(f"Question '{self.id}' of type '{self.type.value}' needs options.")
            if self.type == QuestionType.CHOICE and len(self.options) < 2:
                raise ValueError(f"Choice question '{self.id}' must define at least two options.")
            if self.type == QuestionType.SCORE and not (2 <= len(self.options) <= 10):
                raise ValueError(
                    f"Score question '{self.id}' must define between 2 and 10 levels."
                )
            seen: set[str] = set()
            for opt in self.options:
                if opt.id in seen:
                    raise ValueError(f"Duplicate option id '{opt.id}' in question '{self.id}'.")
                seen.add(opt.id)

        if self.default_answer is not None:
            if self.when is None:
                raise ValueError(
                    f"Question '{self.id}' defines 'default_answer' without a 'when' condition."
                )
            if self.type == QuestionType.BOOLEAN:
                if len(self.default_answer) != 1 or self.default_answer[0] not in {
                    "true",
                    "false",
                }:
                    raise ValueError(
                        f"Boolean question '{self.id}' default_answer must be 'true' or 'false'."
                    )
            elif self.type in {QuestionType.CHOICE, QuestionType.SCORE}:
                valid_ids = {opt.id for opt in self.options}
                if len(self.default_answer) != 1 or self.default_answer[0] not in valid_ids:
                    raise ValueError(
                        f"Question '{self.id}' default_answer must be one of {sorted(valid_ids)}."
                    )
            else:  # MULTILABEL
                valid_ids = {opt.id for opt in self.options}
                unknown = [v for v in self.default_answer if v not in valid_ids]
                if unknown:
                    raise ValueError(
                        f"Multilabel question '{self.id}' default_answer contains unknown "
                        f"option(s): {unknown}."
                    )
        if self.xmp_rating is True and self.type != QuestionType.SCORE:
            raise ValueError(
                f"Question '{self.id}' sets xmp_rating=true, which is only valid for "
                f"'score' questions."
            )
        return self

    def effective_threshold(
        self, default_threshold: float, option: OptionSpec | None = None
    ) -> float:
        """Resolve the probability threshold for a boolean question or multilabel option."""
        if option is not None and option.threshold is not None:
            return option.threshold
        if self.threshold is not None:
            return self.threshold
        return default_threshold

    def valid_answer_ids(self) -> set[str]:
        """Return all valid canonical answer IDs for this question."""
        if self.type == QuestionType.BOOLEAN:
            return {"true", "false"}
        return {opt.id for opt in self.options}

    def dependencies(self) -> set[str]:
        """Return direct parent question IDs referenced by this question's ``when`` clause."""
        return self.when.referenced_questions() if self.when is not None else set()


def _dump_question_for_hash(question: QuestionSpec) -> dict[str, Any]:
    """Serialize a question for hashing, preserving hashes when unconditional."""
    data = question.model_dump(mode="json")
    data.pop("xmp_export", None)
    data.pop("xmp_rating", None)
    if data.get("when") is None:
        data.pop("when", None)
    if data.get("default_answer") is None:
        data.pop("default_answer", None)
    return data


class TaxonomyConfig(BaseModel):
    """Complete closed-set multi-question classification schema loaded from YAML."""

    version: str = "1.0"
    name: str = "Default Taxonomy"
    description: str = ""
    state_prompt: str = (
        "Analyze the attached image carefully and answer every question using only visual evidence."
    )
    default_threshold: float = Field(default=0.55, ge=0.0, le=1.0)
    questions: list[QuestionSpec]
    content_hash: str = ""
    raw_yaml: str = Field(default="", exclude=True)

    @field_validator("version", mode="before")
    @classmethod
    def _coerce_version(cls, value: Any) -> str:
        """Allow YAML numeric version literals like ``1.0`` as strings."""
        return str(value)

    @model_validator(mode="after")
    def _validate_questions(self) -> TaxonomyConfig:
        """Validate question uniqueness, ``when`` references, DAG acyclicity, and content hash."""
        if not self.questions:
            raise ValueError("Taxonomy must define at least one question.")
        seen: set[str] = set()
        for question in self.questions:
            if question.id in seen:
                raise ValueError(f"Duplicate question id '{question.id}' in taxonomy.")
            seen.add(question.id)

        question_meta: dict[str, tuple[QuestionType, set[str], bool]] = {
            q.id: (
                q.type,
                q.valid_answer_ids(),
                q.type == QuestionType.SCORE and _all_numeric_ids([o.id for o in q.options]),
            )
            for q in self.questions
        }
        for question in self.questions:
            if question.when is not None:
                question.when.validate_against(question_meta, owner_id=question.id)

        # Reject dependency cycles at load time.
        self.execution_waves()

        if not self.content_hash:
            self.content_hash = compute_taxonomy_hash(self)
        return self

    def get_question(self, question_id: str) -> QuestionSpec | None:
        """Look up a question specification by its ID."""
        for question in self.questions:
            if question.id == question_id:
                return question
        return None

    def execution_waves(self) -> list[list[QuestionSpec]]:
        """Group questions into topological waves respecting ``when`` dependencies."""
        by_id = {q.id: q for q in self.questions}
        deps_by_id = {q.id: q.dependencies() for q in self.questions}
        id_waves = compute_dag_waves([q.id for q in self.questions], deps_by_id)
        return [[by_id[q_id] for q_id in wave] for wave in id_waves]

    def topological_order(self) -> list[QuestionSpec]:
        """Return all questions flattened in valid topological dependency order."""
        return [q for wave in self.execution_waves() for q in wave]

    def dependencies_of(self, question_id: str) -> set[str]:
        """Return direct parent question IDs required before evaluating ``question_id``."""
        question = self.get_question(question_id)
        return question.dependencies() if question is not None else set()

    def required_ancestors(self, question_ids: Sequence[str]) -> set[str]:
        """Return all transitive ancestor question IDs not already in ``question_ids``."""
        requested = set(question_ids)
        ancestors: set[str] = set()
        stack = list(requested)
        while stack:
            current = stack.pop()
            for dep in self.dependencies_of(current):
                if dep not in requested and dep not in ancestors:
                    ancestors.add(dep)
                    stack.append(dep)
        return ancestors

    def expand_with_ancestors(self, question_ids: Sequence[str]) -> list[str]:
        """Return ``question_ids`` plus all transitive ancestors in YAML order."""
        needed = set(question_ids) | self.required_ancestors(question_ids)
        return [q.id for q in self.questions if q.id in needed]

    def dependents_of(self, question_id: str) -> set[str]:
        """Return all transitive downstream questions that depend on ``question_id``."""
        dependents: set[str] = set()
        frontier = {question_id}
        while frontier:
            next_frontier: set[str] = set()
            for q in self.questions:
                if q.id not in dependents and (q.dependencies() & frontier):
                    dependents.add(q.id)
                    next_frontier.add(q.id)
            frontier = next_frontier
        return dependents

    def question_hashes(self) -> dict[str, str]:
        """Return deterministic SHA-256 content hashes keyed by question ID."""
        return {
            q.id: compute_question_hash(
                q,
                default_threshold=self.default_threshold,
                state_prompt=self.state_prompt,
            )
            for q in self.questions
        }

    def subset(self, question_ids: Sequence[str] | None) -> TaxonomyConfig:
        """Return a taxonomy containing only the requested ``question_ids``.

        When a selected question's ``when`` condition references a parent outside
        ``question_ids`` (for example when compiling a single follow-up wave for backend
        inference), its ``when`` and ``default_answer`` are cleared on the returned slice.
        """
        if not question_ids:
            return self
        requested = set(question_ids)
        available = {q.id for q in self.questions}
        unknown = sorted(requested - available)
        if unknown:
            raise ValueError(f"Unknown question id(s): {', '.join(unknown)}.")
        selected: list[QuestionSpec] = []
        for q in self.questions:
            if q.id not in requested:
                continue
            if q.when is not None and not q.dependencies().issubset(requested):
                selected.append(q.model_copy(update={"when": None, "default_answer": None}))
            else:
                selected.append(q)
        sub = TaxonomyConfig(
            version=self.version,
            name=self.name,
            description=self.description,
            state_prompt=self.state_prompt,
            default_threshold=self.default_threshold,
            questions=selected,
        )
        sub.raw_yaml = self.raw_yaml
        return sub


def compute_question_hash(
    question: QuestionSpec,
    *,
    default_threshold: float,
    state_prompt: str,
) -> str:
    """Compute a deterministic SHA-256 hash for a single question definition."""
    payload = {
        "question": _dump_question_for_hash(question),
        "default_threshold": default_threshold,
        "state_prompt": state_prompt,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def compute_taxonomy_hash(taxonomy: TaxonomyConfig) -> str:
    """Compute a deterministic SHA-256 hash over the canonical taxonomy definition."""
    payload = {
        "version": taxonomy.version,
        "name": taxonomy.name,
        "description": taxonomy.description,
        "state_prompt": taxonomy.state_prompt,
        "default_threshold": taxonomy.default_threshold,
        "questions": [_dump_question_for_hash(q) for q in taxonomy.questions],
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_taxonomy(path: Path | str) -> TaxonomyConfig:
    """Load, validate, and hash a taxonomy YAML file from disk."""
    path = Path(path)
    raw_yaml = path.read_text(encoding="utf-8")
    data = yaml.safe_load(raw_yaml)
    if not isinstance(data, dict):
        raise ValueError(f"Taxonomy file '{path}' must contain a top-level YAML mapping.")
    taxonomy = TaxonomyConfig.model_validate(data)
    taxonomy.raw_yaml = raw_yaml
    taxonomy.content_hash = compute_taxonomy_hash(taxonomy)
    return taxonomy


@dataclass(frozen=True)
class CompiledQuestionMeta:
    """Maps a compiled SystemOne question key back to the source taxonomy question."""

    compiled_key: str
    question_id: str
    question_type: QuestionType
    option_id: str | None
    threshold: float


@dataclass(frozen=True)
class CompiledBatch:
    """Single bounded batch of compiled questions sent in one ``/v1/systemone`` call."""

    questions: dict[str, dict[str, Any]]
    metadata: dict[str, CompiledQuestionMeta]


def compile_systemone_batches(
    taxonomy: TaxonomyConfig,
    max_questions: int = 24,
) -> list[CompiledBatch]:
    """Compile all YAML questions into chunked Clef-Flash ``/v1/systemone`` payloads.

    Multilabel questions expand into one ``noul`` check per option using the composite
    key ``{question_id}__{option_id}`` so every option receives an independent calibrated
    probability while fitting within schema and VRAM limits.
    """
    if max_questions < 1:
        raise ValueError("max_questions must be at least 1.")

    entries: list[tuple[str, dict[str, Any], CompiledQuestionMeta]] = []
    for question in taxonomy.questions:
        if question.type == QuestionType.MULTILABEL:
            for option in question.options:
                key = f"{question.id}{COMPOSITE_SEPARATOR}{option.id}"
                threshold = question.effective_threshold(taxonomy.default_threshold, option)
                payload = {
                    "type": "noul",
                    "instructions": (
                        f"{question.instructions} Specifically: does '{option.id}' apply? "
                        f"({option.description})"
                    ),
                    "criteria": {
                        "true": option.description,
                        "false": f"Not present or not applicable: {option.description}",
                    },
                }
                meta = CompiledQuestionMeta(
                    compiled_key=key,
                    question_id=question.id,
                    question_type=question.type,
                    option_id=option.id,
                    threshold=threshold,
                )
                entries.append((key, payload, meta))
        elif question.type == QuestionType.CHOICE:
            payload = {
                "type": "choice",
                "instructions": question.instructions,
                "criteria": {opt.id: opt.description for opt in question.options},
            }
            meta = CompiledQuestionMeta(
                compiled_key=question.id,
                question_id=question.id,
                question_type=question.type,
                option_id=None,
                threshold=question.effective_threshold(taxonomy.default_threshold),
            )
            entries.append((question.id, payload, meta))
        elif question.type == QuestionType.BOOLEAN:
            threshold = question.effective_threshold(taxonomy.default_threshold)
            true_text = question.true_criteria or "Yes, the condition clearly applies to the image."
            false_text = question.false_criteria or "No, the condition does not apply to the image."
            payload = {
                "type": "noul",
                "instructions": question.instructions,
                "criteria": {"true": true_text, "false": false_text},
            }
            meta = CompiledQuestionMeta(
                compiled_key=question.id,
                question_id=question.id,
                question_type=question.type,
                option_id="true",
                threshold=threshold,
            )
            entries.append((question.id, payload, meta))
        elif question.type == QuestionType.SCORE:
            payload = {
                "type": "score",
                "instructions": question.instructions,
                "criteria": [opt.description for opt in question.options],
            }
            meta = CompiledQuestionMeta(
                compiled_key=question.id,
                question_id=question.id,
                question_type=question.type,
                option_id=None,
                threshold=question.effective_threshold(taxonomy.default_threshold),
            )
            entries.append((question.id, payload, meta))

    batches: list[CompiledBatch] = []
    for idx in range(0, len(entries), max_questions):
        chunk = entries[idx : idx + max_questions]
        batches.append(
            CompiledBatch(
                questions={key: payload for key, payload, _ in chunk},
                metadata={key: meta for key, _, meta in chunk},
            )
        )
    return batches
