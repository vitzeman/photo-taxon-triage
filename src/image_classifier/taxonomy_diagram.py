"""Deterministic pure-schema Mermaid flowchart generator for taxonomy DAGs."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Literal

from image_classifier.taxonomy import (
    ConditionSpec,
    QuestionSpec,
    QuestionType,
    TaxonomyConfig,
    _format_number,
)

DiagramDirection = Literal["LR", "TD"]

_TYPE_CLASS_DEFS = (
    "classDef type_multilabel fill:#1e1b4b,stroke:#818cf8,color:#e0e7ff,stroke-width:1.5px",
    "classDef type_choice fill:#083344,stroke:#22d3ee,color:#cffafe,stroke-width:1.5px",
    "classDef type_boolean fill:#4c0519,stroke:#fb7185,color:#ffe4e6,stroke-width:1.5px",
    "classDef type_score fill:#451a03,stroke:#fbbf24,color:#fef3c7,stroke-width:1.5px",
    "classDef logicGate fill:#1e293b,stroke:#94a3b8,color:#f8fafc,stroke-width:1.5px",
)


def _node_id(question_id: str) -> str:
    """Return a safe Mermaid node identifier avoiding reserved flowchart keywords."""
    return f"q_{question_id}"


_HTML_TAG_RE = re.compile(r"</?[a-zA-Z][a-zA-Z0-9_-]*(?:\s[^>]*)?/?>")


def _sanitize_label(text: str) -> str:
    """Sanitize plain text for double-quoted Mermaid labels without raw HTML tags."""
    cleaned = _HTML_TAG_RE.sub("", text).replace('"', "'")
    cleaned = cleaned.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    return cleaned.strip()


def _short_answer_ids(question: QuestionSpec) -> list[str]:
    """Return shortened canonical answer IDs for ``question`` without prose descriptions."""
    if question.type == QuestionType.BOOLEAN:
        return ["true", "false"]
    return [opt.id for opt in question.options]


def _wrap_answer_ids(ids: Sequence[str], *, max_line_len: int = 34) -> list[str]:
    """Wrap comma-separated short answer IDs cleanly across lines without dropping any."""
    if not ids:
        return []
    lines: list[str] = []
    current = ids[0]
    for item in ids[1:]:
        candidate = f"{current}, {item}"
        if len(candidate) <= max_line_len:
            current = candidate
        else:
            lines.append(current)
            current = item
    lines.append(current)
    return lines


def _short_leaf_label(cond: ConditionSpec) -> str:
    """Format a compact edge label for a leaf ``ConditionSpec`` omitting its parent ID."""
    if cond.equals is not None:
        return f"= {cond.equals}"
    if cond.not_equals is not None:
        return f"!= {cond.not_equals}"
    if cond.in_ is not None:
        if len(cond.in_) == 1:
            return f"in: {cond.in_[0]}"
        return f"in: [{', '.join(cond.in_)}]"
    if cond.not_in is not None:
        if len(cond.not_in) == 1:
            return f"not in: {cond.not_in[0]}"
        return f"not in: [{', '.join(cond.not_in)}]"
    if cond.contains_all is not None:
        return f"has all: [{', '.join(cond.contains_all)}]"
    if cond.gte is not None:
        return f">= {_format_number(cond.gte)}"
    if cond.gt is not None:
        return f"> {_format_number(cond.gt)}"
    if cond.lte is not None:
        return f"<= {_format_number(cond.lte)}"
    if cond.lt is not None:
        return f"< {_format_number(cond.lt)}"
    return cond.question or ""


def _emit_condition_edges(
    cond: ConditionSpec,
    target_node_id: str,
    lines: list[str],
    gate_counter: list[int],
) -> None:
    """Emit direct labeled edges or diamond logic gates for ``cond`` into ``target_node_id``."""
    refs = cond.referenced_questions()
    if len(refs) == 1:
        parent_id = next(iter(refs))
        if cond.question is not None:
            label = _short_leaf_label(cond)
        elif cond.not_ is not None and cond.not_.question is not None:
            label = f"NOT ({_short_leaf_label(cond.not_)})"
        else:
            label = cond.describe()
        lines.append(f'  {_node_id(parent_id)} -->|"{_sanitize_label(label)}"| {target_node_id}')
        return

    gate_counter[0] += 1
    gate_id = f"gate_{gate_counter[0]}"
    if cond.all is not None:
        lines.append(f'  {gate_id}{{"AND"}}')
        lines.append(f"  class {gate_id} logicGate")
        for child in cond.all:
            _emit_condition_edges(child, gate_id, lines, gate_counter)
        lines.append(f"  {gate_id} --> {target_node_id}")
        return
    if cond.any is not None:
        lines.append(f'  {gate_id}{{"OR"}}')
        lines.append(f"  class {gate_id} logicGate")
        for child in cond.any:
            _emit_condition_edges(child, gate_id, lines, gate_counter)
        lines.append(f"  {gate_id} --> {target_node_id}")
        return
    if cond.not_ is not None:
        lines.append(f'  {gate_id}{{"NOT"}}')
        lines.append(f"  class {gate_id} logicGate")
        _emit_condition_edges(cond.not_, gate_id, lines, gate_counter)
        lines.append(f"  {gate_id} --> {target_node_id}")


def render_taxonomy_mermaid(
    taxonomy: TaxonomyConfig,
    *,
    direction: DiagramDirection = "LR",
    relations_only: bool = False,
    fenced: bool = False,
) -> str:
    """Render a pure-schema Mermaid flowchart showing short class IDs and ``when`` relations.

    Question nodes list only the question ID, type, shortened answer IDs (no prose
    descriptions), and optional ``default_answer``. Multi-parent ``all``/``any``/``not``
    conditions emit compact diamond gate nodes; single-parent conditions use direct labeled edges.
    """
    if direction not in {"LR", "TD"}:
        raise ValueError(f"Unsupported diagram direction '{direction}'; expected 'LR' or 'TD'.")

    participating_ids: set[str] = set()
    for q in taxonomy.questions:
        if q.when is not None:
            participating_ids.add(q.id)
            participating_ids.update(q.dependencies())

    visible_ids = (
        participating_ids if relations_only else {q.id for q in taxonomy.questions}
    )
    visible_questions = [q for q in taxonomy.topological_order() if q.id in visible_ids]

    lines: list[str] = [f"flowchart {direction}"]
    if not visible_questions:
        lines.append('  empty["No conditional \'when\' relations defined"]')
    else:
        for question in visible_questions:
            nid = _node_id(question.id)
            header = _sanitize_label(f"{question.id} [{question.type.value}]")
            wrapped_answers = [
                _sanitize_label(row)
                for row in _wrap_answer_ids(_short_answer_ids(question))
            ]
            label_parts = [header, *wrapped_answers]
            if question.default_answer is not None:
                default_line = _sanitize_label(f"default: {', '.join(question.default_answer)}")
                label_parts.append(default_line)
            joined_label = "\\n".join(label_parts)
            lines.append(f'  {nid}["{joined_label}"]')
            lines.append(f"  class {nid} type_{question.type.value}")

        gate_counter = [0]
        for question in visible_questions:
            if question.when is not None:
                _emit_condition_edges(question.when, _node_id(question.id), lines, gate_counter)

        lines.extend(f"  {rule}" for rule in _TYPE_CLASS_DEFS)

    diagram = "\n".join(lines)
    if fenced:
        heading = _sanitize_label(f"{taxonomy.name} (v{taxonomy.version})")
        return f"# {heading}\n\n```mermaid\n{diagram}\n```\n"
    return f"{diagram}\n"
