"""Demo script showing how to call Clef-Flash from Python for single and multi-image tasks.

Subcommands (with Ollama serving ``clef-flash`` on http://localhost:11434):
    python examples/clef_python_api_demo.py scene
    python examples/clef_python_api_demo.py scene img1.jpg img2.jpg img3.jpg
    python examples/clef_python_api_demo.py scene img1.jpg ... img5.jpg --sample
    python examples/clef_python_api_demo.py scene img1.jpg img2.jpg \
        --yaml config/taxonomy.example.yaml
    python examples/clef_python_api_demo.py scene img1.jpg img2.jpg --json
    python examples/clef_python_api_demo.py demos
    python examples/clef_python_api_demo.py demos /path/to/photo.jpg
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import httpx

from image_classifier import (
    AsyncClefClient,
    BoolAnswer,
    BoolQuestion,
    ChoiceAnswer,
    ChoiceQuestion,
    ClefClient,
    ClefDecisionResult,
    MultiLabelAnswer,
    MultiLabelQuestion,
    ScoreAnswer,
    ScoreQuestion,
)

MAX_SYSTEMONE_IMAGES = 4
DEMO_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def _default_demo_images_dir() -> Path:
    """Return the bundled demo images directory alongside this script."""
    return Path(__file__).resolve().parent / "images"


def _discover_demo_images() -> list[Path]:
    """Return sorted bundled demo image paths from ``examples/images``."""
    demo_dir = _default_demo_images_dir()
    if not demo_dir.is_dir():
        return []
    return sorted(
        path
        for path in demo_dir.iterdir()
        if path.is_file() and path.suffix.lower() in DEMO_IMAGE_SUFFIXES
    )


def _humanize(label: str) -> str:
    """Convert an identifier slug like ``outdoor_nature`` into readable prose."""
    return label.replace("_", " ").replace("-", " ")


def _join_prose(items: list[str]) -> str:
    """Join a list of phrases into natural English prose."""
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return f"{', '.join(items[:-1])}, and {items[-1]}"


def select_scene_images(
    paths: list[Path],
    *,
    sample: bool = False,
) -> tuple[list[Path], bool]:
    """Validate image paths and enforce Ollama's 1-4 image limit (optionally sampling)."""
    if not paths:
        raise ValueError("Provide at least one image path.")
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Image file not found: {path}")

    if len(paths) <= MAX_SYSTEMONE_IMAGES:
        return paths, False

    if not sample:
        raise ValueError(
            f"Ollama /v1/systemone accepts at most {MAX_SYSTEMONE_IMAGES} images per request "
            f"(got {len(paths)}). Pass --sample to evenly select {MAX_SYSTEMONE_IMAGES} images."
        )

    indices = [
        round(i * (len(paths) - 1) / (MAX_SYSTEMONE_IMAGES - 1))
        for i in range(MAX_SYSTEMONE_IMAGES)
    ]
    return [paths[i] for i in indices], True


def build_scene_questions(*, multi_image: bool) -> dict[str, Any]:
    """Build the default multi-image scene classification question schema."""
    questions: dict[str, Any] = {}
    if multi_image:
        questions["same_scene"] = BoolQuestion(
            instructions=(
                "Do all provided images depict the same coherent location, event, or scene "
                "(from different angles or moments)?"
            ),
            threshold=0.55,
            true_criteria="All images clearly belong to the same location, room, event, or scene.",
            false_criteria="The images show unrelated locations or completely different subjects.",
        )

    questions["setting"] = ChoiceQuestion(
        instructions=(
            "Which single setting best characterizes the overall scene shown across the image(s)?"
        ),
        options={
            "indoor": "Inside a building, room, venue, or enclosed interior",
            "outdoor_urban": "Outdoors in a city, street, plaza, or built environment",
            "outdoor_nature": "Outdoors in nature, mountains, forest, park, or countryside",
            "mixed_indoor_outdoor": "Views span both indoor and outdoor areas of the location",
            "digital_or_document": "Screenshots, diagrams, documents, or digital graphics",
        },
    )
    questions["subjects"] = MultiLabelQuestion(
        instructions=(
            "Which subjects or elements are visible across any of the provided image(s)?"
        ),
        threshold=0.55,
        options={
            "people": "One or more people",
            "animals": "Pets, birds, or wildlife",
            "vehicles": "Cars, trains, bicycles, boats, or aircraft",
            "architecture": "Buildings, facades, interiors, bridges, or monuments",
            "nature_landscape": "Trees, mountains, plants, sky, or natural terrain",
            "water_or_coast": "Ocean, lake, river, pool, or waterfront",
            "food_dining": "Food, drinks, dining tables, or market stalls",
            "signage_or_text": {
                "description": "Prominent signs, menus, labels, or readable text",
                "threshold": 0.65,
            },
        },
    )
    questions["lighting_weather"] = ChoiceQuestion(
        instructions="What is the dominant lighting or weather condition in the scene?",
        options={
            "bright_sunny": "Bright direct sunlight or clear daytime sky",
            "overcast_diffused": "Soft cloudy, shaded, or diffused daylight",
            "golden_hour": "Warm low-angle sunrise or sunset light",
            "night_or_evening": "Nighttime, dusk, or dark ambient lighting",
            "indoor_artificial": "Lit primarily by indoor lamps, fixtures, or screens",
        },
    )
    questions["atmosphere"] = MultiLabelQuestion(
        instructions=(
            "Which atmosphere or photographic traits describe this set of image(s)?"
        ),
        threshold=0.58,
        options={
            "crowded_lively": "Busy, social, bustling, or crowded activity",
            "calm_peaceful": "Quiet, serene, uncluttered, or relaxed mood",
            "scenic_panoramic": "Wide scenic vistas, landmarks, or travel views",
            "candid_activity": "Natural unposed action, walking, or everyday moments",
            "close_detail": "Close-up framing focusing on specific objects or textures",
        },
    )
    questions["has_quality_issues"] = BoolQuestion(
        instructions=(
            "Are any of the provided image(s) severely blurry, obstructed, or poorly exposed?"
        ),
        threshold=0.65,
    )
    questions["scene_quality"] = ScoreQuestion(
        instructions=(
            "Rate the overall visual and photographic quality of the scene capture "
            "from 1 (very poor) to 5 (excellent)."
        ),
        options={
            "1": "Very poor: accidental, unreadable, or unusable",
            "2": "Below average: noticeable blur, awkward framing, or bad exposure",
            "3": "Average: clear everyday documentation of the scene",
            "4": "Good: well-composed, clear, visually appealing views",
            "5": "Excellent: standout photography and lighting across the scene",
        },
    )
    return questions


def synthesize_scene_summary(
    result: ClefDecisionResult,
    image_count: int,
    *,
    custom_yaml: bool,
) -> str:
    """Synthesize a readable scene description from Clef-Flash's structured answers."""
    noun = "image" if image_count == 1 else "images"

    if custom_yaml:
        parts: list[str] = []
        for q_id, ans in result.answers.items():
            label = _humanize(q_id)
            if isinstance(ans, ChoiceAnswer):
                prob = ans.probabilities.get(ans.choice)
                pct = f" ({round(prob * 100)}%)" if prob is not None else ""
                parts.append(f"{label}: {_humanize(ans.choice)}{pct}")
            elif isinstance(ans, MultiLabelAnswer):
                if ans.selected:
                    items = _join_prose([_humanize(x) for x in ans.selected])
                    parts.append(f"{label}: {items}")
                else:
                    parts.append(f"{label}: none above threshold")
            elif isinstance(ans, BoolAnswer):
                verdict = "yes" if ans.value else "no"
                parts.append(f"{label}: {verdict} ({round(ans.probability * 100)}%)")
            elif isinstance(ans, ScoreAnswer):
                num = f", expected {ans.numeric_score:.2f}" if ans.numeric_score is not None else ""
                parts.append(f"{label}: {ans.score}{num}")
        joined = "; ".join(parts)
        return f"Scene summary across {image_count} {noun}: {joined}."

    sentences: list[str] = []
    same = result.get("same_scene")
    setting = result.get("setting")
    lighting = result.get("lighting_weather")

    lead_parts: list[str] = []
    if isinstance(same, BoolAnswer) and image_count > 1:
        pct = round(same.probability * 100)
        if same.value:
            lead_parts.append(
                f"These {image_count} {noun} appear to show the same coherent scene ({pct}%)"
            )
        else:
            lead_parts.append(
                f"These {image_count} {noun} may depict distinct scenes (coherence {pct}%)"
            )
    else:
        lead_parts.append(f"This {noun}")

    if isinstance(setting, ChoiceAnswer):
        setting_text = _humanize(setting.choice)
        if isinstance(lighting, ChoiceAnswer):
            lighting_text = _humanize(lighting.choice)
            lead_parts.append(f"captures a {setting_text} setting under {lighting_text} lighting.")
        else:
            lead_parts.append(f"captures a {setting_text} setting.")
    elif isinstance(lighting, ChoiceAnswer):
        lead_parts.append(f"is lit by {_humanize(lighting.choice)} lighting.")
    else:
        lead_parts.append("was evaluated successfully.")
    sentences.append(" ".join(lead_parts))

    subjects = result.get("subjects")
    atmosphere = result.get("atmosphere")
    detail_bits: list[str] = []
    if isinstance(subjects, MultiLabelAnswer):
        if subjects.selected:
            detail_bits.append(
                f"Visible elements include {_join_prose([_humanize(s) for s in subjects.selected])}"
            )
        else:
            detail_bits.append("No primary subject crossed the confidence threshold")
    if isinstance(atmosphere, MultiLabelAnswer) and atmosphere.selected:
        mood_text = _join_prose([_humanize(m) for m in atmosphere.selected])
        detail_bits.append(f"with a {mood_text} feel")
    if detail_bits:
        sentences.append(" ".join(detail_bits) + ".")

    quality = result.get("scene_quality")
    issues = result.get("has_quality_issues")
    qual_bits: list[str] = []
    if isinstance(quality, ScoreAnswer):
        if quality.numeric_score is not None:
            qual_bits.append(
                f"Overall quality is rated {quality.score}/5 (expected {quality.numeric_score:.2f})"
            )
        else:
            qual_bits.append(f"Overall quality is rated {quality.score}/5")
    if isinstance(issues, BoolAnswer):
        pct = round(issues.probability * 100)
        if issues.value:
            qual_bits.append(f"with possible blur or exposure issues flagged ({pct}%)")
        else:
            qual_bits.append(f"with no major blur or exposure issues flagged ({pct}%)")
    if qual_bits:
        sentences.append(", ".join(qual_bits) + ".")

    return " ".join(sentences)


def format_scene_report(
    result: ClefDecisionResult,
    selected_paths: list[Path],
    *,
    total_input_count: int,
    sampled: bool,
    summary: str,
) -> str:
    """Render a readable terminal report combining the synthesized summary and raw scores."""
    lines: list[str] = [f"Model: {result.model}"]
    if sampled:
        lines.append(
            f"Evaluated images (sampled {len(selected_paths)} of {total_input_count} provided):"
        )
    else:
        lines.append(f"Evaluated images ({len(selected_paths)}):")
    for idx, path in enumerate(selected_paths, start=1):
        lines.append(f"  [{idx}] {path}")

    lines.extend(["", "Scene Description:", f"  {summary}", "", "Structured Breakdown:"])

    for q_id, ans in result.answers.items():
        if isinstance(ans, ChoiceAnswer):
            top_prob = ans.probabilities.get(ans.choice, 0.0)
            conf = f", conf {round(ans.confidence * 100)}%" if ans.confidence is not None else ""
            lines.append(f"  - {q_id} [choice]: {ans.choice} ({round(top_prob * 100)}%{conf})")
            ordered = sorted(ans.probabilities.items(), key=lambda kv: kv[1], reverse=True)
            dist = ", ".join(f"{k}: {round(p * 100)}%" for k, p in ordered)
            lines.append(f"      {dist}")
        elif isinstance(ans, MultiLabelAnswer):
            selected_str = ", ".join(ans.selected) if ans.selected else "(none)"
            lines.append(f"  - {q_id} [multilabel]: {selected_str}")
            ordered = sorted(ans.probabilities.items(), key=lambda kv: kv[1], reverse=True)
            dist = ", ".join(
                f"{k}: {round(p * 100)}% (>={round(ans.thresholds[k] * 100)}%)"
                for k, p in ordered
            )
            lines.append(f"      {dist}")
        elif isinstance(ans, BoolAnswer):
            lines.append(
                f"  - {q_id} [boolean]: {ans.value} "
                f"(P(yes)={round(ans.probability * 100)}%, threshold={round(ans.threshold * 100)}%)"
            )
        elif isinstance(ans, ScoreAnswer):
            num = f", expected={ans.numeric_score:.2f}" if ans.numeric_score is not None else ""
            conf = f", conf {round(ans.confidence * 100)}%" if ans.confidence is not None else ""
            lines.append(f"  - {q_id} [score]: {ans.score}{num}{conf}")
            dist = ", ".join(f"{k}: {round(p * 100)}%" for k, p in ans.probabilities.items())
            lines.append(f"      {dist}")

    if result.usage:
        lines.extend(
            [
                "",
                "Usage: "
                f"input_tokens={result.usage.get('input_tokens', 0)}, "
                f"output_tokens={result.usage.get('output_tokens', 0)}",
            ]
        )
    return "\n".join(lines)


def demo_text_and_json_routing(client: ClefClient) -> None:
    """Example 1: Text and structured JSON evaluation without any images."""
    ticket = {
        "subject": "App crashes on PDF export",
        "body": "Whenever I click Export -> PDF on macOS, the window disappears.",
        "customer_tier": "enterprise",
    }

    result = client.decide(
        state=ticket,
        questions={
            "department": ChoiceQuestion(
                instructions="Which team should handle this support ticket?",
                options={
                    "engineering": "Software bugs, crashes, or regressions",
                    "billing": "Invoices, refunds, or subscription questions",
                    "sales": "Upgrades, quotes, or new licenses",
                },
            ),
            "is_urgent": BoolQuestion(
                instructions="Is the customer blocked from completing core work?",
                threshold=0.6,
            ),
            "severity": ScoreQuestion(
                instructions="Rate issue severity from 1 (minor) to 3 (critical).",
                options={
                    "1": "Minor cosmetic issue or question",
                    "2": "Degraded workflow with workaround",
                    "3": "Crash or complete blocker",
                },
            ),
        },
    )

    print("Text/JSON routing:", result.values_dict())
    print("Urgent probability:", result["is_urgent"].to_dict())


def demo_image_multiquestion(client: ClefClient, image_path: Path) -> None:
    """Example 2: Ask multiple typed questions about an image in a single call."""
    result = client.decide(
        state="Inspect this image carefully.",
        images=image_path,
        questions={
            "scene": ChoiceQuestion(
                instructions="Where was this photo taken?",
                options={
                    "indoor": "Inside a building or room",
                    "outdoor": "Outside in open air",
                    "screenshot": "Digital screen capture or graphic",
                },
            ),
            "subjects": MultiLabelQuestion(
                instructions="Which subjects are clearly visible?",
                threshold=0.55,
                options={
                    "person": "One or more people",
                    "animal": "A pet or wild animal",
                    "text": {"description": "Readable text or signage", "threshold": 0.65},
                },
            ),
            "is_blurry": BoolQuestion(
                instructions="Is the image severely blurry or unusable?",
                threshold=0.65,
            ),
        },
    )
    print("Image multi-question:", result.values_dict())


def demo_from_yaml(client: ClefClient, image_path: Path) -> None:
    """Example 3: Reuse the repository's YAML taxonomy directly in Python."""
    yaml_path = Path(__file__).resolve().parent.parent / "config" / "taxonomy.example.yaml"
    result = client.classify_from_yaml(yaml_path, images=image_path)
    print("From YAML:", result.values_dict())


async def demo_async(
    image_path: Path | None,
    *,
    base_url: str = "http://localhost:11434",
    model: str = "clef-flash",
) -> None:
    """Example 4: Asynchronous usage with AsyncClefClient."""
    async with AsyncClefClient(base_url=base_url, model=model) as client:
        choice = await client.classify_choice(
            {"positive": "Happy or praising", "negative": "Frustrated or complaining"},
            instructions="What is the sentiment of this message?",
            state="This tool saves me hours every week!",
        )
        print("Async sentiment:", choice.choice, choice.probabilities)

        if image_path is not None:
            is_doc = await client.check_bool(
                "Is this image primarily a document, receipt, or screenshot?",
                images=image_path,
            )
            print("Async is_doc:", is_doc.value, f"({is_doc.probability:.2f})")


def run_scene_command(
    args: argparse.Namespace,
    *,
    transport: httpx.BaseTransport | None = None,
) -> int:
    """Execute the ``scene`` subcommand over 1-4 joint images (or sampled >4)."""
    if args.images:
        input_paths = [Path(p) for p in args.images]
        sample_flag = args.sample
    else:
        input_paths = _discover_demo_images()
        if not input_paths:
            print(
                f"Error: No demo images found in {_default_demo_images_dir()}. "
                "Provide 1-4 image paths explicitly.",
                file=sys.stderr,
            )
            return 2
        sample_flag = len(input_paths) > MAX_SYSTEMONE_IMAGES or args.sample
    try:
        selected_paths, sampled = select_scene_images(input_paths, sample=sample_flag)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    if args.yaml is not None and not Path(args.yaml).is_file():
        print(f"Error: YAML taxonomy file not found: {args.yaml}", file=sys.stderr)
        return 2

    multi_image = len(selected_paths) > 1
    max_dim = args.max_dim if args.max_dim is not None else (768 if multi_image else 1024)

    with ClefClient(
        base_url=args.base_url,
        model=args.model,
        max_image_dim=max_dim,
        transport=transport,
    ) as client:
        health = client.check_health()
        if not health.ok or not health.model_ready:
            print(f"Error: {health.detail}", file=sys.stderr)
            return 1

        if args.yaml is not None:
            state = (
                f"Evaluate the attached set of {len(selected_paths)} images jointly as one scene."
                if multi_image
                else None
            )
            result = client.classify_from_yaml(
                args.yaml,
                images=selected_paths,
                state=state,
            )
            custom_yaml = True
        else:
            state = (
                f"You are given {len(selected_paths)} images depicting a scene from multiple "
                "views or moments. Evaluate all images jointly as one unified scene."
                if multi_image
                else "Analyze the attached image as a scene using only visual evidence."
            )
            result = client.decide(
                build_scene_questions(multi_image=multi_image),
                state=state,
                images=selected_paths,
            )
            custom_yaml = False

    summary = synthesize_scene_summary(
        result,
        len(selected_paths),
        custom_yaml=custom_yaml,
    )

    if args.json:
        payload = {
            "images": [str(p) for p in selected_paths],
            "input_count": len(input_paths),
            "sampled": sampled,
            "summary": summary,
            "values": result.values_dict(),
            "details": result.to_dict(),
        }
        print(json.dumps(payload, indent=2))
    else:
        print(
            format_scene_report(
                result,
                selected_paths,
                total_input_count=len(input_paths),
                sampled=sampled,
                summary=summary,
            )
        )
    return 0


def run_demos_command(args: argparse.Namespace) -> int:
    """Execute the original text, JSON, YAML, and async SDK demos."""
    if args.image:
        image_path: Path | None = Path(args.image)
    else:
        demo_images = _discover_demo_images()
        image_path = demo_images[0] if demo_images else None
    if image_path is not None and not image_path.is_file():
        print(f"Error: Image file not found: {image_path}", file=sys.stderr)
        return 2

    with ClefClient(base_url=args.base_url, model=args.model) as client:
        health = client.check_health()
        print("Health:", health.detail)
        if not health.ok or not health.model_ready:
            return 1

        demo_text_and_json_routing(client)
        if image_path is not None:
            demo_image_multiquestion(client, image_path)
            demo_from_yaml(client, image_path)

    asyncio.run(demo_async(image_path, base_url=args.base_url, model=args.model))
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser with explicit ``scene`` and ``demos`` subcommands."""
    parser = argparse.ArgumentParser(
        description="Clef-Flash Python API demo and multi-image scene classifier."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    scene_parser = subparsers.add_parser(
        "scene",
        help="Classify and describe a scene from 1-4 images jointly.",
    )
    scene_parser.add_argument(
        "images",
        nargs="*",
        help=(
            "1-4 image file paths of the scene (or >4 with --sample; "
            "defaults to bundled examples/images)."
        ),
    )
    scene_parser.add_argument(
        "--yaml",
        default=None,
        help="Optional path to a custom YAML taxonomy file.",
    )
    scene_parser.add_argument(
        "--sample",
        action="store_true",
        help="Evenly sample 4 images when more than 4 paths are provided.",
    )
    scene_parser.add_argument(
        "--json",
        action="store_true",
        help="Print structured JSON output instead of a terminal report.",
    )
    scene_parser.add_argument(
        "--base-url",
        default="http://localhost:11434",
        help="Ollama base URL (default: http://localhost:11434).",
    )
    scene_parser.add_argument(
        "--model",
        default="clef-flash",
        help="Ollama model tag (default: clef-flash).",
    )
    scene_parser.add_argument(
        "--max-dim",
        type=int,
        default=None,
        help="Max image dimension before encoding (default: 768 multi-image, 1024 single).",
    )

    demos_parser = subparsers.add_parser(
        "demos",
        help="Run the existing text, JSON, YAML, and async SDK demos.",
    )
    demos_parser.add_argument(
        "image",
        nargs="?",
        default=None,
        help=(
            "Optional single image path for image-based demo snippets "
            "(defaults to the first image in examples/images/)."
        ),
    )
    demos_parser.add_argument(
        "--base-url",
        default="http://localhost:11434",
        help="Ollama base URL (default: http://localhost:11434).",
    )
    demos_parser.add_argument(
        "--model",
        default="clef-flash",
        help="Ollama model tag (default: clef-flash).",
    )
    return parser


def main(
    argv: list[str] | None = None,
    *,
    transport: httpx.BaseTransport | None = None,
) -> int:
    """Parse CLI arguments and dispatch to ``scene`` or ``demos``."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "scene":
        return run_scene_command(args, transport=transport)
    return run_demos_command(args)


if __name__ == "__main__":
    raise SystemExit(main())
