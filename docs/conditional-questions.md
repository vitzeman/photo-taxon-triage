# Conditional Follow-Up Questions

Conditional follow-up questions let you gate any question in your taxonomy (or Python SDK call) on the answers to earlier questions using a structured `when` clause.

For example, instead of scoring every landscape, receipt, or screenshot for nudity, you can run `nudity_exposure_score` **only when `subjects` includes `person`**.

## Why Use Them

- **Faster classification on 8 GB GPUs:** Skipped questions are never sent to Ollama `/v1/systemone`, and wave 2 is skipped completely for images that don't match.
- **Cleaner labels and exports:** Images where a follow-up doesn't apply are marked **Skipped / N/A** instead of forcing a misleading fallback label.
- **Composable DAG chains:** Follow-ups can depend on other follow-ups (`A -> B -> C`) with automatic topological wave execution and cycle detection at load time.

---

## Minimal Quick Start

In your taxonomy YAML (see [`config/taxonomy.example.yaml`](../config/taxonomy.example.yaml)):

```yaml
questions:
  - id: subjects
    title: "Subjects & Contents"
    type: multilabel
    instructions: "Select every subject clearly visible in the image."
    threshold: 0.55
    options:
      person: "One or more people or human faces are clearly visible."
      pet_or_animal: "A dog, cat, bird, wildlife, or other animal is present."
      document_or_receipt: "A scanned document, printed page, bill, or receipt."

  - id: nudity_exposure_score
    title: "Nudity Exposure Level"
    type: score
    when:
      question: subjects
      in:
        - person
    instructions: "Rate the overall level of skin exposure or nudity visible on the detected person(s)."
    options:
      "1": "Fully covered in everyday, formal, or outerwear clothing."
      "2": "Casual warm-weather or athletic attire."
      "3": "Swimwear or beachwear."
      "4": "Lingerie, undergarments, or partial nudity."
      "5": "Fully nude with intimate areas clearly exposed."
```

Validate your schema and inspect the execution waves:

```bash
ptt validate-taxonomy --config config/taxonomy.example.yaml
```

Example output:

```text
Taxonomy OK: General Photo Library Taxonomy (v1.0)
Content hash: ...
Questions: 7 -> 20 SystemOne checks in 1 batch(es), 2 wave(s)
  - subjects [multilabel] (9 options)
  ...
  - nudity_exposure_score [score] (5 options) [when: subjects: person]
```

---

## Condition Syntax & Operators

A `when` clause is either a **leaf predicate** or a **compound combinator** (`all`, `any`, `not`).

### Leaf Predicates

Each leaf predicate specifies `question: <question_id>` and **exactly one** operator:

| Operator | Value Type | Meaning | Example |
| --- | --- | --- | --- |
| `equals` | scalar (`str`/`bool`/`int`/`float`) | Answer set contains this exact value | `{question: scene_type, equals: outdoor_nature}` |
| `not_equals` | scalar | Answer set does **not** contain this value | `{question: is_blurry_or_unusable, not_equals: true}` |
| `in` | non-empty list | At least one value is present (OR) | `{question: subjects, in: [person, pet_or_animal]}` |
| `not_in` | non-empty list | None of the values are present | `{question: scene_type, not_in: [digital_graphic, other]}` |
| `contains_all` | non-empty list | Every listed value is present (AND) | `{question: subjects, contains_all: [person, food_or_drink]}` |
| `gte` | number | Numeric `score` >= threshold | `{question: aesthetic_score, gte: 4}` |
| `gt` | number | Numeric `score` > threshold | `{question: aesthetic_score, gt: 3}` |
| `lte` | number | Numeric `score` <= threshold | `{question: nudity_exposure_score, lte: 2}` |
| `lt` | number | Numeric `score` < threshold | `{question: aesthetic_score, lt: 3}` |

### YAML Scalar Coercion

YAML parses bare `true`/`false` as booleans and `1`–`5` as integers. The validator coerces them automatically to canonical string answer IDs:

- `true` → `"true"`, `false` → `"false"` (for `boolean` questions)
- `4` → `"4"` (for `score` / option IDs)
- Numeric operators (`gte`, `gt`, `lte`, `lt`) reject booleans (`true`/`false`) and require the parent question to be a `score` question whose option IDs are all numeric.

### Compound Combinators

Combinators can be nested arbitrarily. Each mapping may contain only **one** combinator key and cannot mix combinator keys with leaf keys (`question`, `equals`, etc.):

- `all: [cond1, cond2, ...]` — logical AND (non-empty list)
- `any: [cond1, cond2, ...]` — logical OR (non-empty list)
- `not: cond` — logical negation

---

## Worked Setups

### 1. Single-Parent Gating (Run Only When Subject Matches)

```yaml
- id: vehicle_type
  type: choice
  when:
    question: subjects
    in: [vehicle]
  instructions: "What kind of vehicle is shown?"
  options:
    car: "Car, SUV, van, or truck."
    bicycle: "Bicycle or e-bike."
    motorcycle: "Motorcycle or scooter."
    other: "Boat, train, plane, or other vehicle."
```

### 2. Compound `all` / `any` / `not` Logic

Run a portrait-lighting check only when a person is visible, the image is **not** blurry, and it is **not** a digital graphic:

```yaml
- id: portrait_framing
  type: choice
  when:
    all:
      - question: subjects
        in: [person]
      - not:
          question: is_blurry_or_unusable
          equals: true
      - question: scene_type
        not_in: [digital_graphic]
  instructions: "How is the main person framed?"
  options:
    close_up: "Head and shoulders close-up."
    half_body: "Waist-up or torso framing."
    full_body: "Full body visible."
```

### 3. Numeric Score Threshold

Run a print-worthiness check only on high-scoring photos:

```yaml
- id: print_worthy
  type: boolean
  when:
    question: aesthetic_score
    gte: 4
  instructions: "Is this photo strong enough to print and frame?"
  threshold: 0.65
```

### 4. Multi-Hop DAG Chains (`A -> B -> C`)

Questions execute automatically in topological waves regardless of their order in the YAML file:

```yaml
- id: subjects
  type: multilabel
  instructions: "Select visible subjects."
  options:
    person: "Human visible."
    pet_or_animal: "Animal visible."

- id: animal_species
  type: choice
  when:
    question: subjects
    in: [pet_or_animal]
  instructions: "Which species is dominant?"
  options:
    dog: "Dog."
    cat: "Cat."
    other: "Other animal."

- id: dog_activity
  type: choice
  when:
    question: animal_species
    equals: dog
  instructions: "What is the dog doing?"
  options:
    sleeping: "Sleeping or resting."
    playing: "Running or playing."
    posing: "Sitting or looking at camera."
```

Here Wave 1 runs `subjects`, Wave 2 runs `animal_species` (only if `pet_or_animal` matched), and Wave 3 runs `dog_activity` (only if `animal_species == dog`).

### 5. Optional `default_answer` vs. Pure `Skipped / N/A`

By default, a skipped question has `skipped: true` and `effective_answers: []` (empty / N/A).

If you want downstream consumers or exports to receive a fallback answer while still marking the question as skipped, add `default_answer`:

- Single string/scalar for `choice`, `score`, or `boolean` (e.g., `default_answer: "1"` or `default_answer: false`)
- List of strings for `multilabel` (e.g., `default_answer: [none]`)

```yaml
- id: nudity_exposure_score
  type: score
  when:
    question: subjects
    in: [person]
  default_answer: "1"
  instructions: "Rate skin exposure or nudity."
  options:
    "1": "No person or fully covered."
    "2": "Casual attire."
    "3": "Swimwear."
    "4": "Partial nudity."
    "5": "Full nudity."
```

> **Chaining note:** In a multi-hop chain `A -> B -> C`, if `B` is skipped **with** a `default_answer`, `C`'s condition evaluates against `B`'s effective answer (including that `default_answer`). Without `default_answer`, `B`'s effective answers are empty `[]`, so positive checks (`equals`, `in`, `contains_all`, numeric comparisons) evaluate to `false` and `C` is also skipped.

---

## Validation Rules

At YAML load time (and in SDK `decide()`), the validator strictly rejects:

- Unknown parent `question` IDs
- Self-dependencies (`question: my_id` inside `my_id.when`)
- Circular dependencies across any number of questions (`A -> B -> A`, `A -> B -> C -> A`)
- Unknown option IDs in `equals`, `not_equals`, `in`, `not_in`, `contains_all`, or `default_answer`
- Numeric operators (`gte`, `gt`, `lte`, `lt`) on non-`score` questions or scores with non-numeric option IDs
- `default_answer` defined on a question without a `when` clause
- Mixing combinators (`all`/`any`/`not`) with leaf predicates in the same mapping

---

## Runtime Behavior

### Effective Answers & Manual Overrides

Conditions evaluate against each parent's **effective answer** (AI prediction overlaid with manual overrides):

- **Parent flipped `true → false` (e.g. you uncheck `person`):**
  - The follow-up dynamically resolves as `skipped: true` (stale AI predictions are ignored and cannot be manually overridden while skipped; the API returns HTTP `400`).
  - Existing `manual_overrides` rows on the follow-up are **never deleted**—if you later restore `person`, your previous manual edit reappears.
  - The next AI classification run deletes stale AI rows for the skipped follow-up.
- **Parent flipped `false → true` (e.g. you check `person`):**
  - If the follow-up lacks predictions, the image's status immediately transitions from `classified` → `pending` without blocking your UI edit on GPU inference.
  - `ImageDetailModal` shows a **Pending — click refresh to classify** hint on the newly applicable follow-up, and the next `new_only` batch fills only the missing follow-up.
- **Image status:** An image is `classified` as soon as every **applicable** (non-skipped) question has a prediction.

### Batch Modes & Targeted Runs (`-q` / `question_ids`)

- **Full run (`question_ids` omitted):** Executes wave-by-wave using `taxonomy.state_prompt` unchanged across waves. Skipped questions are omitted from `/v1/systemone` calls.
- **Targeting a follow-up (`ptt classify -q nudity_exposure_score --mode new_only`):**
  - If a prerequisite ancestor (`subjects`) is missing on an image, the pipeline automatically runs that missing ancestor first, then runs the follow-up only if its condition is met.
  - Images whose parent is already resolved and unmet are skipped (`0` backend calls).
- **Targeting a parent (`-q subjects`):** Only re-runs the parent. If a follow-up newly becomes applicable without predictions, the image becomes `pending` for a later run.
- **`taxonomy_changed` mode:** Re-runs a conditional question only on images where it is applicable (never wastes GPU calls on skipped images). Editing `when` or `default_answer` updates that question's hash automatically.

---

## Web UI & Exports

- **Taxonomy & Export tab:** Displays each question's `Runs when:` expression and optional `Default when skipped:` value.
- **Pipeline tab:** Conditional target-question pills show a `↳` prefix and hover tooltip with the condition. Missing counts (`question_missing_counts`) count only **applicable** images missing predictions.
- **Gallery filter:** When you select a conditional question in the **Question** dropdown, the **Answer** dropdown includes **Skipped / N/A** (`GET /api/images?question_id=<id>&answer_id=__skipped__`).
- **Image Detail modal:** Skipped follow-ups appear dimmed/collapsed with a `Skipped (requires ...)` badge (and `Default: ...` if configured) and are read-only while unmet.
- **JSON export:** Each question entry includes `"skipped": true|false` and `"skip_reason": "<description>" | null`.
- **CSV export:** Adds a `q:<question_id>:skipped` column (`True`/`False`). The `q:<question_id>` column is empty when skipped unless `default_answer` is set.

---

## Graph Visualization & Mermaid Export

Inspect your taxonomy structure and `when` relations visually as a **pure-schema** graph (short question IDs, types, all short answer IDs without prose descriptions, and optional `default_answer` badges — never mixed with live dataset counts).

- **Web UI (`Taxonomy & Export` tab):** Interactive zero-dependency SVG DAG at the top of the tab with:
  - `LR` / `TD` layout direction toggle
  - `All questions` / `Relations only` scope toggle
  - Triggering answer pills highlighted with an amber indicator inside parent nodes
  - Hover to trace upstream/downstream dependency paths; click any node to scroll to its card below
  - **Copy Mermaid**, **Download `.mmd`**, **Download `.md`** (fenced Markdown), **Download `.svg`**, and a collapsible **Mermaid Source** preview
- **REST API:** `GET /api/taxonomy/mermaid?direction=LR&relations_only=false&format=mmd&download=false`
  - `direction`: `LR` (default) or `TD`
  - `relations_only`: `false` (default) or `true`
  - `format`: `mmd` (default, `text/plain`) or `md` (fenced Markdown, `text/markdown`)
  - `download`: `true` attaches `Content-Disposition: attachment; filename="taxonomy.<ext>"`
- **CLI (offline, no DB required):**

```bash
# Print Mermaid flowchart to stdout
ptt taxonomy-mermaid --config config/taxonomy.example.yaml

# Top-to-bottom, relations only, wrapped in Markdown ```mermaid fence
ptt taxonomy-mermaid \
  --config config/taxonomy.example.yaml \
  --direction TD \
  --relations-only \
  --fenced \
  --output taxonomy-relations.md
```

Example output (`--relations-only`):

```mermaid
flowchart LR
  q_subjects["subjects [multilabel]\nperson, pet_or_animal\nfood_or_drink, vehicle\nbuilding_or_architecture\nnature_landscape\ndocument_or_receipt\nscreenshot_or_ui, text_heavy"]
  class q_subjects type_multilabel
  q_nudity_exposure_score["nudity_exposure_score [score]\n1, 2, 3, 4, 5"]
  class q_nudity_exposure_score type_score
  q_subjects -->|"in: person"| q_nudity_exposure_score
  classDef type_multilabel fill:#1e1b4b,stroke:#818cf8,color:#e0e7ff,stroke-width:1.5px
  classDef type_choice fill:#083344,stroke:#22d3ee,color:#cffafe,stroke-width:1.5px
  classDef type_boolean fill:#4c0519,stroke:#fb7185,color:#ffe4e6,stroke-width:1.5px
  classDef type_score fill:#451a03,stroke:#fbbf24,color:#fef3c7,stroke-width:1.5px
  classDef logicGate fill:#1e293b,stroke:#94a3b8,color:#f8fafc,stroke-width:1.5px
```

For multi-parent compound `all` / `any` / `not` conditions, compact `AND` / `OR` / `NOT` diamond gate nodes connect each parent predicate into the follow-up question.

---

## Standalone Python SDK

Both `ClefClient` and `AsyncClefClient` support `when` and `default_answer` on `ChoiceQuestion`, `MultiLabelQuestion`, `BoolQuestion`, `ScoreQuestion`, raw dicts, and `classify_from_yaml()`:

```python
from image_classifier import (
    ChoiceQuestion,
    ClefClient,
    MultiLabelQuestion,
    ScoreQuestion,
    SkippedAnswer,
)

with ClefClient(base_url="http://localhost:11434", model="clef-flash") as client:
    result = client.decide(
        state="Inspect the attached photo.",
        images="photo.jpg",
        questions={
            "subjects": MultiLabelQuestion(
                instructions="Which subjects are visible?",
                threshold=0.55,
                options={"person": "Human visible", "vehicle": "Car or bike"},
            ),
            "nudity": ScoreQuestion(
                instructions="Rate skin exposure.",
                when={"question": "subjects", "in": ["person"]},
                options={"1": "Covered", "2": "Casual", "3": "Swimwear", "4": "Partial", "5": "Full"},
            ),
            "vehicle_kind": ChoiceQuestion(
                instructions="Type of vehicle?",
                when={"question": "subjects", "in": ["vehicle"]},
                default_answer="none",
                options={"car": "Car", "bike": "Bike", "none": "No vehicle"},
            ),
        },
    )

    if result.is_skipped("nudity"):
        print("nudity skipped:", result.skipped["nudity"])
    assert isinstance(result["vehicle_kind"], SkippedAnswer) or True
    print(result.values_dict())
    print(result.to_dict())
```

For `asyncio`, swap `ClefClient` for `AsyncClefClient` and `await client.decide(...)`. Calling `client.classify_from_yaml("config/taxonomy.example.yaml", images="photo.jpg")` automatically runs conditional waves defined in the YAML file.
