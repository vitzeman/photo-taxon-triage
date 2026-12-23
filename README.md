# Photo Taxon Triage (PTT)
![image](docs/images/main_preview.png)
A customizable, self-hosted **multi-question closed-set image classification pipeline** designed for consumer GPUs such as the **NVIDIA RTX 3070 (8 GB VRAM)**.

It evaluates every image against a YAML schema containing any combination of **multi-label**, **single-choice**, **boolean**, and **score** questions using Cloudflare's **Clef-Flash** decision model via Ollama's native `/v1/systemone` endpoint.

```mermaid
flowchart LR
  subgraph Inputs["Inputs"]
    direction TB
    Imgs[/"Input Image(s)<br/>(JPG, PNG, ...)"/]
    YAML["YAML Questions +<br/>Closed-Set Answers"]
  end

  Model(["Clef-Flash<br/>(Ollama)"])
  DB[("Local SQLite DB")]
  UI["Web UI<br/>(Browse & Override)"]
  Out[/"Labels &<br/>Probabilities"/]

  Imgs --> Model
  YAML --> Model
  Model -->|"Single-pass scores"| DB
  DB --> Out
  DB -->|"Browse"| UI
  UI -->|"Manual override"| DB


```

---

## Features

- **Multi-question YAML taxonomy with conditional follow-ups**: Mix `multilabel`, `choice`, `boolean`, and `score` questions in a single YAML file with optional per-question/per-option thresholds, structured `when` conditions (DAG wave execution), and optional `default_answer` fallbacks.
- **RTX 3070 (8 GB VRAM) tuned**: Uses `clef-flash` (`Q4_K_M`, ~6.5–7 GB VRAM), serializes Ollama requests (`OLLAMA_NUM_PARALLEL=1`, `OLLAMA_MAX_LOADED_MODELS=1`), downscales inference images (`MAX_INFERENCE_DIM=1024`), and chunks large question sets into bounded `/v1/systemone` batches.
- **Per-folder isolated SQLite databases & in-UI folder switcher**: Point `IMAGES_DIR` at a parent directory (e.g. `~/Pictures`) and switch between any folder or subfolder straight from the Web UI header (**Switch Folder...**) with no container restart. Each folder automatically gets its own SQLite database under `/data/datasets/<folder>-<hash>.db` (override with `DATASET_NAME` / `--dataset` or a custom `DATABASE_URL` such as PostgreSQL), with AI predictions kept separate from manual overrides and `reviewed` flags, plus `sha256`/`sha1` hashes for moved-file tracking and future Immich matching.
- **Modern Web UI (React + Vite + Tailwind)**:
  - **Gallery**: Filter by filename, status, reviewed state, minimum confidence, or any YAML question/answer facet.
  - **Detail / Review modal**: Full-size image viewer with keyboard shortcuts (`←` / `→` navigate, `R` toggle reviewed, `Esc` close), AI probability bars with threshold markers, inline overrides, per-question/global **Reset to AI**, and single-image **Re-classify**.
  - **Pipeline Dashboard**: Scan directory, launch incremental/selective classification jobs, monitor live progress/speed/ETA, pause/resume/cancel, pull `clef-flash`, and inspect errors.
  - **Taxonomy & Export**: Inspect the interactive pure-schema **Taxonomy Graph** (short class IDs & `when` relations, `LR`/`TD` toggle, `Relations only` filter, hover path tracing, click-to-card jump), export **Mermaid** (`.mmd`, fenced `.md`) or `.svg`, reload YAML changes from disk, and export resolved classifications as **JSON**, **CSV**, or Immich-compatible **`.xmp` sidecars** (download as `.zip` or write directly next to source images with non-destructive XML merge).
- **CLI entrypoint**: Headless scanning, validation, classification, export, and server launch via `ptt` (`image-classifier` remains available as an alias).
- **Extensible & Immich-ready**: Clean `ClassifierBackend`, `ImageSource`, and `SyncTarget` interfaces plus `external_source`, `external_id`, `sha1`, and `sha256` columns ready for future Immich asset ingestion and tag/album syncing.

---

## Quick Start (Docker Compose)

1. Clone the repository, copy the example env file, and point `IMAGES_DIR` at your photo folder:
   ```bash
   git clone https://github.com/vitzeman/photo-taxon-triage.git
   cd photo-taxon-triage
   cp .env.example .env
   ```
   `.env.example` defaults to `IMAGES_DIR=./examples/images` (13 bundled demo photos ready to try immediately). Change it to `/path/to/your/photos` when you're ready to classify your own library (mounted as `/images`; defaults to `IMAGES_MOUNT_MODE=rw` so in-place `.xmp` export works out of the box—set `IMAGES_MOUNT_MODE=ro` for strictly read-only mounting).

2. Start Ollama, pull `clef-flash`, and launch the app:
   ```bash
   docker compose up --build -d
   ```
   *(Requires [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) for GPU passthrough.)*

3. Open the Web UI at [http://localhost:8000](http://localhost:8000).
   - Go to **Pipeline** → **Start Scan** → **Start Classification**.
   - Browse, filter, and override labels in **Gallery**.

> **Note on Ollama version:** Clef-Flash uses `/v1/systemone`, introduced in Ollama `>=0.35.1`. If you point to an existing Ollama server, ensure it is up to date.

---

## Core Principle & Architecture

```mermaid
flowchart TD
    subgraph Inputs["1. Inputs"]
        Folders["Read-Only Image Folders (Local or NAS)"]
        YAML["Multi-Question YAML Taxonomy (multilabel, choice, boolean, score)"]
    end

    subgraph Pipeline["2. Preparation and Clef-Flash Inference"]
        Media["Media Processor (SHA-256 + SHA-1, WebP Thumbnails, 1024px Downscale)"]
        Compiler["SystemOne Batch Compiler (Bounded Question Chunks)"]
        Ollama["Ollama GPU: clef-flash (POST /v1/systemone Single-Pass Probabilities)"]
        Thumbs[("Shared Thumbnail Cache (/data/thumbnails)")]
    end

    subgraph Storage["3. Per-Folder Isolated SQLite (datasets/folder-hash.db)"]
        ImgTable[("images (metadata, hashes, external_id, reviewed)")]
        AIPreds[("ai_predictions (raw probabilities, confidence, taxonomy_hash)")]
        Overrides[("manual_overrides (human set / unset actions)")]
        Resolver["Effective Classification Resolver (Overlays Overrides onto AI Output)"]
    end

    subgraph Consumers["4. Interfaces, SDK, and Outputs"]
        WebUI["React Web UI (Gallery, Folder Switcher, Keyboard Review)"]
        CLI["Headless CLI (ptt)"]
        SDK["Standalone Python SDK (ClefClient / AsyncClefClient)"]
        Export["JSON and CSV Exporters"]
        Immich["Future Immich Sync (ImageSource / SyncTarget)"]
    end

    Folders --> Media
    Media --> Thumbs
    Media -->|"Metadata and Hashes"| ImgTable
    Media -->|"Base64 JPEG"| Ollama
    YAML --> Compiler
    Compiler -->|"Typed Schema"| Ollama
    Ollama -->|"Calibrated Probabilities"| AIPreds

    ImgTable --> Resolver
    AIPreds --> Resolver
    Overrides --> Resolver
    YAML -->|"Thresholds"| Resolver

    Resolver --> WebUI
    Thumbs --> WebUI
    WebUI -->|"Human Edits (Non-Destructive)"| Overrides
    WebUI -->|"Mark Reviewed"| ImgTable
    CLI -->|"Trigger Scan / Classify"| Media
    Resolver --> Export
    Resolver -.->|"SHA-1 and Tag Sync"| Immich
    Immich -.->|"Asset Ingestion"| Media
    SDK -->|"Direct Text, JSON, or 1-4 Images"| Ollama
```

- **Single-pass structured decisions (8 GB VRAM safe):** Instead of generating free-form text tokens, YAML questions compile into bounded `/v1/systemone` schemas evaluated alongside downscaled images in one forward pass on `clef-flash`.
- **Non-destructive human-in-the-loop overrides:** Model probabilities (`ai_predictions`) and human edits (`manual_overrides` + `reviewed`) live in separate tables; the resolver merges them dynamically so re-running classification never erases manual corrections.
- **Automatic per-folder isolation:** Every folder switched via `IMAGES_DIR` or the Web UI gets its own SQLite database (`datasets/<folder>-<hash>.db`) while sharing content-addressed SHA-256 WebP thumbnails and the loaded Ollama GPU model.


---

## YAML Taxonomy Schema

See [`config/taxonomy.example.yaml`](config/taxonomy.example.yaml) for a full multi-question example.

```yaml
version: "1.0"
name: "My Library Taxonomy"
state_prompt: "Analyze the attached image carefully based on visual evidence."
default_threshold: 0.55

questions:
  - id: subjects
    title: "Subjects"
    type: multilabel            # Multiple answers allowed (compiled to `noul` checks)
    instructions: "Select every subject visible in the image."
    threshold: 0.55
    options:
      person: "One or more people are clearly visible."
      document:
        description: "A scanned document or receipt."
        threshold: 0.70

  - id: scene_type
    title: "Scene"
    type: choice                # Mutually exclusive single answer
    instructions: "Pick the single best setting."
    options:
      indoor: "Captured indoors."
      outdoor: "Captured outdoors."

  - id: is_blurry
    title: "Blurry"
    type: boolean               # Yes / No probability check
    instructions: "Is the image severely blurry or unusable?"
    threshold: 0.65

  - id: aesthetic_score
    title: "Aesthetic Quality"
    type: score                 # Ordered rubric rating
    instructions: "Rate overall visual appeal."
    options:
      "1": "Very poor"
      "3": "Average"
      "5": "Excellent"

  - id: nudity_exposure_score
    title: "Nudity Exposure Level"
    type: score
    when:                       # Conditional follow-up: skipped unless a person is detected
      question: subjects
      in: [person]
    instructions: "Rate skin exposure or nudity visible on the detected person(s)."
    options:
      "1": "Fully covered"
      "5": "Fully nude"
```

After editing the YAML file on disk, click **Reload YAML from Disk** in the **Taxonomy & Export** tab (or run **Pipeline → Taxonomy changed** mode to re-classify images). See [`docs/conditional-questions.md`](docs/conditional-questions.md) for all `when` operators, compound `all`/`any`/`not` rules, multi-hop chains, and `default_answer`.

Each question also supports optional XMP export fields—`xmp_export: false` (exclude from `.xmp`) and `xmp_rating: true|false` (map a `1`–`5` `score` question to `<xmp:Rating>`)—which are excluded from `taxonomy_hash` so tweaking XMP export settings never forces GPU re-classification.

---

## Immich `.xmp` Sidecar Export

Export resolved classifications (AI predictions + manual overrides) into `<filename>.<ext>.xmp` sidecars ready for Immich automatic ingestion:

- **Web UI**: Open **Taxonomy & Export** → **Immich `.xmp` Sidecar Export** to customize `tag_prefix`, **Reviewed only**, **Include star rating (`xmp:Rating`)**, and **Overwrite existing `.xmp`**, then click **Download XMP (.zip)** or **Write `.xmp` to Image Folder**.
- **REST API**:
  - `GET /api/export?format=xmp&tag_prefix=ai&only_reviewed=false&include_rating=true&overwrite=false` streams `classifications-xmp.zip`.
  - `POST /api/export/xmp` writes sidecars directly next to images in the active folder (returns `403` when `IMAGES_MOUNT_MODE=ro`).
- **Tag & Rating Mapping**:
  - `multilabel`, `choice`, and `score` → `<prefix>/<question_id>/<answer_id>` (default prefix `ai`).
  - `boolean` → `<prefix>/<question_id>` only when `true` (omitted when `false`).
  - `score` → also sets `<xmp:Rating>` (`1`–`5`) when enabled and matching explicit `xmp_rating: true` or a `1`–`5` score question.
  - Populates `digiKam:TagsList` (`rdf:Seq`, `/` delimiter), `lr:hierarchicalSubject` (`rdf:Bag`, `|` delimiter), and `dc:subject` (`rdf:Bag`, `/` delimiter).
- **Non-Destructive XML Merge**: Existing `.xmp` files preserve unmanaged namespaces, attributes, descriptions, and external tags; only classifier-managed tags (and `<xmp:Rating>` when written) are replaced cleanly. Set **Overwrite** / `--overwrite` to replace files completely.
- **Eligible Images**: Exports `classified` or manually overridden images by default (skipping untouched `pending`/`failed` images). Pass `only_reviewed=true` / `--reviewed-only` to restrict to human-reviewed photos.

---

## Python API (Standalone Clef-Flash Client)

You can call **Clef-Flash** directly from any Python script (for text routing, JSON evaluation, single/multi-image classification, or evaluating against a YAML taxonomy) without starting the web server or database:

```python
from image_classifier import (
    AsyncClefClient,
    BoolQuestion,
    ChoiceQuestion,
    ClefClient,
    MultiLabelQuestion,
    ScoreQuestion,
)

with ClefClient(base_url="http://localhost:11434", model="clef-flash") as client:
    # 1. Text / JSON routing (no images needed)
    route = client.classify_choice(
        {"bug": "Software crash or error", "billing": "Invoices or payments"},
        instructions="Which team owns this ticket?",
        state={"subject": "Crash on export", "body": "Closes instantly on PDF export."},
    )
    print(route.choice, route.probabilities)

    # 2. Multi-question image classification (accepts Path, str path, bytes, PIL.Image, or base64)
    result = client.decide(
        state="Inspect the attached image.",
        images="/path/to/photo.jpg",
        questions={
            "scene": ChoiceQuestion(
                instructions="Where was this taken?",
                options={"indoor": "Indoors", "outdoor": "Outdoors"},
            ),
            "subjects": MultiLabelQuestion(
                instructions="Which subjects are visible?",
                threshold=0.55,
                options={
                    "person": "One or more people",
                    "text": {"description": "Readable text", "threshold": 0.70},
                },
            ),
            "is_blurry": BoolQuestion(instructions="Is it severely blurry?", threshold=0.65),
            "quality": ScoreQuestion(
                instructions="Rate photo quality.",
                options={"1": "Poor", "2": "Average", "3": "Excellent"},
            ),
        },
    )
    print(result.values_dict())
    print(result.to_dict())

    # 3. Evaluate directly against any taxonomy YAML file
    yaml_result = client.classify_from_yaml(
        "config/taxonomy.example.yaml",
        images="/path/to/photo.jpg",
    )
```

For `asyncio` apps, swap `ClefClient` for `AsyncClefClient` (`async with AsyncClefClient() as client: ... await client.decide(...)`). See [`examples/clef_python_api_demo.py`](examples/clef_python_api_demo.py) for a complete runnable script.

---

## CLI Usage

```bash
# Validate a taxonomy YAML and inspect compiled SystemOne batches
ptt validate-taxonomy --config config/taxonomy.example.yaml

# Export a YAML taxonomy as a Mermaid flowchart (short class IDs & relations)
ptt taxonomy-mermaid --config config/taxonomy.example.yaml --direction LR --output taxonomy.mmd

# Scan IMAGES_DIR and build cached thumbnails
ptt scan --images-dir ./examples/images

# Classify images incrementally
ptt classify --mode new_only
# Modes: new_only | failed_only | unreviewed | taxonomy_changed | all

# Classify only specific question(s) (repeatable)
ptt classify -q nudity_exposure_score --mode new_only

# Export resolved classifications (AI + manual overrides)
ptt export --format json --output classifications.json
ptt export --format csv --output classifications.csv

# Export Immich-compatible .xmp sidecars (<filename>.<ext>.xmp)
ptt export --format xmp --in-place
ptt export --format xmp --output ./xmp_out --reviewed-only --tag-prefix ai
ptt export --format xmp --output classifications-xmp.zip --no-rating --overwrite

# Start the web server directly
ptt serve --host 0.0.0.0 --port 8000
```

---

## Extending the Pipeline & Future Immich Integration

| Interface | Current Implementation | Purpose |
| --- | --- | --- |
| `src/image_classifier/backends/base.py` (`ClassifierBackend`) | `OllamaClefFlashBackend` | Plug in another backend (e.g., `llama.cpp` server, vLLM, SGLang, cloud API) |
| `src/image_classifier/sources/base.py` (`ImageSource`) | `LocalFilesystemSource` | Plug in remote sources such as `ImmichImageSource` |
| `src/image_classifier/sync/base.py` (`SyncTarget`) | JSON/CSV exporters | Push resolved classifications downstream (e.g., `ImmichSyncTarget`) |

See [`src/image_classifier/sync/immich_stub.py`](src/image_classifier/sync/immich_stub.py) for stub classes documenting how Immich asset IDs (`external_id`) and SHA-1 checksums (`sha1`) map to Immich's REST API.

---

## Documentation

- [`docs/user-guide.md`](docs/user-guide.md) — Complete human-readable guide covering Docker/external Ollama/local venv setups, folder switching, taxonomy authoring, batch modes, review shortcuts, exports, and troubleshooting.
- [`docs/conditional-questions.md`](docs/conditional-questions.md) — Reference & cookbook for conditional follow-up questions (`when` operators, `all`/`any`/`not`, score comparisons, multi-hop chains, `default_answer`, overrides, UI filtering, exports, and Python SDK).

---

## Local Development & Tests

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest -v

cd frontend
npm install
npm run typecheck
npm run build
```

---

## License & Third-Party Notices

- **Photo Taxon Triage (original code):** Licensed under the [MIT License](LICENSE).
- **Clef-Flash model (`clef-flash`):** Cloudflare's Clef-Flash model is downloaded separately at runtime via Ollama and is licensed under the **Apache License 2.0**.
- **Demo images (`examples/images/`):** Provided by [Pexels](https://www.pexels.com/) under the [Pexels License](https://www.pexels.com/license/) (see [`examples/images/ATTRIBUTION.md`](examples/images/ATTRIBUTION.md)).
- **Third-party components:** Ollama, Docker base images (`python:3.12-slim`, `node:22-alpine`, `ollama/ollama`), and all Python (`pyproject.toml`) and TypeScript/npm (`frontend/package.json`) dependencies remain subject to their own respective licenses.
