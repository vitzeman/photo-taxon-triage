# User Guide & Setups

This guide covers every user-facing feature and deployment setup for **Photo Taxon Triage (PTT)**. For conditional follow-up rules and examples, see [`conditional-questions.md`](conditional-questions.md).

---

## Core Concepts

1. **Single-pass structured decisions (8 GB VRAM tuned):** Questions from your YAML taxonomy are compiled into closed-set `/v1/systemone` checks (no free-form token generation). Images are downscaled (`MAX_INFERENCE_DIM=1024`) and large question sets are chunked into bounded batches (`MAX_QUESTIONS_PER_REQUEST=24`).
2. **Non-destructive manual overrides:** AI predictions (`ai_predictions`) and human edits (`manual_overrides` + `images.reviewed`) live in separate tables. Re-running classification **never** erases manual overrides or clears `reviewed`. Only replacing a file on disk with different content (`sha256` mismatch) resets labels.
3. **Per-folder isolated SQLite databases:** Each folder gets its own database at `<DATA_DIR>/datasets/<slug>-<hash8>.db` while sharing content-addressed WebP thumbnails (`<THUMBNAIL_DIR>/<sha256>.webp`) and the loaded GPU model.

---

## Deployment Setups

### 1. Docker Compose with NVIDIA GPU (Recommended for 8 GB VRAM)

Requirements: Docker Engine, Docker Compose, and [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

```bash
cp .env.example .env
# Defaults to ./examples/images (13 bundled demo photos).
# Edit .env to point at your own library when ready:
#   IMAGES_DIR=/path/to/your/photos
docker compose up --build -d
```

- Web UI: `http://localhost:8000`
- First run: open **Pipeline** → **Pull clef-flash** (wait for download) → **Start Scan** → **Start Classification**.
- GPU settings in `docker-compose.yml` serialize inference (`OLLAMA_NUM_PARALLEL=1`, `OLLAMA_MAX_LOADED_MODELS=1`, `OLLAMA_KEEP_ALIVE=10m`) to stay comfortably within 8 GB VRAM.
- **Note on Ollama version:** `/v1/systemone` requires Ollama `>=0.35.1`.

### 2. Using an Existing / External Ollama Server

If Ollama already runs on your host or another machine:

1. Ensure it is Ollama `>=0.35.1` and has `clef-flash` pulled (`ollama pull clef-flash`).
2. Point the app at it via `.env` or environment variables:
   ```bash
   OLLAMA_BASE_URL=http://192.168.1.50:11434
   OLLAMA_MODEL=clef-flash
   ```
3. Start only the app service (if using Compose):
   ```bash
   docker compose up --build -d --no-deps app
   ```

### 3. Local Python Virtualenv (Development or Headless CLI)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Optional: build the React UI locally
npm --prefix frontend install
npm --prefix frontend run build

# Configure paths and start
export IMAGES_DIR=/path/to/photos
export DATA_DIR=./data
export TAXONOMY_PATH=./config/taxonomy.example.yaml
export OLLAMA_BASE_URL=http://localhost:11434
ptt serve --host 127.0.0.1 --port 8000
```

For frontend hot-reload during development, run `npm --prefix frontend run dev` alongside `ptt serve`.

### 4. Multi-Folder / NAS Libraries & Folder Switching

Point `IMAGES_DIR` at a parent directory (for example `~/Pictures` or `/mnt/nas/photos`):

- Use **Switch Folder...** in the Web UI header (or Pipeline tab) to browse and switch between any subfolder **without restarting the container**.
- Every folder automatically gets its own isolated SQLite DB under `<DATA_DIR>/datasets/`.
- You can optionally override the database name/location:
  - `DATASET_NAME=vacation-2026` (or CLI `--dataset vacation-2026`) chooses a friendly slug.
  - `DATABASE_URL=postgresql://...` (or a fixed `sqlite:///...`) bypasses per-folder SQLite isolation.
- Switching folders is blocked (`409`) while a scan or classify job is active.

---

## Authoring & Updating Your YAML Taxonomy

Edit `config/taxonomy.example.yaml` (or point `TAXONOMY_PATH` at your own file). The `./config` folder is bind-mounted read-only in Docker, and the server **auto-reloads** the file whenever its modification time changes (keeping the last valid version if a save is mid-write or invalid).

### Supported Question Types

| Type | Use For | Options Format | Threshold |
| --- | --- | --- | --- |
| `multilabel` | Multiple tags can apply at once | Mapping of `id: "desc"` or `id: {description, threshold}` | `opt.threshold ?? q.threshold ?? default_threshold` |
| `choice` | Single mutually exclusive label | Mapping of `id: "desc"` (≥2 options) | N/A (highest probability wins) |
| `boolean` | Binary yes/no check | Optional `true_criteria` / `false_criteria` | `q.threshold ?? default_threshold` |
| `score` | Ordered 2–10 level rubric | Mapping (e.g. `"1": ...`, `"5": ...`) or list | N/A (mapped positionally from Ollama 0-based score) |

### Conditional Follow-Up Questions

Add `when` (and optional `default_answer`) to run a question only when earlier answers match. See [`conditional-questions.md`](conditional-questions.md) for all operators, compound `all`/`any`/`not` logic, multi-hop chains, and worked examples.

### Validate & Visualize Before Running

```bash
ptt validate-taxonomy --config config/taxonomy.example.yaml
ptt taxonomy-mermaid --config config/taxonomy.example.yaml --output taxonomy.mmd
```

`validate-taxonomy` prints compiled SystemOne check counts, HTTP batch counts, and DAG wave count, and immediately catches typos, invalid option IDs, or cycles.

In the **Taxonomy & Export** tab, the interactive **Taxonomy Graph** renders short question IDs, types, all short answer IDs, and `when` relations with `LR`/`TD` direction, `All questions` / `Relations only` filtering, hover path tracing, click-to-card jumping, **Copy Mermaid**, and downloads for `.mmd`, `.md` (fenced Markdown), and `.svg`.

---

## Classification Workflows & Modes

From **Pipeline** (or `ptt classify --mode <mode>`):

| Mode | Selects | Best For |
| --- | --- | --- |
| `new_only` | Images with `status == pending` (or missing an applicable requested question) | Daily incremental runs after scanning new photos or adding a question |
| `taxonomy_changed` | Images whose overall or per-question hash differs from the current YAML | Re-running after editing instructions, options, thresholds, or `when` rules |
| `failed_only` | Images whose last inference failed | Retrying after an Ollama restart or timeout |
| `unreviewed` | Images with `reviewed == false` | Iterating on your schema before human review locks decisions in |
| `all` | Every non-missing image | Full refresh (still preserves manual overrides & `reviewed`) |

### Targeted Question Runs

Click individual question pills in **Pipeline** (or pass repeatable `-q <question_id>` flags in CLI) to classify only a subset of questions.

- Pills displaying **`N missing`** highlight questions that haven't been run on all applicable images yet.
- Conditional follow-up pills show a `↳` prefix; targeting a follow-up automatically evaluates any missing prerequisite parent first and skips images where the condition isn't met.

### Job Controls

Only one scan or classify job runs at a time per server instance. Active jobs show live processed/skipped/failed counts, speed (`img/s`), ETA, and **Pause** / **Resume** / **Cancel** controls. Interrupted jobs from a server restart are automatically marked `cancelled`.

---

## Web UI Review Workflow

### Gallery View

- Filter by filename/path, status (`pending`/`classified`/`failed`/`missing`), reviewed state, minimum confidence, or any YAML question & answer.
- Conditional questions include a **Skipped / N/A** option in the **Answer** dropdown.
- Top-answer facet chips let you jump straight to common labels.

### Image Detail Modal & Keyboard Shortcuts

| Key | Action |
| --- | --- |
| `←` / `→` | Previous / next image in the current filtered result |
| `R` | Toggle **Reviewed** |
| `A` | Toggle **Anonymize** mode (blurs previews and masks filenames for screen sharing) |
| `Esc` | Close modal |

Inside the modal:

- Probability bars show raw model confidence with an amber marker at the active threshold.
- Clicking options saves a manual override immediately without touching stored AI probabilities.
- Use **Reset** on a question (or **Reset all to AI**) to return to AI output, or the refresh icon to re-classify a single question or the full image.
- Skipped conditional questions appear collapsed/dimmed with a `Skipped (requires ...)` badge.

---

## Exporting Results

Export from **Taxonomy & Export**, the API (`GET /api/export?format=json|csv`), or the CLI:

```bash
ptt export --format json --output classifications.json
ptt export --format csv --output classifications.csv
```

- **JSON** includes full taxonomy metadata, resolved effective answers (with `skipped` and `skip_reason`), raw `ai_predictions`, and `manual_overrides`.
- **CSV** outputs one row per image with `q:<id>`, `q:<id>:overridden`, and `q:<id>:skipped` columns.

---

## CLI Cheat Sheet

```bash
ptt validate-taxonomy --config config/taxonomy.example.yaml
ptt taxonomy-mermaid --config config/taxonomy.example.yaml --relations-only --fenced
ptt scan --images-dir ./examples/images --dataset demo
ptt classify --mode new_only --dataset demo
ptt classify -q nudity_exposure_score --mode new_only --dataset demo
ptt export --format csv --output out.csv --dataset demo
ptt serve --host 0.0.0.0 --port 8000
```

---

## Standalone Python SDK

Use `ClefClient` / `AsyncClefClient` directly for text routing, JSON state evaluation, 1–4 multi-image context, or conditional YAML classification without running the web app or database. See [`README.md`](../README.md#python-api-standalone-clef-flash-client) and [`examples/clef_python_api_demo.py`](../examples/clef_python_api_demo.py).

---

## Keeping Docker Updated Safely

1. Confirm no job is active (`GET http://localhost:8000/api/jobs` → `"active_job": null`).
2. Rebuild **only** the `app` container (leaves `ollama` running with `clef-flash` warm in VRAM):
   ```bash
   docker compose up --build -d app
   ```
3. Verify `GET http://localhost:8000/api/health`. Only `./config` and `IMAGES_DIR` are bind-mounted; Python/React code changes require rebuilding `app`.

---

## Troubleshooting

- **`HTTP 404` or missing `/v1/systemone`:** Upgrade Ollama to `>=0.35.1`.
- **`Model 'clef-flash' is not pulled yet`:** Click **Pull clef-flash** in **Pipeline** or run `ollama pull clef-flash`.
- **Out of VRAM on 8 GB GPU:** Confirm `OLLAMA_NUM_PARALLEL=1`, `OLLAMA_MAX_LOADED_MODELS=1`, keep `MAX_INFERENCE_DIM=1024`, and avoid running other GPU workloads concurrently.
- **YAML edits don't show up:** Check **Taxonomy & Export → Reload YAML from Disk** to see the exact validation error message (invalid files keep the last good schema loaded).
- **Moved files:** Re-running **Scan** matches identical `sha256` hashes and preserves predictions, manual overrides, and `reviewed` flags.
- **Future Immich integration:** Stub interfaces live in `src/image_classifier/sync/immich_stub.py`; asset `sha1` and `external_id` columns are already populated/indexed.
