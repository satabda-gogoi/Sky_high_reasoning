# Sky_high_reasoning

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11--3.13-3776AB.svg)](./pyproject.toml)
[![Base Model](https://img.shields.io/badge/Base%20Model-Qwen3--VL--2B--Instruct-6366F1.svg)](./notebooks/finetune_reasoner_colab.ipynb)
[![Release](https://img.shields.io/badge/Release-v0.1.0%20GGUF%20%2B%20LoRA-10B981.svg)](https://github.com/satabda-gogoi/Sky_high_reasoning/releases/tag/v0.1.0)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/satabda-gogoi/Sky_high_reasoning/blob/main/notebooks/finetune_reasoner_colab.ipynb)

**Sky_high_reasoning** is an open-source **compact Multimodal Vision-Language Reasoner (`Qwen3-VL-2B-Instruct`), Windows UIA/screen capture pipeline, and dual-model escalation router** designed to pair with **[Sky High (`FlyHigh` Instant v7)](https://github.com/satabda-gogoi/sky-high)** for fast Windows computer use.

While **Fast Vision (Sky High Instant)** handles instant pixel grounding for visible clicks and 2-point drags, **Sky_high_reasoning** acts as the lightweight recovery brain invoked **only when Fast Vision fails**—inspecting the live screenshot alongside the pruned Windows UI Automation (`UIA`) tree, OCR regions, and action history to uncover hidden menus, unlabeled icons (`⚙`, `☰`, `⋯`), scrollable folds, wrong-panel backtracking (`go_back`), alternate labels, or cleanly terminate with `found: false`.

---

## Key Capabilities

- **True Multimodal Reasoner (`2B` Compact VLM):** Fine-tunes `unsloth/Qwen3-VL-2B-Instruct-bnb-4bit` with `FastVisionModel` + `UnslothVisionDataCollator(..., train_on_responses_only=True)` on Google Colab Free T4 (`100%` — `60/60` on held-out Colab VLM validation for JSON validity, Diagnosis, Tool, and `found` flag).
- **Portable Anywhere (`Q4_K_M` GGUF + `mmproj` + LoRA):** Exported to `Qwen3-VL-2B-Instruct.Q4_K_M.gguf` (`1.03 GiB`) + `mmproj-Qwen3-VL-2B-Instruct.F16.gguf` (`781 MiB`) and `sky_high_reasoning_lora_v1.zip` (`169.5 MiB`) for **Ollama** (`Modelfile`), **`llama-server`**, or remote **Colab T4 `vLLM`** serving.
- **Native Sky High Instant Integration (`SkyHighInstantClient`):** Speaks the exact `/ground` WebP + `X-Prompt` + `Bearer` token + `[0..1000]` normalized coordinate protocol from `satabda-gogoi/sky-high`, and delegates **2-point drags** (`fast_vision_drag`) back to Fast Vision without hallucinating pixel coordinates.
- **Real Windows & Laptop Multimodal Dataset Pipeline:** Combines **90+ real Windows app sessions** from `sky_high_unsloth_v7.zip` (`ApplicationFrameHost.exe`, `SearchApp.exe`, `StartMenuExperienceHost.exe`, `charmap.exe`, `chrome.exe`, `explorer.exe`, `msedge.exe`, `notepad.exe`, `opera.exe`) with fresh laptop captures (isolated Edge/Chrome icon-only UIs, native Windows apps, and multi-step sandbox episodes) into **`932` train / `171` val** VLM samples (`148` real WebP screenshots).
- **Interactive Hidden-UI Manual Testbench (`sky-reason-gui`):** Desktop sandbox with nested drawers, `Settings` tabs, wrong-subtree `Back` recovery, scrollable lists, and per-change `mss` screenshot capture driving a multi-step clicker loop until the hidden element is found or `found=False`.

---

## Dual-Model Escalation Architecture

```mermaid
flowchart LR
    Goal["User Goal / Step"] --> FV["Fast Vision: Sky High Instant v7 (/ground)"]
    FV -->|"Visible button found"| Click["ActionExecutor: Clicker"]
    FV -->|"Drag task: run 2x for (x1,y1) & (x2,y2)"| Drag["ActionExecutor: Dragger"]
    FV -->|"Fails: not_found / low_confidence / no_effect"| Cap["Capture Screenshot (WebP) + Win UIA Tree + OCR + History"]

    Cap --> VLM["Sky_high_reasoning (Qwen3-VL-2B VLM)"]
    VLM -->|"hidden_in_menu: sees menu/icon/tab"| OpenMenu["fast_vision_click(opener) -> Re-try FV"]
    VLM -->|"scrolled_out: offscreen / scrollbar"| Scroll["scroll(up/down) -> Re-try FV"]
    VLM -->|"wrong_subtree: entered wrong tab"| Back["go_back(Back / Esc) -> Re-try FV"]
    VLM -->|"alternate_name_needed: synonym on screen"| Alt["retry_alternate(label) -> Re-try FV"]
    VLM -->|"needs_drag: slider / splitter / file"| DragRoute["fast_vision_drag -> Fast Vision x2"]
    VLM -->|"impossible: absent after checks"| Stop["Output found: false + status: not_found"]

    OpenMenu --> FV
    Scroll --> FV
    Back --> FV
    Alt --> FV
    DragRoute --> Drag
```

### Strict JSON Decision Contract (`ReasonerOutput`)

The Reasoner never emits raw screen pixel coordinates; it outputs strict Pydantic-validated JSON ([`schemas.py`](./src/sky_high_reasoning/schemas.py)):

```json
{
  "diagnosis": "hidden_in_menu",
  "reasoning_brief": "'Enable Turbo Cache' is not visible at top level; open 'Advanced' tab to check inside.",
  "status": "delegate_fast_vision",
  "found": true,
  "next_action": {
    "tool": "fast_vision_click",
    "target_queries": ["Advanced", "Advanced Settings"],
    "drag_from_query": null,
    "drag_to_query": null,
    "scroll_direction": null,
    "scroll_amount": 3,
    "hotkey": [],
    "text": null
  }
}
```

Supported diagnoses: `hidden_in_menu`, `scrolled_out`, `alternate_name_needed`, `wrong_subtree`, `wrong_window`, `disabled`, `needs_drag`, `impossible`.  
Supported tools: `fast_vision_click`, `fast_vision_drag`, `scroll`, `go_back`, `hotkey`, `type`, `wait`, `none`.

---

## Benchmarks & Dataset Summary

### Colab Free T4 (`Qwen3-VL-2B-Instruct-bnb-4bit`) Validation

Evaluated deterministically (`do_sample=False`) on `60` held-out multimodal validation examples in [`notebooks/finetune_reasoner_colab.ipynb`](./notebooks/finetune_reasoner_colab.ipynb):

| Metric | Result |
| :--- | :---: |
| **Valid JSON Schema Rate** | **`60 / 60` (`100.0%`)** |
| **Diagnosis Accuracy** | **`60 / 60` (`100.0%`)** |
| **Next-Action Tool Accuracy** | **`60 / 60` (`100.0%`)** |
| **`found` Termination Accuracy** | **`60 / 60` (`100.0%`)** |

### Multimodal & Structured Datasets

| Dataset Artifact | Contents | Split Counts |
| :--- | :--- | :--- |
| **`sky_high_reasoning_vlm_dataset.zip`** | Real `FlyHigh v7` Windows screenshots + laptop icon/sandbox/app captures (`960px` WebP) | **`932` train / `171` val** (`148` images) |
| **`data/processed/*.jsonl`** | Procedural Windows UIA curriculum + captured sandbox trajectories (`ChatML`) | **`2,438` train / `270` val** |

---

## Installation (Windows 10/11)

Requires **Python 3.11–3.13** (tested on Python `3.12.13` via `uv`).

```powershell
# 1. Clone repository
git clone https://github.com/satabda-gogoi/Sky_high_reasoning.git
cd Sky_high_reasoning

# 2. Install core package, Windows UIA/capture stack, and tests
uv sync --python 3.12 --extra dev

# Optional: add local RapidOCR and/or llama-cpp-python bindings
uv sync --python 3.12 --extra dev --extra ocr
```

---

## Quick Start 1: Use Pre-Trained Release `v0.1.0` Weights

Download and verify all split GGUF chunks (`Qwen3-VL-2B-Instruct.Q4_K_M.gguf` + `mmproj-Qwen3-VL-2B-Instruct.F16.gguf`) automatically into `models/` with one command:

```powershell
uv run sky-reason-download-models
```

Or download manually from **[GitHub Release `v0.1.0`](https://github.com/satabda-gogoi/Sky_high_reasoning/releases/tag/v0.1.0)** (which distributes the GGUFs as `<=190 MiB` `.partXX` chunks alongside `SHA256SUMS.txt`, `reassemble.ps1`, `reassemble.sh`, `Modelfile`, and `sky_high_reasoning_lora_v1.zip`), then run `./reassemble.ps1` (Windows) or `bash reassemble.sh` (Linux/macOS/Colab).

### Option A — Run via Ollama (`Modelfile` included)

```powershell
ollama create sky_high_reasoning -f models/Modelfile
ollama run sky_high_reasoning
```

### Option B — Run via `llama-server` (`llama.cpp` OpenAI Vision API)

```powershell
llama-server.exe -m models/Qwen3-VL-2B-Instruct.Q4_K_M.gguf --mmproj models/mmproj-Qwen3-VL-2B-Instruct.F16.gguf --jinja -c 4096 --port 8081
```

Or select `llama_server_vision` directly in the Test GUI (`sky-reason-gui`).

### Option C — Serve on Google Colab T4 (Best for Low-Spec Laptops)

Host the merged FP16 model on Colab T4 behind `vLLM` and [`training/serve_reasoner_colab.py`](./training/serve_reasoner_colab.py):

```bash
python training/serve_reasoner_colab.py --vllm-url http://127.0.0.1:8000 --port 8080
```

Then connect from Windows using `openai_vision` with your tunnel URL and bearer token.

---

## Quick Start 2: Capture Laptop Screen Data & Fine-Tune on Colab

```powershell
# 1. Capture sandbox episodes, Edge/Chrome isolated icon-only UIs, and built-in Windows apps
uv run sky-reason-collect

# 2. Export multimodal VLM dataset + Colab zip (auto-reuses E:\Projects\FlyHigh\sky_high_unsloth_v7.zip if present)
uv run sky-reason-export-vlm

# Optional: record live custom Windows mouse/scroll demonstrations (press ESC to stop)
uv run sky-reason-record --goal "Enable Dark Mode"

# Optional: evaluate heuristic or model backend against val.jsonl
uv run sky-reason-eval --backend heuristic_fallback --max-val 150
```

Open **[`notebooks/finetune_reasoner_colab.ipynb`](https://colab.research.google.com/github/satabda-gogoi/Sky_high_reasoning/blob/main/notebooks/finetune_reasoner_colab.ipynb)** on a Colab **T4 GPU** runtime, upload `sky_high_reasoning_vlm_dataset.zip` (or place it in `MyDrive/`), and run Cells 1–8 to train `unsloth/Qwen3-VL-2B-Instruct-bnb-4bit`, validate accuracy, and export `Q4_K_M` GGUF + `mmproj` + LoRA zip.

---

## Quick Start 3: Interactive Hidden-UI Manual Test GUI

Launch the built-in desktop sandbox (`sky-reason-gui`) to test multi-step hidden-UI navigation with real clicks and per-change screenshot capture:

```powershell
uv run sky-reason-gui
```

- **Built-in hidden-UI test cases:**
  - `Diagnostics Export` *(hidden inside `More Menu` drawer)*
  - `Enable Turbo Cache` *(nested inside `Settings` -> `Advanced` tab, with `Network` distractor + `Back` recovery)*
  - `Secret Reset Token` *(hidden below the scroll fold inside `Settings` -> `General`)*
  - `Dark Theme` *(synonym resolution -> `Dark Mode`)*
  - `Quantum Teleport Button` *(impossible target -> clean `found: false` termination)*
- Supports switching between `mock` and `skyhigh_instant` (`/ground`) Fast Vision modes, and `heuristic_fallback`, `llama_server_vision`, `ollama_vision`, `openai_vision`, or `llama_cpp` Reasoner backends.

---

## Repository Structure

```text
sky_high_reason/
├── configs/
│   └── reasoner_config.yaml                  # Base Qwen3-VL-2B, LoRA, capture & inference settings
├── data/
│   └── processed/                            # Text/UIA ChatML train.jsonl (2,438) & val.jsonl (270)
├── models/
│   └── Modelfile                             # Ollama Modelfile pairing Q4_K_M GGUF + F16 mmproj
├── notebooks/
│   └── finetune_reasoner_colab.ipynb         # Colab T4 QLoRA training, 60/60 eval & GGUF export
├── training/
│   └── serve_reasoner_colab.py               # FastAPI /v1/chat/completions proxy for Colab vLLM
├── src/sky_high_reasoning/
│   ├── schemas.py                            # Strict Pydantic I/O & CaptureStepRecord contracts
│   ├── agent/
│   │   ├── fast_vision.py                    # SkyHighInstantClient (/ground), HTTPFastVisionClient, 2x drag helper
│   │   ├── router.py                         # DualModelRouter: Fast Vision fast-path + VLM escalation loop
│   │   └── tools.py                          # Clicker, Scroller, Dragger, Hotkey/Typer executor
│   ├── capture/
│   │   ├── screen_capture.py                 # MSS screen/region capture, diff detector, optional RapidOCR
│   │   ├── uia_inspector.py                  # Windows UIA tree walker & token-budget pruner
│   │   ├── trajectory_recorder.py            # Interactive live Windows demonstration recorder
│   │   ├── windows_harvester.py              # Sandbox & allowlisted Windows UIA episode harvester
│   │   └── vision_dataset_collector.py       # Multimodal laptop screen & isolated icon-UI collector
│   ├── dataset/
│   │   ├── flyhigh_importer.py               # Reuses real Windows sessions from sky_high_unsloth_v7.zip
│   │   ├── synthesizer.py                    # Procedural Windows UI curriculum & episode converter
│   │   ├── formatter.py                      # ChatML JSONL train/val exporter
│   │   └── vlm_export.py                     # Unified multimodal WebP dataset + Colab zip packager
│   ├── reasoner/
│   │   ├── prompt_builder.py                 # Compact UIA serialization & Qwen3-VL multimodal messages
│   │   ├── inference.py                      # OllamaVision, OpenAIVision, LlamaServerVision, LlamaCpp & Heuristic
│   │   ├── local_server.py                   # On-demand llama-server GGUF + mmproj manager
│   │   └── eval.py                           # Offline JSON validity, accuracy & latency evaluator
│   └── test_gui/
│       └── app.py                            # Interactive Hidden-UI sandbox & multi-step clicker GUI
├── tests/                                    # 20 pytest unit & integration tests
├── LICENSE                                   # Apache License 2.0
└── NOTICE                                    # Copyright & attribution notice
```

---

## Safety, Privacy & Weights Policy

- **Gitignored captures & weights:** `.gitignore` excludes `data/raw/`, `data/test_runs/`, `data/vlm_dataset/`, `tools/`, `outputs/`, `*.zip`, and `*.gguf` so private laptop screenshots and multi-gigabyte weights never pollute Git history.
- **Isolated browser collection:** `vision_dataset_collector.py` uses temporary `--user-data-dir` profiles over local synthetic HTML fixtures—never touching your personal browser history, cookies, or sessions.
- **Dry-run execution support:** `ActionExecutor(dry_run=True)` and the Test GUI checkbox let you test loops safely without moving the physical OS cursor.

---

## Tests

```powershell
uv run pytest -v
```

Verified at **20 passed** across [`tests/test_schemas.py`](./tests/test_schemas.py), [`tests/test_dataset.py`](./tests/test_dataset.py), [`tests/test_router.py`](./tests/test_router.py), [`tests/test_eval_and_http_fv.py`](./tests/test_eval_and_http_fv.py), [`tests/test_vlm_pipeline.py`](./tests/test_vlm_pipeline.py), and [`tests/test_local_server.py`](./tests/test_local_server.py).

---

## License

Licensed under the [Apache License, Version 2.0](./LICENSE). See [NOTICE](./NOTICE) for attribution details.
