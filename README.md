# Sky_High_Reasoning

Ultra-lightweight **Multimodal Vision-Language Reasoner** (`unsloth/Qwen3-VL-2B-Instruct-bnb-4bit` fine-tuned via QLoRA on Google Colab T4 and exported to `Q4_K_M` GGUF / LoRA) built as the escalation brain for **Sky High Instant v7** (`FlyHigh`) on Windows.

## How It Works
1. **Fast Vision** handles immediate visual clicks and **2-point drags** (running twice for start and end coordinates).
2. **Sky_High_Reasoning** is invoked **only when Fast Vision fails**:
   - Diagnoses why Fast Vision failed (`hidden_in_menu`, `scrolled_out`, `alternate_name_needed`, `wrong_window`, `disabled`, `needs_drag`, `impossible`).
   - Checks Windows UI Automation (UIA) + local OCR + action history to locate **hidden buttons** inside menus, settings, overflow icons, tabs, or scrollable panels.
   - Supports **backtracking** (`go_back` / `Esc`) if a menu path is wrong, **alternate names/synonyms** if labels differ, and **clean termination** (`found: false`) when a control truly does not exist.
   - Never computes low-level drag coordinates itself—delegates visual clicks and drags back to Fast Vision.

## Project Structure
- `configs/` — Reasoner, capture, and training hyperparameters
- `src/sky_high_reasoning/schemas.py` — Strict Pydantic I/O contracts
- `src/sky_high_reasoning/capture/` — Windows screenshot, UIA tree inspector, OCR, and trajectory recorder
- `src/sky_high_reasoning/dataset/` — Synthetic & trajectory dataset builder (`train.jsonl` / `val.jsonl`)
- `src/sky_high_reasoning/reasoner/` — Local GGUF / Ollama Reasoner runtime & prompt builder
- `src/sky_high_reasoning/agent/` — Dual-model escalation router, Fast Vision adapter, and action tools
- `src/sky_high_reasoning/test_gui/` — Interactive hidden-UI Windows GUI testbench with real clicker + screenshot-per-change loop
- `notebooks/` — Google Colab Unsloth QLoRA fine-tuning & GGUF export notebook
- `tests/` — Automated unit and routing tests

## Quick Start (Windows + Google Colab)

1. **Install local dependencies (`uv` + Python 3.12)**:
   ```powershell
   uv sync --python 3.12 --extra dev
   ```
   *(Optional local OCR / GGUF runtime: `uv sync --python 3.12 --extra dev --extra ocr --extra local-llm`)*

2. **Capture multimodal laptop screenshots (Sandbox + Icon UI + Windows apps) & build Colab VLM zip**:
   ```powershell
   uv run python -m sky_high_reasoning.capture.vision_dataset_collector
   uv run python -m sky_high_reasoning.dataset.vlm_export
   ```
   *(Reuses `E:\Projects\FlyHigh\sky_high_unsloth_v7.zip` + your laptop captures into `sky_high_reasoning_vlm_dataset.zip`.)*

3. **Build text/UIA training splits (`data/processed/train.jsonl` / `val.jsonl`)**:
   ```powershell
   uv run python -m sky_high_reasoning.dataset.formatter --per-category 450
   ```

4. **Evaluate Reasoner accuracy & latency offline**:
   ```powershell
   uv run python -m sky_high_reasoning.reasoner.eval --backend heuristic_fallback --max-val 150
   ```

5. **Fine-tune `unsloth/Qwen3-VL-2B-Instruct-bnb-4bit` on Google Colab (Free T4 GPU)**:
   Upload `sky_high_reasoning_vlm_dataset.zip` to Google Drive (or Colab), open `notebooks/finetune_reasoner_colab.ipynb` in Colab, run all cells to fine-tune with `FastVisionModel` + `UnslothVisionDataCollator`, evaluate validation accuracy, and export `sky_high_reasoning_lora_v1.zip` + `Q4_K_M` `.gguf` (or host via `training/serve_reasoner_colab.py`).

6. **Run the Interactive Hidden-UI Manual Test GUI**:
   ```powershell
   uv run python -m sky_high_reasoning.test_gui.app
   ```
   Pick a hidden target, select your Reasoner backend (`heuristic_fallback`, `ollama_vision`, `openai_vision`, `llama_cpp`) and Fast Vision mode (`mock` or `skyhigh_instant` with your Colab tunnel URL & token), and click **Run Reasoner Loop**.

7. **Run automated tests**:
   ```powershell
   uv run pytest -v
   ```
