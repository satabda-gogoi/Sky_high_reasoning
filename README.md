# Sky_High_Reasoning

Ultra-lightweight **Reasoner SLM** (`unsloth/Qwen3-1.7B` fine-tuned via QLoRA on Google Colab T4 and exported to `Q4_K_M` GGUF) built as the escalation brain for a dual-model Windows computer-use agent.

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

2. **Capture real hidden-UI trajectories on Windows**:
   ```powershell
   uv run python -m sky_high_reasoning.capture.windows_harvester --mode sandbox
   uv run python -m sky_high_reasoning.capture.trajectory_recorder --goal "Enable Dark Mode"
   ```

3. **Build processed training splits (`train.jsonl` / `val.jsonl`)**:
   ```powershell
   uv run python -m sky_high_reasoning.dataset.formatter --per-category 450
   ```

4. **Evaluate Reasoner accuracy & latency offline**:
   ```powershell
   uv run python -m sky_high_reasoning.reasoner.eval --backend heuristic_fallback --max-val 150
   ```

5. **Fine-tune `unsloth/Qwen3-1.7B` on Google Colab (Free T4 GPU)**:
   Open `notebooks/finetune_reasoner_colab.ipynb` in Colab, run all cells to clone this repo, fine-tune with 4-bit QLoRA, evaluate validation accuracy, and export `Q4_K_M` `.gguf`.

6. **Run the Interactive Hidden-UI Manual Test GUI**:
   ```powershell
   uv run python -m sky_high_reasoning.test_gui.app
   ```
   Pick a hidden target (e.g., `Diagnostics Export`, `Enable Turbo Cache`, `Secret Reset Token`, `Dark Theme`, or `Quantum Teleport Button`), choose `heuristic_fallback`, `ollama`, or your exported `.gguf` (`llama_cpp`), and click **Run Reasoner Loop** to watch real clicks + per-change screenshots drive the Reasoner until found or `found=False`.

7. **Run automated tests**:
   ```powershell
   uv run pytest -v
   ```
