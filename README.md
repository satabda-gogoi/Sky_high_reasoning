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
