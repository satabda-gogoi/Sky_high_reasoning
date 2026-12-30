"""Format Reasoner training pairs into ChatML JSONL train/val splits for Colab."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sky_high_reasoning.dataset.synthesizer import ReasonerTrainingPair, build_full_dataset
from sky_high_reasoning.reasoner.prompt_builder import (
    REASONER_SYSTEM_PROMPT,
    format_reasoner_prompt,
)


def sample_to_chatml(pair: ReasonerTrainingPair) -> dict:
    """Convert one ReasonerTrainingPair to Unsloth/TRL ShareGPT-style ChatML dict."""
    user_text = format_reasoner_prompt(pair.input)
    assistant_text = pair.output.model_dump_json()
    return {
        "category": pair.category,
        "conversations": [
            {"role": "system", "content": REASONER_SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": assistant_text},
        ],
    }


def export_chatml_splits(
    pairs: list[ReasonerTrainingPair],
    out_dir: str | Path = "data/processed",
    val_ratio: float = 0.1,
) -> tuple[Path, Path]:
    """Write stratified-ish shuffled train.jsonl and val.jsonl splits."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    seen_prompts: set[str] = set()
    rows: list[dict] = []
    for pair in pairs:
        row = sample_to_chatml(pair)
        user_msg = row["conversations"][1]["content"]
        key = f"{pair.category}:{user_msg}:{row['conversations'][2]['content']}"
        if key in seen_prompts:
            continue
        seen_prompts.add(key)
        rows.append(row)

    val_count = max(1, int(len(rows) * val_ratio)) if len(rows) > 1 else 0
    val_rows = rows[:val_count]
    train_rows = rows[val_count:] if val_count < len(rows) else rows

    train_file = out_path / "train.jsonl"
    val_file = out_path / "val.jsonl"

    with train_file.open("w", encoding="utf-8") as fh:
        for r in train_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    with val_file.open("w", encoding="utf-8") as fh:
        for r in val_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    return train_file, val_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Build processed train/val JSONL for Colab")
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--out-dir", default="data/processed")
    parser.add_argument("--per-category", type=int, default=80)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=3407)
    args = parser.parse_args()

    pairs = build_full_dataset(
        raw_dir=args.raw_dir,
        curriculum_per_category=args.per_category,
        seed=args.seed,
    )
    train_file, val_file = export_chatml_splits(
        pairs, out_dir=args.out_dir, val_ratio=args.val_ratio
    )
    print(f"Exported {train_file} and {val_file} from {len(pairs)} raw pairs.")


if __name__ == "__main__":
    main()
