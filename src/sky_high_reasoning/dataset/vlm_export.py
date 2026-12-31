"""Build multimodal VLM train/val JSONL + WebP images + zip archive for Google Colab."""

from __future__ import annotations

import argparse
import json
import random
import zipfile
from pathlib import Path

from PIL import Image

from sky_high_reasoning.dataset.flyhigh_importer import import_flyhigh_v7_zip
from sky_high_reasoning.dataset.synthesizer import (
    SYNONYM_MAP,
    episodes_to_training_pairs,
)
from sky_high_reasoning.reasoner.prompt_builder import build_vlm_messages
from sky_high_reasoning.schemas import (
    ActionHistoryEntry,
    CaptureStepRecord,
    FastVisionFailure,
    ReasonerInput,
    ReasonerNextAction,
    ReasonerOutput,
)

DEFAULT_FLYHIGH_ZIP = Path(r"E:\Projects\FlyHigh\sky_high_unsloth_v7.zip")


def _convert_image_to_webp(src_path: Path, dst_path: Path, max_edge: int = 960, quality: int = 75) -> bool:
    if not src_path.exists():
        return False
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src_path) as im:
        rgb = im.convert("RGB")
        if max(rgb.size) > max_edge:
            rgb.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
        rgb.save(dst_path, format="WEBP", quality=quality)
    return True


def _raw_captures_to_vlm_rows(
    raw_dir: Path,
    images_out_dir: Path,
    seed: int = 3407,
) -> list[dict]:
    """Convert recorded & harvested raw Windows/Browser/Sandbox episodes into VLM rows."""
    if not raw_dir.exists():
        return []

    rng = random.Random(seed)
    rows: list[dict] = []

    # 1. Pair episode_to_training_pairs style transitions with their exact step screenshot
    for ep_file in sorted(raw_dir.glob("*/episode.jsonl")):
        steps: list[CaptureStepRecord] = []
        for line in ep_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                steps.append(CaptureStepRecord.model_validate_json(line))
        if not steps:
            continue

        meta_file = ep_file.parent / "meta.json"
        goal = ""
        if meta_file.exists():
            try:
                goal = str(json.loads(meta_file.read_text(encoding="utf-8")).get("goal", ""))
            except Exception:
                goal = ""

        final_target = steps[-1].clicked_element_name or goal or "target control"

        for i, cur in enumerate(steps):
            src_img = Path(cur.screenshot_path)
            if not src_img.is_absolute() and not src_img.exists():
                src_img = ep_file.parent / src_img.name
            dest_name = f"cap_{cur.episode_id}_{cur.step_index:03d}.webp"
            if not _convert_image_to_webp(src_img, images_out_dir / dest_name):
                continue
            rel_ref = f"images/{dest_name}"

            # Multi-step trajectory supervision when another step follows OR browser view has explicit goal
            if len(steps) >= 2 and i < len(steps) - 1:
                act = cur.user_action_type.lower()
                if "scroll" in act:
                    direction = "up" if "up" in act else "down"
                    r_in = ReasonerInput(
                        goal=f"Find and click {final_target}",
                        active_window=cur.active_window,
                        fast_vision_failure=FastVisionFailure(query=final_target, error_type="not_found", confidence=0.1),
                        ui_tree=cur.ui_tree,
                        ocr_regions=cur.ocr_regions,
                        tried_queries=[final_target],
                        step_budget_remaining=max(2, len(steps) - i + 1),
                    )
                    r_out = ReasonerOutput(
                        diagnosis="scrolled_out",
                        reasoning_brief=f"'{final_target}' is below the current viewport; scroll {direction} to reveal it.",
                        status="execute_action",
                        found=True,
                        next_action=ReasonerNextAction(tool="scroll", scroll_direction=direction, scroll_amount=4),
                    )
                    rows.append({"category": "scrolled_out", "source": "laptop_capture", "messages": build_vlm_messages(r_in, rel_ref, r_out)})
                elif cur.clicked_element_name:
                    clicked = cur.clicked_element_name
                    is_back = "back" in clicked.lower()
                    r_in = ReasonerInput(
                        goal=f"Find and click {final_target}",
                        active_window=cur.active_window,
                        fast_vision_failure=FastVisionFailure(query=final_target, error_type="not_found", confidence=0.12),
                        ui_tree=cur.ui_tree,
                        ocr_regions=cur.ocr_regions,
                        action_history=[
                            ActionHistoryEntry(step=1, tool="fast_vision_click", detail="wrong tab", result="opened wrong panel", screen_changed=True)
                        ] if is_back else [],
                        tried_queries=[final_target],
                        step_budget_remaining=max(2, len(steps) - i + 1),
                    )
                    r_out = ReasonerOutput(
                        diagnosis="wrong_subtree" if is_back else "hidden_in_menu",
                        reasoning_brief=(
                            f"Current panel lacks '{final_target}'; go back via '{clicked}'."
                            if is_back
                            else f"'{final_target}' is nested inside '{clicked}'; open it via Fast Vision."
                        ),
                        status="go_back" if is_back else "delegate_fast_vision",
                        found=True,
                        next_action=ReasonerNextAction(
                            tool="go_back" if is_back else "fast_vision_click",
                            target_queries=[clicked],
                        ),
                    )
                    rows.append({"category": r_out.diagnosis, "source": "laptop_capture", "messages": build_vlm_messages(r_in, rel_ref, r_out)})

            elif len(steps) == 1 and cur.ui_tree:
                # Single-frame laptop / browser capture -> generate hidden-menu + impossible negative pairs
                if cur.clicked_element_name:
                    r_in = ReasonerInput(
                        goal=goal or f"Find and click target",
                        active_window=cur.active_window,
                        fast_vision_failure=FastVisionFailure(query=goal or "target", error_type="not_found", confidence=0.12),
                        ui_tree=cur.ui_tree,
                        ocr_regions=cur.ocr_regions,
                        tried_queries=[goal or "target"],
                        step_budget_remaining=5,
                    )
                    is_back = "back" in cur.clicked_element_name.lower()
                    r_out = ReasonerOutput(
                        diagnosis="wrong_subtree" if is_back else "hidden_in_menu",
                        reasoning_brief=f"Use '{cur.clicked_element_name}' visible on screen to reach '{goal}'.",
                        status="go_back" if is_back else "delegate_fast_vision",
                        found=True,
                        next_action=ReasonerNextAction(
                            tool="go_back" if is_back else "fast_vision_click",
                            target_queries=[cur.clicked_element_name],
                        ),
                    )
                    rows.append({"category": r_out.diagnosis, "source": "laptop_capture", "messages": build_vlm_messages(r_in, rel_ref, r_out)})

                # Also add a negative sample on this real screen
                missing = rng.choice(["Quantum Teleport Button", "GPU Overclock Voltage", "Export to Photoshop PSD"])
                r_neg_in = ReasonerInput(
                    goal=f"Find and click {missing}",
                    active_window=cur.active_window,
                    fast_vision_failure=FastVisionFailure(query=missing, error_type="not_found", confidence=0.02, attempts=3),
                    ui_tree=cur.ui_tree,
                    ocr_regions=cur.ocr_regions,
                    tried_queries=[missing],
                    step_budget_remaining=1,
                )
                r_neg_out = ReasonerOutput(
                    diagnosis="impossible",
                    reasoning_brief=f"'{missing}' does not exist in {cur.active_window.title or 'this window'}.",
                    status="not_found",
                    found=False,
                    next_action=ReasonerNextAction(tool="none"),
                )
                rows.append({"category": "impossible", "source": "laptop_capture", "messages": build_vlm_messages(r_neg_in, rel_ref, r_neg_out)})

    # Keep reference to episodes_to_training_pairs for backward compatibility checks
    _ = episodes_to_training_pairs
    return rows


def export_vlm_dataset(
    raw_dir: str | Path = "data/raw",
    out_dir: str | Path = "data/vlm_dataset",
    flyhigh_zip: str | Path | None = DEFAULT_FLYHIGH_ZIP,
    zip_out_path: str | Path | None = "sky_high_reasoning_vlm_dataset.zip",
    seed: int = 3407,
) -> dict[str, int | str]:
    """Export unified multimodal VLM dataset (train.jsonl, val.jsonl, images/*.webp) and optional zip."""
    out_root = Path(out_dir)
    images_dir = out_root / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    train_rows: list[dict] = []
    val_rows: list[dict] = []

    if flyhigh_zip is not None and Path(flyhigh_zip).exists():
        fh_train, fh_val = import_flyhigh_v7_zip(flyhigh_zip, images_out_dir=images_dir, seed=seed)
        train_rows.extend(fh_train)
        val_rows.extend(fh_val)

    cap_rows = _raw_captures_to_vlm_rows(Path(raw_dir), images_out_dir=images_dir, seed=seed)
    rng = random.Random(seed)
    rng.shuffle(cap_rows)
    cap_val_n = max(1, int(len(cap_rows) * 0.15)) if len(cap_rows) > 4 else 0
    val_rows.extend(cap_rows[:cap_val_n])
    train_rows.extend(cap_rows[cap_val_n:])

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    train_file = out_root / "train.jsonl"
    val_file = out_root / "val.jsonl"
    train_file.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + ("\n" if train_rows else ""),
        encoding="utf-8",
    )
    val_file.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in val_rows) + ("\n" if val_rows else ""),
        encoding="utf-8",
    )

    zip_written = ""
    if zip_out_path is not None:
        zp = Path(zip_out_path)
        with zipfile.ZipFile(zp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(train_file, arcname="train.jsonl")
            zf.write(val_file, arcname="val.jsonl")
            for img_p in sorted(images_dir.glob("*.webp")):
                zf.write(img_p, arcname=f"images/{img_p.name}")
        zip_written = str(zp)

    return {
        "train_samples": len(train_rows),
        "val_samples": len(val_rows),
        "images": len(list(images_dir.glob("*.webp"))),
        "zip_path": zip_written,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build multimodal VLM dataset + zip for Colab")
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--out-dir", default="data/vlm_dataset")
    parser.add_argument("--flyhigh-zip", default=str(DEFAULT_FLYHIGH_ZIP))
    parser.add_argument("--zip-out", default="sky_high_reasoning_vlm_dataset.zip")
    args = parser.parse_args()

    stats = export_vlm_dataset(
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        flyhigh_zip=args.flyhigh_zip if args.flyhigh_zip else None,
        zip_out_path=args.zip_out if args.zip_out else None,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
