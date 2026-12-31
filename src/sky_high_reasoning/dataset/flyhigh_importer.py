"""Import real Windows UI screenshots & sessions from FlyHigh sky_high_unsloth_v7.zip."""

from __future__ import annotations

import json
import random
import re
import zipfile
from collections import defaultdict
from pathlib import Path

from sky_high_reasoning.dataset.synthesizer import SYNONYM_MAP
from sky_high_reasoning.reasoner.prompt_builder import build_vlm_messages
from sky_high_reasoning.schemas import (
    ActionHistoryEntry,
    ActiveWindowInfo,
    FastVisionFailure,
    ReasonerInput,
    ReasonerNextAction,
    ReasonerOutput,
    UIElementNode,
)

_TARGET_QUOTED_RE = re.compile(r"'([^']+)'")

_APP_HIDDEN_TARGETS: dict[str, list[str]] = {
    "ApplicationFrameHost.exe": ["Developer Options", "Scientific Mode", "Programmer Mode", "Diagnostic Data"],
    "explorer.exe": ["Hidden items", "File name extensions", "Folder Options", "Properties"],
    "chrome.exe": ["Clear browsing data", "Site Permissions", "Extensions Manager", "Downloads"],
    "msedge.exe": ["Clear browsing data", "Tracking prevention", "Extensions", "Site Permissions"],
    "opera.exe": ["Clear browsing data", "Ad Blocker Settings", "VPN Settings", "Extensions"],
    "notepad.exe": ["Word wrap", "Font Settings", "Page Setup", "Status Bar"],
    "charmap.exe": ["Unicode Subrange", "Group By", "Copy Character"],
    "SearchApp.exe": ["Search Indexing Options", "SafeSearch Settings"],
    "StartMenuExperienceHost.exe": ["Power Options", "All Apps", "Account Settings"],
}

_UNRELATED_NEGATIVES: list[str] = [
    "GPU Overclock Voltage",
    "Quantum Teleport Button",
    "Compile Rust Kernel",
    "Export to Photoshop PSD",
    "Order Coffee Delivery",
    "Train PyTorch Model",
]

_OPENER_HINTS = (
    "menu",
    "settings",
    "view",
    "file",
    "edit",
    "more",
    "options",
    "advanced",
    "navigation",
    "...",
    "mode",
    "search",
)


def _extract_label_from_prompt(prompt_text: str) -> str:
    m = _TARGET_QUOTED_RE.search(prompt_text)
    if m:
        return m.group(1).strip()
    cleaned = prompt_text.replace("Target:", "").split("Return only")[0].strip()
    return cleaned[:60]


def _norm_bbox_1000_to_unit(bbox: list[int] | None) -> list[float]:
    if not bbox or len(bbox) != 4:
        return [0.1, 0.1, 0.25, 0.16]
    return [round(max(0.0, min(1.0, float(v) / 1000.0)), 3) for v in bbox]


def _find_alias_for_label(label: str) -> tuple[str, list[str]] | None:
    low = label.lower().strip()
    for canonical, aliases in SYNONYM_MAP.items():
        if canonical.lower() == low:
            return aliases[0], [canonical, *aliases[1:2]]
        for alias in aliases:
            if alias.lower() == low:
                return canonical, [alias]
    if "search" in low:
        return "Find Tool", [label]
    if "mode" in low:
        return "Switch View Mode", [label]
    return None


def import_flyhigh_v7_zip(
    zip_path: str | Path,
    images_out_dir: str | Path,
    max_sessions_per_split: int | None = None,
    seed: int = 3407,
) -> tuple[list[dict], list[dict]]:
    """Convert FlyHigh v7 screenshots + controls into multimodal VLM Reasoner records."""
    zpath = Path(zip_path)
    if not zpath.exists():
        return [], []

    img_root = Path(images_out_dir)
    img_root.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    splits: dict[str, list[dict]] = {"train.jsonl": [], "val.jsonl": []}
    extracted_images: set[str] = set()

    with zipfile.ZipFile(zpath, "r") as zf:
        available = set(zf.namelist())
        for split_name in ("train.jsonl", "val.jsonl"):
            if split_name not in available:
                continue
            by_image: dict[tuple[str, str], list[dict]] = defaultdict(list)
            for line in zf.read(split_name).decode("utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                img_rel = ""
                user_txt = ""
                for msg in rec.get("messages", []):
                    if msg.get("role") == "user":
                        for blk in msg.get("content", []):
                            if blk.get("type") == "image":
                                img_rel = str(blk.get("image", ""))
                            elif blk.get("type") == "text":
                                user_txt = str(blk.get("text", ""))
                # Prefer full-frame screenshots (skip shifted sub-crops to avoid duplicates)
                if not img_rel or "_shift" in img_rel or img_rel not in available:
                    continue
                label = _extract_label_from_prompt(user_txt)
                if not label:
                    continue
                by_image[(str(rec.get("app_name", "unknown")), img_rel)].append(
                    {
                        "label": label,
                        "control_type": str(rec.get("control_type", "Control")).replace("Control", ""),
                        "bbox_norm": _norm_bbox_1000_to_unit(rec.get("target_bbox_norm")),
                    }
                )

            items = list(by_image.items())
            if max_sessions_per_split is not None:
                items = items[:max_sessions_per_split]

            out_rows: list[dict] = []
            for (app_name, img_rel), ctrls in items:
                dest_name = f"fh_{Path(img_rel).name}"
                dest_path = img_root / dest_name
                if dest_name not in extracted_images:
                    dest_path.write_bytes(zf.read(img_rel))
                    extracted_images.add(dest_name)
                rel_ref = f"images/{dest_name}"

                # Deduplicate controls on this screenshot
                seen_ctrl: set[str] = set()
                ui_nodes: list[UIElementNode] = []
                for c in ctrls:
                    key = c["label"].lower()
                    if key in seen_ctrl:
                        continue
                    seen_ctrl.add(key)
                    is_exp = c["control_type"] in {"MenuItem", "TabItem", "SplitButton", "TreeItem"} or any(
                        h in key for h in _OPENER_HINTS
                    )
                    ui_nodes.append(
                        UIElementNode(
                            name=c["label"],
                            control_type=c["control_type"] or "Button",
                            is_enabled=True,
                            is_offscreen=False,
                            is_expandable=is_exp,
                            bbox_norm=c["bbox_norm"],
                            depth=1,
                        )
                    )
                if not ui_nodes:
                    continue

                win_info = ActiveWindowInfo(process_name=app_name, title=app_name)

                # 1. Hidden-in-menu / opener samples (up to 3 distinct hidden targets per screen)
                openers = [n for n in ui_nodes if n.is_expandable]
                if openers:
                    hidden_pool = _APP_HIDDEN_TARGETS.get(app_name, ["Advanced Settings", "More Options"])
                    for idx_h, hidden_target in enumerate(hidden_pool[:3]):
                        opener = openers[idx_h % len(openers)]
                        r_in = ReasonerInput(
                            goal=f"Find and click {hidden_target}",
                            active_window=win_info,
                            fast_vision_failure=FastVisionFailure(
                                query=hidden_target, error_type="not_found", confidence=0.11
                            ),
                            ui_tree=ui_nodes[:50],
                            tried_queries=[hidden_target],
                            step_budget_remaining=rng.randint(4, 8),
                        )
                        r_out = ReasonerOutput(
                            diagnosis="hidden_in_menu",
                            reasoning_brief=f"'{hidden_target}' is not visible on {app_name}; click '{opener.name}' to inspect inside.",
                            status="delegate_fast_vision",
                            found=True,
                            next_action=ReasonerNextAction(
                                tool="fast_vision_click",
                                target_queries=[opener.name],
                            ),
                        )
                        out_rows.append(
                            {
                                "category": "hidden_in_menu",
                                "source": "flyhigh_v7",
                                "app_name": app_name,
                                "messages": build_vlm_messages(r_in, rel_ref, r_out),
                            }
                        )

                # 2. Alternate name samples using real UI controls (up to 2 per screen)
                alt_added = 0
                for n in ui_nodes:
                    alias_pair = _find_alias_for_label(n.name)
                    if alias_pair is not None:
                        asked_alias, target_list = alias_pair
                        r_in = ReasonerInput(
                            goal=f"Click {asked_alias}",
                            active_window=win_info,
                            fast_vision_failure=FastVisionFailure(
                                query=asked_alias, error_type="not_found", confidence=0.21
                            ),
                            ui_tree=ui_nodes[:50],
                            tried_queries=[asked_alias],
                            step_budget_remaining=rng.randint(3, 8),
                        )
                        r_out = ReasonerOutput(
                            diagnosis="alternate_name_needed",
                            reasoning_brief=f"'{asked_alias}' corresponds to visible '{n.name}' in {app_name}; retry Fast Vision with '{n.name}'.",
                            status="retry_alternate",
                            found=True,
                            next_action=ReasonerNextAction(
                                tool="fast_vision_click",
                                target_queries=target_list,
                            ),
                        )
                        out_rows.append(
                            {
                                "category": "alternate_name_needed",
                                "source": "flyhigh_v7",
                                "app_name": app_name,
                                "messages": build_vlm_messages(r_in, rel_ref, r_out),
                            }
                        )
                        alt_added += 1
                        if alt_added >= 2:
                            break

                # 3. 2-point drag delegation samples if 2+ controls exist
                if len(ui_nodes) >= 2:
                    for _ in range(min(2, len(ui_nodes) // 2)):
                        c1, c2 = rng.sample(ui_nodes, 2)
                        goal_drag = f"Drag {c1.name} to {c2.name}"
                        r_in = ReasonerInput(
                            goal=goal_drag,
                            active_window=win_info,
                            fast_vision_failure=FastVisionFailure(
                                query=goal_drag, error_type="no_effect", confidence=0.35
                            ),
                            ui_tree=ui_nodes[:50],
                            tried_queries=[goal_drag],
                            step_budget_remaining=rng.randint(4, 8),
                        )
                        r_out = ReasonerOutput(
                            diagnosis="needs_drag",
                            reasoning_brief="Dragging needs two endpoints; delegate both source and destination to Fast Vision.",
                            status="delegate_fast_vision",
                            found=True,
                            next_action=ReasonerNextAction(
                                tool="fast_vision_drag",
                                drag_from_query=c1.name,
                                drag_to_query=c2.name,
                            ),
                        )
                        out_rows.append(
                            {
                                "category": "needs_drag",
                                "source": "flyhigh_v7",
                                "app_name": app_name,
                                "messages": build_vlm_messages(r_in, rel_ref, r_out),
                            }
                        )

                # 4. Hard negatives (2 distinct impossible controls per real Windows screen)
                for neg in rng.sample(_UNRELATED_NEGATIVES, 2):
                    r_in = ReasonerInput(
                        goal=f"Find and click {neg}",
                        active_window=win_info,
                        fast_vision_failure=FastVisionFailure(
                            query=neg, error_type="not_found", confidence=0.03, attempts=3
                        ),
                        ui_tree=ui_nodes[:50],
                        action_history=[
                            ActionHistoryEntry(
                                step=1,
                                tool="scroll",
                                detail="scroll(down)",
                                result="checked viewport",
                                screen_changed=False,
                            )
                        ],
                        tried_queries=[neg, ui_nodes[0].name],
                        step_budget_remaining=1,
                    )
                    r_out = ReasonerOutput(
                        diagnosis="impossible",
                        reasoning_brief=f"'{neg}' does not exist in {app_name} based on the screenshot and UI controls.",
                        status="not_found",
                        found=False,
                        next_action=ReasonerNextAction(tool="none"),
                    )
                    out_rows.append(
                        {
                            "category": "impossible",
                            "source": "flyhigh_v7",
                            "app_name": app_name,
                            "messages": build_vlm_messages(r_in, rel_ref, r_out),
                        }
                    )

            splits[split_name] = out_rows

    return splits["train.jsonl"], splits["val.jsonl"]
