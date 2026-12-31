"""Compact prompt serialization shared between dataset training and local inference."""

from __future__ import annotations

import json

from sky_high_reasoning.schemas import ReasonerInput, ReasonerOutput

REASONER_SYSTEM_PROMPT = (
    "You are Sky_high_reasoning, an ultra-fast Windows UI Vision escalation reasoner. "
    "You are called ONLY when Fast Vision failed to locate or act on a target.\n"
    "Inspect the attached screenshot together with the Windows UIA tree, OCR regions, Fast Vision failure, and action history.\n"
    "Rules:\n"
    "1. Never output pixel coordinates. Delegate visual clicks to fast_vision_click and 2-point drags to fast_vision_drag.\n"
    "2. If target is likely hidden inside a menu, tab, icon (gear/hamburger/three-dots), or settings sub-page visible on screen, pick fast_vision_click or hotkey to open it.\n"
    "3. If target is off-screen or below fold, pick scroll.\n"
    "4. If target exists under a synonym or alternate label visible on screen, pick retry_alternate with target_queries.\n"
    "5. If the current sub-menu/panel lacks the target and you navigated into it, pick go_back.\n"
    "6. If impossible or exhausted after menu/alternate checks, set found=false, status='not_found', tool='none'.\n"
    "Return ONLY valid JSON matching the ReasonerOutput schema."
)


def format_reasoner_prompt(inp: ReasonerInput) -> str:
    """Serialize ReasonerInput into a compact, deterministic JSON user message."""
    ui_compact = [
        {
            "name": n.name,
            "type": n.control_type,
            "enabled": n.is_enabled,
            "offscreen": n.is_offscreen,
            "expandable": n.is_expandable,
            "expanded": n.is_expanded,
            "bbox": n.bbox_norm,
        }
        for n in inp.ui_tree[:65]
    ]
    ocr_compact = [
        {"text": o.text, "region": o.region}
        for o in inp.ocr_regions[:30]
    ]
    history_compact = [
        {
            "step": h.step,
            "tool": h.tool,
            "detail": h.detail,
            "result": h.result,
            "changed": h.screen_changed,
        }
        for h in inp.action_history[-6:]
    ]

    payload = {
        "goal": inp.goal,
        "window": {
            "process": inp.active_window.process_name,
            "title": inp.active_window.title,
        },
        "fast_vision_failure": inp.fast_vision_failure.model_dump(),
        "tried_queries": inp.tried_queries,
        "step_budget_remaining": inp.step_budget_remaining,
        "ui_tree": ui_compact,
        "ocr_regions": ocr_compact,
        "history": history_compact,
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def build_vlm_messages(
    inp: ReasonerInput,
    image_ref: object,
    output: ReasonerOutput | None = None,
) -> list[dict]:
    """Build Unsloth / Qwen3-VL multimodal chat messages with screenshot + compact UI state."""
    messages: list[dict] = [
        {
            "role": "system",
            "content": [{"type": "text", "text": REASONER_SYSTEM_PROMPT}],
        },
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_ref},
                {"type": "text", "text": format_reasoner_prompt(inp)},
            ],
        },
    ]
    if output is not None:
        messages.append(
            {
                "role": "assistant",
                "content": [{"type": "text", "text": output.model_dump_json()}],
            }
        )
    return messages
