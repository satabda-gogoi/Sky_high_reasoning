"""Synthesize Reasoner training pairs from Windows captures and Windows UI curricula."""

from __future__ import annotations

import json
import random
from pathlib import Path

from pydantic import BaseModel

from sky_high_reasoning.schemas import (
    ActionHistoryEntry,
    ActiveWindowInfo,
    CaptureStepRecord,
    FastVisionFailure,
    OCRRegion,
    ReasonerInput,
    ReasonerNextAction,
    ReasonerOutput,
    UIElementNode,
)


class ReasonerTrainingPair(BaseModel):
    category: str
    input: ReasonerInput
    output: ReasonerOutput


SYNONYM_MAP: dict[str, list[str]] = {
    "Settings": ["Preferences", "Options", "Configuration", "Gear icon"],
    "Delete": ["Remove", "Move to Trash", "Erase", "Recycle"],
    "Exit": ["Quit", "Close App", "Leave"],
    "Save As": ["Export", "Download Copy", "Save Copy"],
    "Dark Mode": ["Dark Theme", "Night Mode", "Dark Appearance"],
    "More options": ["Menu", "Overflow", "Three dots", "Hamburger menu"],
    "Developer Options": ["Dev Settings", "Debug Mode", "Advanced Developer"],
    "Privacy": ["Security & Privacy", "Data Controls", "Permissions"],
    "Zoom In": ["Increase Magnification", "Enlarge View"],
    "Back": ["Previous Page", "Return", "Go Back"],
    "Clear Cache": ["Reset Cache", "Delete Temporary Files"],
    "Check for Updates": ["Update App", "Software Update"],
}

_MENU_HINTS = (
    "menu",
    "settings",
    "preferences",
    "options",
    "more",
    "advanced",
    "file",
    "edit",
    "view",
    "tools",
    "help",
    "account",
    "profile",
    "...",
    "☰",
)


def _node(
    name: str,
    control_type: str = "Button",
    *,
    is_enabled: bool = True,
    is_offscreen: bool = False,
    is_expandable: bool = False,
    bbox: list[float] | None = None,
    depth: int = 1,
) -> UIElementNode:
    return UIElementNode(
        name=name,
        control_type=control_type,
        is_enabled=is_enabled,
        is_offscreen=is_offscreen,
        is_expandable=is_expandable,
        bbox_norm=bbox or [0.1, 0.1, 0.25, 0.16],
        depth=depth,
    )


def _looks_like_menu_opener(label: str) -> bool:
    low = label.lower().strip()
    return any(hint in low for hint in _MENU_HINTS)


def episodes_to_training_pairs(raw_dir: str | Path) -> list[ReasonerTrainingPair]:
    """Convert recorded Windows episodes (`episode.jsonl`) into Reasoner pairs."""
    root = Path(raw_dir)
    if not root.exists():
        return []

    pairs: list[ReasonerTrainingPair] = []
    for ep_file in sorted(root.glob("*/episode.jsonl")):
        steps: list[CaptureStepRecord] = []
        for line in ep_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                steps.append(CaptureStepRecord.model_validate_json(line))
        if len(steps) < 2:
            continue

        meta_file = ep_file.parent / "meta.json"
        goal = ""
        if meta_file.exists():
            try:
                goal = str(json.loads(meta_file.read_text(encoding="utf-8")).get("goal", ""))
            except Exception:
                goal = ""

        final_target = steps[-1].clicked_element_name or goal or "target button"
        for i in range(len(steps) - 1):
            cur = steps[i]
            nxt = steps[i + 1]
            action = cur.user_action_type.lower()

            if "scroll" in action:
                direction = "up" if "up" in action else "down"
                pairs.append(
                    ReasonerTrainingPair(
                        category="scrolled_out",
                        input=ReasonerInput(
                            goal=f"Find and click {final_target}",
                            active_window=cur.active_window,
                            fast_vision_failure=FastVisionFailure(
                                query=final_target, error_type="not_found", confidence=0.12
                            ),
                            ui_tree=cur.ui_tree,
                            ocr_regions=cur.ocr_regions,
                            tried_queries=[final_target],
                            step_budget_remaining=max(2, len(steps) - i + 2),
                        ),
                        output=ReasonerOutput(
                            diagnosis="scrolled_out",
                            reasoning_brief=f"'{final_target}' is not visible in the current viewport; scroll {direction} to reveal it.",
                            status="execute_action",
                            found=True,
                            next_action=ReasonerNextAction(
                                tool="scroll", scroll_direction=direction, scroll_amount=4
                            ),
                        ),
                    )
                )
            elif cur.clicked_element_name:
                clicked = cur.clicked_element_name
                is_back = "back" in clicked.lower() or "close" in clicked.lower()
                if is_back:
                    pairs.append(
                        ReasonerTrainingPair(
                            category="wrong_subtree",
                            input=ReasonerInput(
                                goal=f"Find and click {final_target}",
                                active_window=cur.active_window,
                                fast_vision_failure=FastVisionFailure(
                                    query=final_target, error_type="not_found", confidence=0.1
                                ),
                                ui_tree=cur.ui_tree,
                                ocr_regions=cur.ocr_regions,
                                action_history=[
                                    ActionHistoryEntry(
                                        step=1,
                                        tool="fast_vision_click",
                                        detail="previous menu",
                                        result="opened wrong panel",
                                        screen_changed=True,
                                    )
                                ],
                                tried_queries=[final_target],
                                step_budget_remaining=max(2, len(steps) - i + 2),
                            ),
                            output=ReasonerOutput(
                                diagnosis="wrong_subtree",
                                reasoning_brief=f"Current panel lacks '{final_target}'; go back via '{clicked}' to check another path.",
                                status="go_back",
                                found=True,
                                next_action=ReasonerNextAction(
                                    tool="go_back", target_queries=[clicked, "Back"]
                                ),
                            ),
                        )
                    )
                elif nxt.clicked_element_name or _looks_like_menu_opener(clicked):
                    pairs.append(
                        ReasonerTrainingPair(
                            category="hidden_in_menu",
                            input=ReasonerInput(
                                goal=f"Find and click {final_target}",
                                active_window=cur.active_window,
                                fast_vision_failure=FastVisionFailure(
                                    query=final_target, error_type="not_found", confidence=0.15
                                ),
                                ui_tree=cur.ui_tree,
                                ocr_regions=cur.ocr_regions,
                                tried_queries=[final_target],
                                step_budget_remaining=max(2, len(steps) - i + 2),
                            ),
                            output=ReasonerOutput(
                                diagnosis="hidden_in_menu",
                                reasoning_brief=f"'{final_target}' is likely inside '{clicked}'; open it via Fast Vision.",
                                status="delegate_fast_vision",
                                found=True,
                                next_action=ReasonerNextAction(
                                    tool="fast_vision_click",
                                    target_queries=[clicked] + SYNONYM_MAP.get(clicked, [])[:2],
                                ),
                            ),
                        )
                    )
    return pairs


def _build_hidden_menu_scenarios() -> list[dict]:
    return [
        {
            "app": ("ms-settings.exe", "Settings"),
            "target": "Developer Options",
            "opener": "System",
            "opener_type": "TabItem",
            "distractors": ["Bluetooth & devices", "Network & internet", "Personalization", "Apps"],
            "extra_ocr": ["Home", "Find a setting", "System", "Network"],
        },
        {
            "app": ("explorer.exe", "File Explorer"),
            "target": "Hidden items",
            "opener": "View",
            "opener_type": "MenuItem",
            "distractors": ["New", "Cut", "Copy", "Sort", "Details"],
            "extra_ocr": ["Quick access", "Desktop", "Documents", "View"],
        },
        {
            "app": ("Code.exe", "Visual Studio Code"),
            "target": "Keyboard Shortcuts",
            "opener": "Manage",
            "opener_type": "Button",
            "distractors": ["Explorer", "Search", "Source Control", "Extensions"],
            "extra_ocr": ["Welcome", "Open Folder", "Manage"],
        },
        {
            "app": ("msedge.exe", "Microsoft Edge"),
            "target": "Clear browsing data",
            "opener": "Settings and more",
            "opener_type": "Button",
            "distractors": ["Back", "Forward", "Refresh", "Favorites", "Profile"],
            "extra_ocr": ["New tab", "Search the web", "..."],
        },
        {
            "app": ("notepad.exe", "Untitled - Notepad"),
            "target": "Word wrap",
            "opener": "View",
            "opener_type": "MenuItem",
            "distractors": ["File", "Edit", "Settings"],
            "extra_ocr": ["File", "Edit", "View"],
        },
        {
            "app": ("sky_test_gui.exe", "Sky_high_reasoning Test Sandbox"),
            "target": "Diagnostics Export",
            "opener": "More Menu",
            "opener_type": "MenuItem",
            "distractors": ["Home", "Profile", "Help"],
            "extra_ocr": ["Dashboard", "More Menu", "Status: Ready"],
        },
        {
            "app": ("sky_test_gui.exe", "Sky_high_reasoning Test Sandbox"),
            "target": "Enable Turbo Cache",
            "opener": "Advanced",
            "opener_type": "TabItem",
            "distractors": ["General", "Appearance", "Back"],
            "extra_ocr": ["Settings", "General", "Advanced"],
        },
    ]


def _build_scroll_scenarios() -> list[dict]:
    return [
        {
            "app": ("ms-settings.exe", "Settings - System"),
            "target": "About",
            "direction": "down",
            "visible": ["Display", "Sound", "Notifications", "Power & battery", "Storage"],
        },
        {
            "app": ("msedge.exe", "Settings - Privacy"),
            "target": "Reset settings",
            "direction": "down",
            "visible": ["Tracking prevention", "Cookies", "Site permissions", "Downloads"],
        },
        {
            "app": ("sky_test_gui.exe", "Sky_high_reasoning Test Sandbox"),
            "target": "Secret Reset Token",
            "direction": "down",
            "visible": ["Option 1", "Option 2", "Option 3", "Option 4", "Option 5"],
        },
        {
            "app": ("explorer.exe", "Downloads"),
            "target": "archive_top_report.zip",
            "direction": "up",
            "visible": ["notes_final.txt", "temp_build.log", "z_backup.tar"],
        },
    ]


def _build_drag_scenarios() -> list[dict]:
    return [
        {
            "app": ("mspaint.exe", "Untitled - Paint"),
            "goal": "Drag the brush size slider from min to 75%",
            "from_q": "Brush size slider thumb",
            "to_q": "75% mark on brush size track",
            "nodes": ["Pencil", "Brush size slider thumb", "Colors", "Zoom"],
        },
        {
            "app": ("explorer.exe", "File Explorer"),
            "goal": "Drag report.pdf into the Archive folder",
            "from_q": "report.pdf",
            "to_q": "Archive folder",
            "nodes": ["report.pdf", "notes.txt", "Archive folder", "Desktop"],
        },
        {
            "app": ("Code.exe", "Visual Studio Code"),
            "goal": "Drag the sidebar divider right to widen Explorer",
            "from_q": "Explorer sidebar vertical splitter",
            "to_q": "Center editor left edge",
            "nodes": ["Explorer", "Search", "main.py"],
        },
    ]


def _build_impossible_scenarios() -> list[dict]:
    return [
        {
            "app": ("notepad.exe", "Untitled - Notepad"),
            "missing": "GPU Overclock Voltage",
            "visible": ["File", "Edit", "View", "Settings", "Word wrap", "Font"],
            "tried": ["GPU Overclock Voltage", "Overclock", "Hardware Tuning"],
        },
        {
            "app": ("calc.exe", "Calculator"),
            "missing": "Export to Photoshop PSD",
            "visible": ["Open Navigation", "Standard", "Clear", "Equals"],
            "tried": ["Export to Photoshop PSD", "Export", "Save As"],
        },
        {
            "app": ("sky_test_gui.exe", "Sky_high_reasoning Test Sandbox"),
            "missing": "Quantum Teleport Button",
            "visible": ["Home", "General", "Advanced", "Back", "Exit"],
            "tried": ["Quantum Teleport Button", "Teleport", "Quantum"],
        },
    ]


def generate_curriculum_pairs(
    count_per_category: int = 60,
    seed: int = 3407,
) -> list[ReasonerTrainingPair]:
    """Generate balanced Windows hidden-UI, scroll, synonym, go-back, drag, and negative pairs."""
    rng = random.Random(seed)
    pairs: list[ReasonerTrainingPair] = []

    hidden_specs = _build_hidden_menu_scenarios()
    scroll_specs = _build_scroll_scenarios()
    drag_specs = _build_drag_scenarios()
    impossible_specs = _build_impossible_scenarios()
    synonym_items = list(SYNONYM_MAP.items())

    for i in range(count_per_category):
        # 1. Hidden in menu / sub-page
        hs = hidden_specs[i % len(hidden_specs)]
        proc, title = hs["app"]
        ui_nodes = [_node(hs["opener"], hs["opener_type"], is_expandable=True)]
        ui_nodes.extend(_node(d, "Button") for d in hs["distractors"])
        rng.shuffle(ui_nodes)
        pairs.append(
            ReasonerTrainingPair(
                category="hidden_in_menu",
                input=ReasonerInput(
                    goal=f"Find and click {hs['target']}",
                    active_window=ActiveWindowInfo(process_name=proc, title=title),
                    fast_vision_failure=FastVisionFailure(
                        query=hs["target"], error_type="not_found", confidence=0.14
                    ),
                    ui_tree=ui_nodes,
                    ocr_regions=[OCRRegion(text=t, region="top-bar") for t in hs["extra_ocr"]],
                    tried_queries=[hs["target"]],
                    step_budget_remaining=rng.randint(4, 8),
                ),
                output=ReasonerOutput(
                    diagnosis="hidden_in_menu",
                    reasoning_brief=f"'{hs['target']}' is not on the top screen and is likely nested under '{hs['opener']}'.",
                    status="delegate_fast_vision",
                    found=True,
                    next_action=ReasonerNextAction(
                        tool="fast_vision_click",
                        target_queries=[hs["opener"]] + SYNONYM_MAP.get(hs["opener"], [])[:2],
                    ),
                ),
            )
        )

        # 2. Scrolled out
        ss = scroll_specs[i % len(scroll_specs)]
        proc, title = ss["app"]
        s_nodes = [_node(v, "ListItem") for v in ss["visible"]]
        s_nodes.append(_node(ss["target"], "Button", is_offscreen=True, bbox=[0.2, 1.15, 0.5, 1.22]))
        s_nodes.append(_node("Vertical ScrollBar", "ScrollBar", bbox=[0.96, 0.15, 0.99, 0.92]))
        pairs.append(
            ReasonerTrainingPair(
                category="scrolled_out",
                input=ReasonerInput(
                    goal=f"Click {ss['target']}",
                    active_window=ActiveWindowInfo(process_name=proc, title=title),
                    fast_vision_failure=FastVisionFailure(
                        query=ss["target"], error_type="not_found", confidence=0.08
                    ),
                    ui_tree=s_nodes,
                    ocr_regions=[OCRRegion(text=v, region="center") for v in ss["visible"][:3]],
                    tried_queries=[ss["target"]],
                    step_budget_remaining=rng.randint(4, 8),
                ),
                output=ReasonerOutput(
                    diagnosis="scrolled_out",
                    reasoning_brief=f"'{ss['target']}' is offscreen inside a scrollable list; scroll {ss['direction']} first.",
                    status="execute_action",
                    found=True,
                    next_action=ReasonerNextAction(
                        tool="scroll", scroll_direction=ss["direction"], scroll_amount=4
                    ),
                ),
            )
        )

        # 3. Alternate name needed
        actual_label, alts = synonym_items[i % len(synonym_items)]
        asked_alias = alts[i % len(alts)]
        alt_nodes = [
            _node(actual_label, "Button"),
            _node("Help", "Button"),
            _node("Home", "TabItem"),
        ]
        rng.shuffle(alt_nodes)
        pairs.append(
            ReasonerTrainingPair(
                category="alternate_name_needed",
                input=ReasonerInput(
                    goal=f"Click {asked_alias}",
                    active_window=ActiveWindowInfo(process_name="app.exe", title="Application Window"),
                    fast_vision_failure=FastVisionFailure(
                        query=asked_alias, error_type="not_found", confidence=0.22
                    ),
                    ui_tree=alt_nodes,
                    ocr_regions=[OCRRegion(text=actual_label, region="top-right")],
                    tried_queries=[asked_alias],
                    step_budget_remaining=rng.randint(3, 8),
                ),
                output=ReasonerOutput(
                    diagnosis="alternate_name_needed",
                    reasoning_brief=f"'{asked_alias}' is labeled '{actual_label}' in the active UI; retry Fast Vision with '{actual_label}'.",
                    status="retry_alternate",
                    found=True,
                    next_action=ReasonerNextAction(
                        tool="fast_vision_click",
                        target_queries=[actual_label] + [a for a in alts if a != asked_alias][:2],
                    ),
                ),
            )
        )

        # 4. Wrong subtree -> go_back
        wrong_panel = rng.choice(["Network", "Appearance", "Notifications", "Plugins"])
        target_goal = rng.choice(["Enable Turbo Cache", "Clear Cache", "Diagnostics Export"])
        pairs.append(
            ReasonerTrainingPair(
                category="wrong_subtree",
                input=ReasonerInput(
                    goal=f"Find and click {target_goal}",
                    active_window=ActiveWindowInfo(
                        process_name="sky_test_gui.exe",
                        title=f"Settings - {wrong_panel}",
                    ),
                    fast_vision_failure=FastVisionFailure(
                        query=target_goal, error_type="not_found", confidence=0.05
                    ),
                    ui_tree=[
                        _node("Back", "Button", bbox=[0.02, 0.04, 0.1, 0.09]),
                        _node(f"{wrong_panel} Toggle", "CheckBox"),
                        _node("Reset Defaults", "Button"),
                    ],
                    ocr_regions=[
                        OCRRegion(text="Back", region="top-left"),
                        OCRRegion(text=wrong_panel, region="top-bar"),
                    ],
                    action_history=[
                        ActionHistoryEntry(
                            step=1,
                            tool="fast_vision_click",
                            detail=wrong_panel,
                            result=f"opened {wrong_panel}",
                            screen_changed=True,
                        )
                    ],
                    tried_queries=[target_goal, wrong_panel],
                    step_budget_remaining=rng.randint(3, 7),
                ),
                output=ReasonerOutput(
                    diagnosis="wrong_subtree",
                    reasoning_brief=f"'{wrong_panel}' panel does not contain '{target_goal}'; go back to try another menu.",
                    status="go_back",
                    found=True,
                    next_action=ReasonerNextAction(
                        tool="go_back", target_queries=["Back", "Close"]
                    ),
                ),
            )
        )

        # 5. Needs drag -> delegate 2-point drag to Fast Vision
        ds = drag_specs[i % len(drag_specs)]
        proc, title = ds["app"]
        pairs.append(
            ReasonerTrainingPair(
                category="needs_drag",
                input=ReasonerInput(
                    goal=ds["goal"],
                    active_window=ActiveWindowInfo(process_name=proc, title=title),
                    fast_vision_failure=FastVisionFailure(
                        query=ds["goal"], error_type="no_effect", confidence=0.4
                    ),
                    ui_tree=[_node(n, "Control") for n in ds["nodes"]],
                    ocr_regions=[OCRRegion(text=n, region="center") for n in ds["nodes"][:2]],
                    tried_queries=[ds["goal"]],
                    step_budget_remaining=rng.randint(4, 8),
                ),
                output=ReasonerOutput(
                    diagnosis="needs_drag",
                    reasoning_brief="This task requires dragging between two points; delegate both endpoints to Fast Vision.",
                    status="delegate_fast_vision",
                    found=True,
                    next_action=ReasonerNextAction(
                        tool="fast_vision_drag",
                        drag_from_query=ds["from_q"],
                        drag_to_query=ds["to_q"],
                    ),
                ),
            )
        )

        # 6. Impossible / truly absent -> found=False
        im = impossible_specs[i % len(impossible_specs)]
        proc, title = im["app"]
        pairs.append(
            ReasonerTrainingPair(
                category="impossible",
                input=ReasonerInput(
                    goal=f"Find and click {im['missing']}",
                    active_window=ActiveWindowInfo(process_name=proc, title=title),
                    fast_vision_failure=FastVisionFailure(
                        query=im["missing"], error_type="not_found", confidence=0.02, attempts=3
                    ),
                    ui_tree=[_node(v, "Button") for v in im["visible"]],
                    ocr_regions=[OCRRegion(text=v, region="top-bar") for v in im["visible"][:3]],
                    action_history=[
                        ActionHistoryEntry(
                            step=1,
                            tool="fast_vision_click",
                            detail="Settings",
                            result="checked menus",
                            screen_changed=True,
                        ),
                        ActionHistoryEntry(
                            step=2,
                            tool="scroll",
                            detail="down",
                            result="bottom reached",
                            screen_changed=False,
                        ),
                    ],
                    tried_queries=im["tried"],
                    step_budget_remaining=1,
                ),
                output=ReasonerOutput(
                    diagnosis="impossible",
                    reasoning_brief=f"'{im['missing']}' does not exist in {title} after checking menus, scrolling, and alternate names.",
                    status="not_found",
                    found=False,
                    next_action=ReasonerNextAction(tool="none"),
                ),
            )
        )

    rng.shuffle(pairs)
    return pairs


def build_full_dataset(
    raw_dir: str | Path = "data/raw",
    curriculum_per_category: int = 80,
    seed: int = 3407,
) -> list[ReasonerTrainingPair]:
    """Combine real captured Windows episodes with synthetic curriculum pairs."""
    real_pairs = episodes_to_training_pairs(raw_dir)
    synth_pairs = generate_curriculum_pairs(
        count_per_category=curriculum_per_category, seed=seed
    )
    combined = real_pairs + synth_pairs
    rng = random.Random(seed)
    rng.shuffle(combined)
    return combined
