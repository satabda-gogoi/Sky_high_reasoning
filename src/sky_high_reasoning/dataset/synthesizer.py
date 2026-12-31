"""Synthesize Reasoner training pairs from Windows captures and procedural Windows UI curricula."""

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
    "Rename": ["Edit Name", "Change Title"],
    "Properties": ["Details", "File Info", "Metadata"],
    "Extensions": ["Plugins", "Add-ons", "Marketplace"],
    "Notifications": ["Alerts", "Notification Settings"],
    "Accounts": ["Profile", "User Account", "Sign-in Options"],
    "Display": ["Screen Resolution", "Monitor Settings"],
    "Sound": ["Audio", "Volume Mixer", "Output Devices"],
    "History": ["Recent Activity", "Browsing History"],
    "Downloads": ["Saved Files", "Download Manager"],
    "Print": ["Print Page", "Printer Setup"],
    "Find": ["Search Text", "Search in Page"],
    "Refresh": ["Reload", "Sync"],
}

_APP_POOL: list[tuple[str, str]] = [
    ("ms-settings.exe", "Settings"),
    ("explorer.exe", "File Explorer"),
    ("Code.exe", "Visual Studio Code"),
    ("msedge.exe", "Microsoft Edge"),
    ("chrome.exe", "Google Chrome"),
    ("notepad.exe", "Untitled - Notepad"),
    ("mspaint.exe", "Untitled - Paint"),
    ("Taskmgr.exe", "Task Manager"),
    ("WindowsTerminal.exe", "Windows Terminal"),
    ("calc.exe", "Calculator"),
    ("SnippingTool.exe", "Snipping Tool"),
    ("Photos.exe", "Microsoft Photos"),
    ("sky_test_gui.exe", "Sky_high_reasoning Test Sandbox"),
]

_COMMON_DISTRACTORS: list[str] = [
    "Home",
    "Dashboard",
    "Profile",
    "Help",
    "About",
    "Search",
    "Refresh",
    "Share",
    "Print",
    "Status",
    "Cut",
    "Copy",
    "Paste",
    "Undo",
    "Redo",
    "Minimize",
    "Maximize",
    "Favorites",
    "Recent",
    "Storage",
    "Personalization",
    "Bluetooth & devices",
    "Time & language",
    "Accessibility",
]

_GOAL_VERBS: list[str] = [
    "Find and click {t}",
    "Click {t}",
    "Open {t}",
    "Locate and press {t}",
    "Trigger {t}",
]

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
    rng: random.Random | None = None,
) -> UIElementNode:
    if bbox is None and rng is not None:
        x1 = round(rng.uniform(0.03, 0.72), 3)
        y1 = round(rng.uniform(0.04, 0.78), 3)
        bbox = [x1, y1, round(min(0.98, x1 + rng.uniform(0.08, 0.22)), 3), round(min(0.96, y1 + 0.06), 3)]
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
        ("ms-settings.exe", "Settings", "Developer Options", "System", "TabItem"),
        ("ms-settings.exe", "Settings - System", "Hardware Acceleration", "Display", "TabItem"),
        ("ms-settings.exe", "Settings", "Startup Apps", "Apps", "TabItem"),
        ("ms-settings.exe", "Settings", "Proxy Server", "Network & internet", "TabItem"),
        ("explorer.exe", "File Explorer", "Hidden items", "View", "MenuItem"),
        ("explorer.exe", "File Explorer", "File name extensions", "Show", "MenuItem"),
        ("explorer.exe", "File Explorer", "Folder Options", "More options", "Button"),
        ("Code.exe", "Visual Studio Code", "Keyboard Shortcuts", "Manage", "Button"),
        ("Code.exe", "Visual Studio Code", "Command Palette", "View", "MenuItem"),
        ("Code.exe", "Visual Studio Code", "Auto Save", "File", "MenuItem"),
        ("msedge.exe", "Microsoft Edge", "Clear browsing data", "Settings and more", "Button"),
        ("msedge.exe", "Microsoft Edge", "Site Permissions", "Settings", "MenuItem"),
        ("chrome.exe", "Google Chrome", "Incognito Window", "More options", "Button"),
        ("chrome.exe", "Google Chrome", "Extensions Manager", "More tools", "MenuItem"),
        ("notepad.exe", "Untitled - Notepad", "Word wrap", "View", "MenuItem"),
        ("notepad.exe", "Untitled - Notepad", "Page Setup", "File", "MenuItem"),
        ("WindowsTerminal.exe", "Windows Terminal", "Open JSON Settings", "Settings", "MenuItem"),
        ("Taskmgr.exe", "Task Manager", "Run new task", "File", "MenuItem"),
        ("sky_test_gui.exe", "Sky_high_reasoning Test Sandbox", "Diagnostics Export", "More Menu", "MenuItem"),
        ("sky_test_gui.exe", "Sky_high_reasoning Test Sandbox", "Enable Turbo Cache", "Advanced", "TabItem"),
        ("sky_test_gui.exe", "Sky_high_reasoning Test Sandbox", "Clear Cache", "Advanced", "TabItem"),
    ]


def _build_scroll_scenarios() -> list[dict]:
    return [
        {"app": ("ms-settings.exe", "Settings - System"), "target": "About", "direction": "down", "visible": ["Display", "Sound", "Notifications", "Power & battery", "Storage", "Nearby sharing"]},
        {"app": ("ms-settings.exe", "Settings - Privacy"), "target": "Diagnostic data", "direction": "down", "visible": ["General", "Speech", "Inking", "Activity history"]},
        {"app": ("msedge.exe", "Settings - Privacy"), "target": "Reset settings", "direction": "down", "visible": ["Tracking prevention", "Cookies", "Site permissions", "Downloads"]},
        {"app": ("chrome.exe", "Settings - System"), "target": "Hardware acceleration", "direction": "down", "visible": ["Continue running background apps", "Proxy settings"]},
        {"app": ("Code.exe", "Settings - Editor"), "target": "Word Wrap Column", "direction": "down", "visible": ["Font Size", "Font Family", "Tab Size", "Render Whitespace"]},
        {"app": ("sky_test_gui.exe", "Sky_high_reasoning Test Sandbox"), "target": "Secret Reset Token", "direction": "down", "visible": ["Standard Option 1", "Standard Option 2", "Standard Option 3", "Standard Option 4"]},
        {"app": ("explorer.exe", "Downloads"), "target": "archive_top_report.zip", "direction": "up", "visible": ["notes_final.txt", "temp_build.log", "z_backup.tar"]},
        {"app": ("ms-settings.exe", "Installed apps"), "target": "7-Zip File Manager", "direction": "up", "visible": ["Windows Terminal", "Zoom", "Xbox Live"]},
    ]


def _build_drag_scenarios() -> list[dict]:
    return [
        {"app": ("mspaint.exe", "Untitled - Paint"), "goal": "Drag the brush size slider from min to 75%", "from_q": "Brush size slider thumb", "to_q": "75% mark on brush size track", "nodes": ["Pencil", "Brush size slider thumb", "Colors", "Zoom"]},
        {"app": ("explorer.exe", "File Explorer"), "goal": "Drag report.pdf into the Archive folder", "from_q": "report.pdf", "to_q": "Archive folder", "nodes": ["report.pdf", "notes.txt", "Archive folder", "Desktop"]},
        {"app": ("Code.exe", "Visual Studio Code"), "goal": "Drag the sidebar divider right to widen Explorer", "from_q": "Explorer sidebar vertical splitter", "to_q": "Center editor left edge", "nodes": ["Explorer", "Search", "main.py"]},
        {"app": ("Photos.exe", "Microsoft Photos"), "goal": "Drag brightness slider thumb to bright right side", "from_q": "Brightness slider thumb", "to_q": "Brightness slider max end", "nodes": ["Crop", "Adjustments", "Brightness slider thumb", "Save"]},
        {"app": ("ms-settings.exe", "Sound Mixer"), "goal": "Drag master volume slider thumb to 50% mark", "from_q": "Master volume slider thumb", "to_q": "Volume track midpoint", "nodes": ["Output device", "Master volume slider thumb", "Mute"]},
        {"app": ("chrome.exe", "Google Chrome"), "goal": "Drag Research tab to the pinned left strip", "from_q": "Research tab", "to_q": "Leftmost tab bar edge", "nodes": ["New Tab", "Research tab", "Settings tab"]},
    ]


def _build_impossible_scenarios() -> list[dict]:
    return [
        ("notepad.exe", "Untitled - Notepad", "GPU Overclock Voltage", ["File", "Edit", "View", "Settings", "Word wrap", "Font"], ["GPU Overclock Voltage", "Overclock", "Hardware Tuning"]),
        ("calc.exe", "Calculator", "Export to Photoshop PSD", ["Open Navigation", "Standard", "Clear", "Equals"], ["Export to Photoshop PSD", "Export", "Save As"]),
        ("mspaint.exe", "Untitled - Paint", "Compile Rust Kernel", ["File", "Pencil", "Brushes", "Shapes", "Resize"], ["Compile Rust Kernel", "Build", "Compiler"]),
        ("Taskmgr.exe", "Task Manager", "Order Coffee Delivery", ["Processes", "Performance", "App history", "Startup apps"], ["Order Coffee Delivery", "Shop", "Checkout"]),
        ("explorer.exe", "File Explorer", "Train PyTorch Model", ["New", "Cut", "Copy", "Sort", "View", "Properties"], ["Train PyTorch Model", "Run Training", "ML Studio"]),
        ("sky_test_gui.exe", "Sky_high_reasoning Test Sandbox", "Quantum Teleport Button", ["Home", "General", "Advanced", "Back", "Exit"], ["Quantum Teleport Button", "Teleport", "Quantum"]),
    ]


def _sample_distractors(rng: random.Random, exclude: set[str], count: int) -> list[str]:
    pool = [d for d in _COMMON_DISTRACTORS if d.lower() not in exclude]
    return rng.sample(pool, min(count, len(pool)))


def generate_curriculum_pairs(
    count_per_category: int = 60,
    seed: int = 3407,
) -> list[ReasonerTrainingPair]:
    """Generate diverse procedural Windows hidden-UI, scroll, synonym, go-back, drag, and negative pairs."""
    rng = random.Random(seed)
    pairs: list[ReasonerTrainingPair] = []

    hidden_specs = _build_hidden_menu_scenarios()
    scroll_specs = _build_scroll_scenarios()
    drag_specs = _build_drag_scenarios()
    impossible_specs = _build_impossible_scenarios()
    synonym_items = list(SYNONYM_MAP.items())
    err_types = ["not_found", "low_confidence", "ambiguous"]
    wrong_panels = ["Network", "Appearance", "Notifications", "Plugins", "Privacy", "Telemetry", "Shortcuts", "Billing"]
    hidden_goals = ["Enable Turbo Cache", "Clear Cache", "Diagnostics Export", "Developer Options", "Hidden items", "Word wrap", "Auto Save"]

    for i in range(count_per_category):
        # 1. Hidden in menu / sub-page (procedural distractors, bboxes, goal verbs, error types)
        proc, title, target, opener, opener_type = hidden_specs[i % len(hidden_specs)]
        distractors = _sample_distractors(rng, {target.lower(), opener.lower()}, rng.randint(4, 8))
        ui_nodes = [_node(opener, opener_type, is_expandable=True, rng=rng)]
        ui_nodes.extend(_node(d, rng.choice(["Button", "MenuItem", "TabItem"]), rng=rng) for d in distractors)
        rng.shuffle(ui_nodes)
        ocr_items = [OCRRegion(text=opener, region=rng.choice(["top-bar", "top-left", "left-sidebar"]))]
        ocr_items.extend(OCRRegion(text=d, region="center") for d in distractors[: rng.randint(2, 4)])
        goal_text = rng.choice(_GOAL_VERBS).format(t=target)
        pairs.append(
            ReasonerTrainingPair(
                category="hidden_in_menu",
                input=ReasonerInput(
                    goal=goal_text,
                    active_window=ActiveWindowInfo(process_name=proc, title=title),
                    fast_vision_failure=FastVisionFailure(
                        query=target,
                        error_type=rng.choice(err_types),
                        confidence=round(rng.uniform(0.02, 0.35), 2),
                        attempts=rng.randint(1, 2),
                    ),
                    ui_tree=ui_nodes,
                    ocr_regions=ocr_items,
                    tried_queries=[target],
                    step_budget_remaining=rng.randint(3, 8),
                ),
                output=ReasonerOutput(
                    diagnosis="hidden_in_menu",
                    reasoning_brief=f"'{target}' is not visible at top level; open '{opener}' to look inside.",
                    status="delegate_fast_vision",
                    found=True,
                    next_action=ReasonerNextAction(
                        tool="fast_vision_click",
                        target_queries=[opener] + SYNONYM_MAP.get(opener, [])[:2],
                    ),
                ),
            )
        )

        # 2. Scrolled out (varied visible items, offscreen bbox, scrollbars, history)
        ss = scroll_specs[i % len(scroll_specs)]
        s_proc, s_title = ss["app"]
        vis = list(ss["visible"]) + _sample_distractors(rng, {ss["target"].lower()}, rng.randint(1, 3))
        rng.shuffle(vis)
        s_nodes = [_node(v, rng.choice(["ListItem", "Button"]), rng=rng) for v in vis]
        off_y = round(rng.uniform(1.08, 1.45), 3) if ss["direction"] == "down" else round(rng.uniform(-0.35, -0.08), 3)
        s_nodes.append(_node(ss["target"], "Button", is_offscreen=True, bbox=[0.2, off_y, 0.48, round(off_y + 0.06, 3)]))
        s_nodes.append(_node("Vertical ScrollBar", "ScrollBar", bbox=[0.96, 0.15, 0.99, 0.92]))
        pairs.append(
            ReasonerTrainingPair(
                category="scrolled_out",
                input=ReasonerInput(
                    goal=rng.choice(_GOAL_VERBS).format(t=ss["target"]),
                    active_window=ActiveWindowInfo(process_name=s_proc, title=s_title),
                    fast_vision_failure=FastVisionFailure(
                        query=ss["target"],
                        error_type="not_found",
                        confidence=round(rng.uniform(0.01, 0.2), 2),
                    ),
                    ui_tree=s_nodes,
                    ocr_regions=[OCRRegion(text=v, region="center") for v in vis[: rng.randint(2, 4)]],
                    tried_queries=[ss["target"]],
                    step_budget_remaining=rng.randint(3, 8),
                ),
                output=ReasonerOutput(
                    diagnosis="scrolled_out",
                    reasoning_brief=f"'{ss['target']}' is offscreen in a scrollable list; scroll {ss['direction']} to reveal it.",
                    status="execute_action",
                    found=True,
                    next_action=ReasonerNextAction(
                        tool="scroll", scroll_direction=ss["direction"], scroll_amount=4
                    ),
                ),
            )
        )

        # 3. Alternate name needed (varied apps, distractors, and aliases)
        actual_label, alts = synonym_items[i % len(synonym_items)]
        asked_alias = rng.choice(alts)
        a_proc, a_title = rng.choice(_APP_POOL)
        a_dist = _sample_distractors(rng, {actual_label.lower(), asked_alias.lower()}, rng.randint(3, 6))
        alt_nodes = [_node(actual_label, rng.choice(["Button", "MenuItem"]), rng=rng)]
        alt_nodes.extend(_node(d, "Button", rng=rng) for d in a_dist)
        rng.shuffle(alt_nodes)
        pairs.append(
            ReasonerTrainingPair(
                category="alternate_name_needed",
                input=ReasonerInput(
                    goal=rng.choice(_GOAL_VERBS).format(t=asked_alias),
                    active_window=ActiveWindowInfo(process_name=a_proc, title=a_title),
                    fast_vision_failure=FastVisionFailure(
                        query=asked_alias,
                        error_type=rng.choice(["not_found", "low_confidence"]),
                        confidence=round(rng.uniform(0.05, 0.38), 2),
                    ),
                    ui_tree=alt_nodes,
                    ocr_regions=[OCRRegion(text=actual_label, region=rng.choice(["top-right", "top-bar", "center"]))],
                    tried_queries=[asked_alias],
                    step_budget_remaining=rng.randint(2, 8),
                ),
                output=ReasonerOutput(
                    diagnosis="alternate_name_needed",
                    reasoning_brief=f"'{asked_alias}' appears as '{actual_label}' in the current UI; retry Fast Vision with '{actual_label}'.",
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
        wrong_panel = rng.choice(wrong_panels)
        target_goal = rng.choice(hidden_goals)
        b_proc, b_base_title = rng.choice(_APP_POOL)
        back_label = rng.choice(["Back", "Go Back", "Previous Page"])
        b_dist = _sample_distractors(rng, {target_goal.lower(), wrong_panel.lower(), back_label.lower()}, rng.randint(2, 4))
        b_nodes = [_node(back_label, "Button", bbox=[0.02, 0.04, 0.1, 0.09])]
        b_nodes.append(_node(f"{wrong_panel} Toggle", "CheckBox", rng=rng))
        b_nodes.extend(_node(d, "Button", rng=rng) for d in b_dist)
        rng.shuffle(b_nodes)
        pairs.append(
            ReasonerTrainingPair(
                category="wrong_subtree",
                input=ReasonerInput(
                    goal=rng.choice(_GOAL_VERBS).format(t=target_goal),
                    active_window=ActiveWindowInfo(process_name=b_proc, title=f"{b_base_title} - {wrong_panel}"),
                    fast_vision_failure=FastVisionFailure(
                        query=target_goal,
                        error_type="not_found",
                        confidence=round(rng.uniform(0.01, 0.15), 2),
                    ),
                    ui_tree=b_nodes,
                    ocr_regions=[
                        OCRRegion(text=back_label, region="top-left"),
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
                    step_budget_remaining=rng.randint(2, 7),
                ),
                output=ReasonerOutput(
                    diagnosis="wrong_subtree",
                    reasoning_brief=f"'{wrong_panel}' panel lacks '{target_goal}'; go back via '{back_label}' to check another path.",
                    status="go_back",
                    found=True,
                    next_action=ReasonerNextAction(
                        tool="go_back", target_queries=[back_label, "Back"]
                    ),
                ),
            )
        )

        # 5. Needs drag -> delegate 2-point drag to Fast Vision
        ds = drag_specs[i % len(drag_specs)]
        d_proc, d_title = ds["app"]
        d_extra = _sample_distractors(rng, set(), rng.randint(1, 3))
        d_nodes = [_node(n, "Control", rng=rng) for n in ds["nodes"] + d_extra]
        rng.shuffle(d_nodes)
        pairs.append(
            ReasonerTrainingPair(
                category="needs_drag",
                input=ReasonerInput(
                    goal=ds["goal"],
                    active_window=ActiveWindowInfo(process_name=d_proc, title=d_title),
                    fast_vision_failure=FastVisionFailure(
                        query=ds["goal"],
                        error_type=rng.choice(["no_effect", "not_found"]),
                        confidence=round(rng.uniform(0.15, 0.48), 2),
                    ),
                    ui_tree=d_nodes,
                    ocr_regions=[OCRRegion(text=n, region="center") for n in ds["nodes"][:2]],
                    tried_queries=[ds["goal"]],
                    step_budget_remaining=rng.randint(3, 8),
                ),
                output=ReasonerOutput(
                    diagnosis="needs_drag",
                    reasoning_brief="Dragging needs two screen coordinates; pass both endpoints to Fast Vision.",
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
        im_proc, im_title, im_missing, im_vis, im_tried = impossible_specs[i % len(impossible_specs)]
        im_extra = _sample_distractors(rng, {im_missing.lower()}, rng.randint(1, 3))
        im_nodes = [_node(v, "Button", rng=rng) for v in im_vis + im_extra]
        rng.shuffle(im_nodes)
        pairs.append(
            ReasonerTrainingPair(
                category="impossible",
                input=ReasonerInput(
                    goal=rng.choice(_GOAL_VERBS).format(t=im_missing),
                    active_window=ActiveWindowInfo(process_name=im_proc, title=im_title),
                    fast_vision_failure=FastVisionFailure(
                        query=im_missing,
                        error_type="not_found",
                        confidence=round(rng.uniform(0.0, 0.08), 2),
                        attempts=rng.randint(2, 4),
                    ),
                    ui_tree=im_nodes,
                    ocr_regions=[OCRRegion(text=v, region="top-bar") for v in im_vis[:3]],
                    action_history=[
                        ActionHistoryEntry(
                            step=1,
                            tool="fast_vision_click",
                            detail=rng.choice(["Settings", "More Menu", "View"]),
                            result="checked menus",
                            screen_changed=True,
                        ),
                        ActionHistoryEntry(
                            step=2,
                            tool="scroll",
                            detail="scroll(down)",
                            result="bottom reached",
                            screen_changed=False,
                        ),
                    ],
                    tried_queries=im_tried + [im_vis[0]],
                    step_budget_remaining=rng.randint(0, 1),
                ),
                output=ReasonerOutput(
                    diagnosis="impossible",
                    reasoning_brief=f"'{im_missing}' is absent from {im_title} after checking menus, scrolling, and alternate names.",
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
    """Combine real captured Windows episodes with procedural curriculum pairs."""
    real_pairs = episodes_to_training_pairs(raw_dir)
    synth_pairs = generate_curriculum_pairs(
        count_per_category=curriculum_per_category, seed=seed
    )
    combined = real_pairs + synth_pairs
    rng = random.Random(seed)
    rng.shuffle(combined)
    return combined
