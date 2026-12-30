"""Windows UI Automation (UIA) inspector and token-budget tree pruner."""

from __future__ import annotations

import ctypes
from typing import Iterable

from sky_high_reasoning.schemas import ActiveWindowInfo, UIElementNode

INTERACTIVE_CONTROL_TYPES = frozenset(
    {
        "Button",
        "MenuItem",
        "MenuBar",
        "Menu",
        "TabItem",
        "Tab",
        "TreeItem",
        "CheckBox",
        "RadioButton",
        "ComboBox",
        "Hyperlink",
        "Edit",
        "ListItem",
        "Slider",
        "ScrollBar",
        "SplitButton",
        "ToggleButton",
    }
)


def prune_ui_nodes(
    nodes: Iterable[UIElementNode],
    max_nodes: int = 90,
    include_offscreen: bool = True,
) -> list[UIElementNode]:
    """Filter and prioritize UIA nodes to fit compactly into SLM context."""
    kept: list[UIElementNode] = []
    seen: set[tuple[str, str, tuple[float, ...]]] = set()

    for node in nodes:
        if not include_offscreen and node.is_offscreen:
            continue

        clean_name = node.name.strip()
        is_interactive = node.control_type in INTERACTIVE_CONTROL_TYPES
        if not clean_name and not is_interactive and not node.is_expandable:
            continue
        if node.control_type in {"Pane", "Group", "Custom", "Window"} and not clean_name:
            continue

        sig = (clean_name.lower(), node.control_type, tuple(node.bbox_norm))
        if sig in seen:
            continue
        seen.add(sig)

        kept.append(
            node.model_copy(
                update={"name": clean_name[:80], "automation_id": node.automation_id[:48]}
            )
        )

    # Prioritize visible interactive controls first, then expandable/offscreen hints
    def _priority(n: UIElementNode) -> tuple[int, int, int]:
        interactive_rank = 0 if n.control_type in INTERACTIVE_CONTROL_TYPES else 1
        offscreen_rank = 1 if n.is_offscreen else 0
        return (interactive_rank, offscreen_rank, n.depth)

    kept.sort(key=_priority)
    return kept[:max_nodes]


def _normalize_bbox(rect, win_left: int, win_top: int, win_w: int, win_h: int) -> list[float]:
    if rect is None or win_w <= 0 or win_h <= 0:
        return [0.0, 0.0, 0.0, 0.0]
    x1 = max(0.0, min(1.0, (rect.left - win_left) / win_w))
    y1 = max(0.0, min(1.0, (rect.top - win_top) / win_h))
    x2 = max(0.0, min(1.0, (rect.right - win_left) / win_w))
    y2 = max(0.0, min(1.0, (rect.bottom - win_top) / win_h))
    return [round(x1, 3), round(y1, 3), round(x2, 3), round(y2, 3)]


def inspect_window_by_hwnd(
    hwnd: int,
    max_depth: int = 5,
    max_nodes: int = 90,
    include_offscreen: bool = True,
) -> tuple[ActiveWindowInfo, list[UIElementNode]]:
    """Inspect a specific Windows HWND via UIAutomation."""
    try:
        import uiautomation as auto  # type: ignore
    except Exception:
        return ActiveWindowInfo(title="unavailable"), []

    try:
        root = auto.ControlFromHandle(hwnd)
        if root is None:
            return ActiveWindowInfo(), []
        rect = root.BoundingRectangle
        win_left = int(getattr(rect, "left", 0))
        win_top = int(getattr(rect, "top", 0))
        win_w = max(1, int(getattr(rect, "right", 1920)) - win_left)
        win_h = max(1, int(getattr(rect, "bottom", 1080)) - win_top)
        info = ActiveWindowInfo(
            process_name=str(getattr(root, "ProcessId", "")),
            title=str(getattr(root, "Name", "") or "")[:120],
            width=win_w,
            height=win_h,
        )

        raw_nodes: list[UIElementNode] = []
        queue: list[tuple[object, int]] = [(root, 0)]
        visited = 0
        raw_cap = max_nodes * 4

        while queue and visited < raw_cap:
            ctrl, depth = queue.pop(0)
            visited += 1
            try:
                children = ctrl.GetChildren()
            except Exception:
                children = []

            if depth > 0:
                try:
                    ctype = str(ctrl.ControlTypeName or "Control").replace("Control", "")
                    name = str(ctrl.Name or "").strip()
                    auto_id = str(getattr(ctrl, "AutomationId", "") or "").strip()
                    is_enabled = bool(getattr(ctrl, "IsEnabled", True))
                    is_offscreen = bool(getattr(ctrl, "IsOffscreen", False))
                    crect = getattr(ctrl, "BoundingRectangle", None)

                    is_expandable = False
                    is_expanded = False
                    try:
                        ep = ctrl.GetExpandCollapsePattern()
                        if ep is not None:
                            is_expandable = True
                            is_expanded = int(ep.ExpandCollapseState) in (1, 2)
                    except Exception:
                        pass

                    raw_nodes.append(
                        UIElementNode(
                            name=name,
                            control_type=ctype or "Control",
                            automation_id=auto_id,
                            is_enabled=is_enabled,
                            is_offscreen=is_offscreen,
                            is_expandable=is_expandable,
                            is_expanded=is_expanded,
                            has_children=len(children) > 0,
                            bbox_norm=_normalize_bbox(
                                crect, win_left, win_top, win_w, win_h
                            ),
                            depth=depth,
                        )
                    )
                except Exception:
                    pass

            if depth < max_depth:
                for child in children:
                    queue.append((child, depth + 1))

        return info, prune_ui_nodes(
            raw_nodes, max_nodes=max_nodes, include_offscreen=include_offscreen
        )
    except Exception:
        return ActiveWindowInfo(), []


def inspect_active_window_ui(
    max_depth: int = 5,
    max_nodes: int = 90,
    include_offscreen: bool = True,
) -> tuple[ActiveWindowInfo, list[UIElementNode]]:
    """Inspect the current foreground Windows application via UIA."""
    try:
        hwnd = ctypes.windll.user32.GetForegroundWindow()
    except Exception:
        return ActiveWindowInfo(), []
    if not hwnd:
        return ActiveWindowInfo(), []
    return inspect_window_by_hwnd(
        hwnd,
        max_depth=max_depth,
        max_nodes=max_nodes,
        include_offscreen=include_offscreen,
    )
