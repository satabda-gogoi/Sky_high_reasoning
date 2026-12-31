"""Automated Windows UIA snapshot & HiddenUITestApp multi-step trajectory harvester."""

from __future__ import annotations

import argparse
import ctypes
import json
import time
import tkinter as tk
import uuid
from datetime import datetime, timezone
from pathlib import Path

from sky_high_reasoning.capture.screen_capture import (
    capture_region,
    compute_image_diff_ratio,
    extract_ocr_regions,
    image_sha256,
    save_screenshot,
)
from sky_high_reasoning.capture.uia_inspector import inspect_window_by_hwnd
from sky_high_reasoning.schemas import ActiveWindowInfo, CaptureStepRecord

SAFE_DEFAULT_WINDOWS = ("settings", "file explorer", "notepad", "calculator", "terminal")


def _enum_visible_windows() -> list[tuple[int, str]]:
    user32 = ctypes.windll.user32
    results: list[tuple[int, str]] = []
    EnumWindowsProc = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)

    def _cb(hwnd, _lparam) -> bool:
        if not user32.IsWindowVisible(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        title = buf.value.strip()
        if title:
            results.append((int(hwnd), title))
        return True

    user32.EnumWindows(EnumWindowsProc(_cb), 0)
    return results


def harvest_open_windows(
    output_root: str | Path = "data/raw",
    title_filters: tuple[str, ...] = SAFE_DEFAULT_WINDOWS,
    enable_ocr: bool = False,
    max_windows: int = 5,
) -> list[Path]:
    """Capture non-intrusive UIA + screenshot snapshots from allowlisted open Windows apps."""
    out_dirs: list[Path] = []
    root = Path(output_root)
    captured = 0

    for hwnd, title in _enum_visible_windows():
        if captured >= max_windows:
            break
        low = title.lower()
        if title_filters and not any(f in low for f in title_filters):
            continue

        rect = ctypes.wintypes.RECT()
        if not ctypes.windll.user32.GetWindowRect(hwnd, ctypes.byref(rect)):
            continue
        w = rect.right - rect.left
        h = rect.bottom - rect.top
        if w < 200 or h < 150:
            continue

        win_info, ui_tree = inspect_window_by_hwnd(hwnd, max_depth=5, max_nodes=90)
        if not ui_tree:
            continue

        img = capture_region(rect.left, rect.top, w, h)
        ep_id = f"win_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:5]}"
        ep_dir = root / ep_id
        ep_dir.mkdir(parents=True, exist_ok=True)
        shot_path = save_screenshot(img, ep_dir / "step_001.png")
        ocr = extract_ocr_regions(img) if enable_ocr else []

        rec = CaptureStepRecord(
            episode_id=ep_id,
            step_index=1,
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            screenshot_path=str(shot_path),
            screenshot_hash=image_sha256(img),
            active_window=win_info,
            ui_tree=ui_tree,
            ocr_regions=ocr,
            user_action_type="snapshot",
            screen_changed_after=False,
        )
        (ep_dir / "episode.jsonl").write_text(rec.model_dump_json() + "\n", encoding="utf-8")
        out_dirs.append(ep_dir)
        captured += 1
    return out_dirs


def harvest_sandbox_episodes(
    output_root: str | Path = "data/raw",
    enable_ocr: bool = False,
) -> list[Path]:
    """Drive HiddenUITestApp through real hidden-UI scenarios to capture ground-truth trajectories."""
    from sky_high_reasoning.test_gui.app import HiddenUITestApp

    scenarios = [
        ("Open Diagnostics Export", [("click", "More Menu"), ("click", "Diagnostics Export")]),
        ("Enable Turbo Cache", [("click", "Settings"), ("click", "Advanced"), ("click", "Enable Turbo Cache")]),
        (
            "Find Enable Turbo Cache after wrong tab",
            [
                ("click", "Settings"),
                ("click", "Network"),
                ("click", "Back"),
                ("click", "Settings"),
                ("click", "Advanced"),
                ("click", "Enable Turbo Cache"),
            ],
        ),
        ("Find Secret Reset Token", [("click", "Settings"), ("scroll", "down"), ("click", "Secret Reset Token")]),
    ]

    root = Path(output_root)
    saved_dirs: list[Path] = []
    tk_root = tk.Tk()
    app = HiddenUITestApp(tk_root)
    tk_root.update()

    try:
        for goal, steps in scenarios:
            app._reset_sandbox()
            tk_root.update()
            ep_id = f"sandbox_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:5]}"
            ep_dir = root / ep_id
            ep_dir.mkdir(parents=True, exist_ok=True)
            records: list[CaptureStepRecord] = []

            for idx, (act_type, target) in enumerate(steps, start=1):
                tk_root.update()
                rx, ry, rw, rh = app._get_window_rect()
                nodes = app._snapshot_ui_nodes()
                pre_img = capture_region(rx, ry, rw, rh)
                shot_path = save_screenshot(pre_img, ep_dir / f"step_{idx:03d}.png")
                ocr = extract_ocr_regions(pre_img) if enable_ocr else []

                if act_type == "click":
                    for widget, wname, _ctype, _exp in list(app._tracked_widgets):
                        if wname == target and hasattr(widget, "invoke"):
                            widget.invoke()
                            break
                elif act_type == "scroll" and hasattr(app, "scroll_canvas"):
                    app.scroll_canvas.yview_moveto(1.0)

                tk_root.update()
                time.sleep(0.05)
                post_img = capture_region(rx, ry, rw, rh)
                changed = compute_image_diff_ratio(pre_img, post_img) > 0.005

                records.append(
                    CaptureStepRecord(
                        episode_id=ep_id,
                        step_index=idx,
                        timestamp_utc=datetime.now(timezone.utc).isoformat(),
                        screenshot_path=str(shot_path),
                        screenshot_hash=image_sha256(pre_img),
                        active_window=ActiveWindowInfo(
                            process_name="sky_test_gui.exe",
                            title=f"Sky_high_reasoning Sandbox ({app.current_page})",
                            width=rw,
                            height=rh,
                        ),
                        ui_tree=nodes,
                        ocr_regions=ocr,
                        user_action_type=f"scroll_{target}" if act_type == "scroll" else "click_left",
                        clicked_element_name="" if act_type == "scroll" else target,
                        screen_changed_after=changed,
                    )
                )

            (ep_dir / "episode.jsonl").write_text(
                "\n".join(r.model_dump_json() for r in records) + "\n",
                encoding="utf-8",
            )
            (ep_dir / "meta.json").write_text(
                json.dumps({"episode_id": ep_id, "goal": goal, "steps": len(records)}) + "\n",
                encoding="utf-8",
            )
            saved_dirs.append(ep_dir)
    finally:
        tk_root.destroy()

    return saved_dirs


def main() -> None:
    parser = argparse.ArgumentParser(description="Harvest Windows & Sandbox episodes into data/raw")
    parser.add_argument("--mode", choices=["sandbox", "windows", "both"], default="sandbox")
    parser.add_argument("--out", default="data/raw")
    parser.add_argument("--ocr", action="store_true")
    args = parser.parse_args()

    if args.mode in ("sandbox", "both"):
        dirs = harvest_sandbox_episodes(args.out, enable_ocr=args.ocr)
        print(f"Harvested {len(dirs)} sandbox episodes to {args.out}")
    if args.mode in ("windows", "both"):
        wdirs = harvest_open_windows(args.out, enable_ocr=args.ocr)
        print(f"Harvested {len(wdirs)} Windows app snapshots to {args.out}")


if __name__ == "__main__":
    main()
