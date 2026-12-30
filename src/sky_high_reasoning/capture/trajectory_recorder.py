"""Windows PC trajectory & per-change snapshot recorder for Reasoner dataset creation."""

from __future__ import annotations

import argparse
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

from sky_high_reasoning.capture.screen_capture import (
    capture_region,
    capture_screen,
    compute_image_diff_ratio,
    extract_ocr_regions,
    image_sha256,
    save_screenshot,
)
from sky_high_reasoning.capture.uia_inspector import (
    inspect_active_window_ui,
    inspect_window_by_hwnd,
)
from sky_high_reasoning.schemas import (
    ActiveWindowInfo,
    CaptureStepRecord,
    OCRRegion,
    UIElementNode,
)


def capture_state_snapshot(
    output_dir: str | Path,
    episode_id: str,
    step_index: int,
    window_rect: tuple[int, int, int, int] | None = None,
    hwnd: int | None = None,
    enable_ocr: bool = True,
    max_depth: int = 5,
    max_nodes: int = 90,
) -> tuple[Image.Image, CaptureStepRecord]:
    """Capture a synchronized screenshot + UIA tree + OCR snapshot for a step."""
    if window_rect is not None:
        left, top, width, height = window_rect
        img = capture_region(left, top, width, height)
    else:
        img = capture_screen(1)

    if hwnd is not None:
        win_info, ui_tree = inspect_window_by_hwnd(
            hwnd, max_depth=max_depth, max_nodes=max_nodes
        )
    else:
        win_info, ui_tree = inspect_active_window_ui(
            max_depth=max_depth, max_nodes=max_nodes
        )

    if win_info.width <= 1 or win_info.height <= 1:
        win_info = ActiveWindowInfo(
            process_name=win_info.process_name,
            title=win_info.title,
            width=img.width,
            height=img.height,
        )

    ocr_regions: list[OCRRegion] = extract_ocr_regions(img) if enable_ocr else []
    shot_path = Path(output_dir) / episode_id / f"step_{step_index:03d}.png"
    save_screenshot(img, shot_path)

    record = CaptureStepRecord(
        episode_id=episode_id,
        step_index=step_index,
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        screenshot_path=str(shot_path),
        screenshot_hash=image_sha256(img),
        active_window=win_info,
        ui_tree=ui_tree,
        ocr_regions=ocr_regions,
    )
    return img, record


def _find_clicked_node(
    ui_tree: list[UIElementNode], x_norm: float, y_norm: float
) -> UIElementNode | None:
    best: UIElementNode | None = None
    best_area = 2.0
    for node in ui_tree:
        if len(node.bbox_norm) != 4:
            continue
        x1, y1, x2, y2 = node.bbox_norm
        if x1 <= x_norm <= x2 and y1 <= y_norm <= y2:
            area = max(1e-6, (x2 - x1) * (y2 - y1))
            if area < best_area:
                best = node
                best_area = area
    return best


class LiveTrajectoryRecorder:
    """Hooks mouse clicks/scrolls on Windows to build multi-step UI episodes."""

    def __init__(
        self,
        goal: str,
        output_root: str | Path = "data/raw",
        enable_ocr: bool = False,
        max_steps: int = 30,
    ) -> None:
        self.goal = goal
        self.output_root = Path(output_root)
        self.enable_ocr = enable_ocr
        self.max_steps = max_steps
        self.episode_id = f"ep_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        self.episode_dir = self.output_root / self.episode_id
        self.episode_dir.mkdir(parents=True, exist_ok=True)
        self._step_index = 0
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._records: list[CaptureStepRecord] = []

    def record_step(self, action_type: str, x: int, y: int) -> None:
        with self._lock:
            if self._stop_event.is_set() or self._step_index >= self.max_steps:
                self._stop_event.set()
                return
            self._step_index += 1
            idx = self._step_index

        pre_img, rec = capture_state_snapshot(
            output_dir=self.output_root,
            episode_id=self.episode_id,
            step_index=idx,
            enable_ocr=self.enable_ocr,
        )
        x_norm = round(x / max(1, pre_img.width), 4)
        y_norm = round(y / max(1, pre_img.height), 4)
        hit = _find_clicked_node(rec.ui_tree, x_norm, y_norm)

        time.sleep(0.35)
        post_img = capture_screen(1)
        diff_ratio = compute_image_diff_ratio(pre_img, post_img)

        updated = rec.model_copy(
            update={
                "user_action_type": action_type,
                "clicked_element_name": hit.name if hit else "",
                "clicked_control_type": hit.control_type if hit else "",
                "clicked_point_norm": [x_norm, y_norm],
                "screen_changed_after": diff_ratio > 0.015,
            }
        )
        self._records.append(updated)
        jsonl_path = self.episode_dir / "episode.jsonl"
        with jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(updated.model_dump_json() + "\n")
        print(
            f"[step {idx}] {action_type} at ({x_norm}, {y_norm}) "
            f"target='{updated.clicked_element_name}' changed={updated.screen_changed_after}"
        )

    def run(self) -> Path:
        from pynput import keyboard, mouse

        print(f"Recording episode {self.episode_id} for goal: '{self.goal}'")
        print("Perform actions on Windows. Press ESC to stop recording.")

        def on_click(x: int, y: int, button, pressed: bool) -> None:
            if pressed and not self._stop_event.is_set():
                self.record_step(f"click_{button.name}", x, y)

        def on_scroll(x: int, y: int, dx: int, dy: int) -> None:
            if not self._stop_event.is_set():
                direction = "scroll_up" if dy > 0 else "scroll_down"
                self.record_step(direction, x, y)

        def on_key_press(key) -> None:
            if key == keyboard.Key.esc:
                self._stop_event.set()

        m_listener = mouse.Listener(on_click=on_click, on_scroll=on_scroll)
        k_listener = keyboard.Listener(on_press=on_key_press)
        m_listener.start()
        k_listener.start()

        while not self._stop_event.is_set():
            time.sleep(0.1)

        m_listener.stop()
        k_listener.stop()
        meta_path = self.episode_dir / "meta.json"
        meta_path.write_text(
            f'{{"episode_id": "{self.episode_id}", "goal": "{self.goal}", "steps": {len(self._records)}}}\n',
            encoding="utf-8",
        )
        print(f"Saved {len(self._records)} steps to {self.episode_dir}")
        return self.episode_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Record Windows UI trajectory for Sky_high_reasoning")
    parser.add_argument("--goal", required=True, help="Task goal being demonstrated")
    parser.add_argument("--out", default="data/raw", help="Output directory for raw episodes")
    parser.add_argument("--ocr", action="store_true", help="Enable RapidOCR during capture")
    parser.add_argument("--max-steps", type=int, default=30)
    args = parser.parse_args()
    recorder = LiveTrajectoryRecorder(
        goal=args.goal,
        output_root=args.out,
        enable_ocr=args.ocr,
        max_steps=args.max_steps,
    )
    recorder.run()


if __name__ == "__main__":
    main()
