"""Desktop execution tools: Clicker, Scroller, Dragger, and Hotkey/Typer."""

from __future__ import annotations

import time
from typing import Sequence


class ActionExecutor:
    """Executes mouse/keyboard actions on Windows with optional dry-run mode."""

    def __init__(self, dry_run: bool = False, settle_seconds: float = 0.3) -> None:
        self.dry_run = dry_run
        self.settle_seconds = settle_seconds
        self.recorded_calls: list[dict] = []

    def click(self, x: int, y: int) -> None:
        self.recorded_calls.append({"tool": "click", "x": x, "y": y})
        if self.dry_run:
            return
        import pyautogui  # type: ignore

        pyautogui.moveTo(x, y, duration=0.12)
        pyautogui.click(x, y)
        time.sleep(self.settle_seconds)

    def drag(self, x1: int, y1: int, x2: int, y2: int) -> None:
        self.recorded_calls.append(
            {"tool": "drag", "x1": x1, "y1": y1, "x2": x2, "y2": y2}
        )
        if self.dry_run:
            return
        import pyautogui  # type: ignore

        pyautogui.moveTo(x1, y1, duration=0.1)
        pyautogui.dragTo(x2, y2, duration=0.25, button="left")
        time.sleep(self.settle_seconds)

    def scroll(self, direction: str, amount: int = 4) -> None:
        self.recorded_calls.append(
            {"tool": "scroll", "direction": direction, "amount": amount}
        )
        if self.dry_run:
            return
        import pyautogui  # type: ignore

        delta = amount * 120 if direction == "up" else -amount * 120
        if direction in ("left", "right"):
            pyautogui.hscroll(amount * 120 if direction == "right" else -amount * 120)
        else:
            pyautogui.scroll(delta)
        time.sleep(self.settle_seconds)

    def hotkey(self, keys: Sequence[str]) -> None:
        self.recorded_calls.append({"tool": "hotkey", "keys": list(keys)})
        if self.dry_run:
            return
        import pyautogui  # type: ignore

        pyautogui.hotkey(*keys)
        time.sleep(self.settle_seconds)

    def type_text(self, text: str) -> None:
        self.recorded_calls.append({"tool": "type", "text": text})
        if self.dry_run:
            return
        import pyautogui  # type: ignore

        pyautogui.write(text, interval=0.02)
        time.sleep(self.settle_seconds)
