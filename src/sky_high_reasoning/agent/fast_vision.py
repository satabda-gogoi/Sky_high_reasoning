"""Fast Vision interface and 2-point drag helper."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

from PIL import Image

from sky_high_reasoning.schemas import FailureErrorType, UIElementNode


@dataclass
class FastVisionResult:
    found: bool
    x: int = 0
    y: int = 0
    confidence: float = 0.0
    error_type: FailureErrorType = "not_found"
    matched_label: str = ""


class FastVisionClient(Protocol):
    def locate(self, image: Image.Image, query: str) -> FastVisionResult: ...


def locate_drag_points(
    fast_vision: FastVisionClient,
    image: Image.Image,
    from_query: str,
    to_query: str,
) -> tuple[FastVisionResult, FastVisionResult]:
    """Run Fast Vision TWICE to obtain start (x1, y1) and end (x2, y2) points for dragging."""
    start = fast_vision.locate(image, from_query)
    end = fast_vision.locate(image, to_query)
    return start, end


class UIAFallbackFastVisionMock:
    """Fast Vision test adapter that resolves exact visible widget labels on screen."""

    def __init__(
        self,
        nodes_provider: Callable[[], list[UIElementNode]],
        window_origin: Callable[[], tuple[int, int, int, int]] | None = None,
    ) -> None:
        self._nodes_provider = nodes_provider
        self._window_origin = window_origin or (lambda: (0, 0, 1920, 1080))

    def locate(self, image: Image.Image, query: str) -> FastVisionResult:
        q = query.strip().lower()
        win_x, win_y, win_w, win_h = self._window_origin()
        nodes = self._nodes_provider()

        # Exact match on visible, enabled nodes only (Fast Vision cannot see hidden items)
        for node in nodes:
            if node.is_offscreen or not node.name:
                continue
            if node.name.strip().lower() == q:
                x1, y1, x2, y2 = node.bbox_norm
                cx = int(win_x + ((x1 + x2) / 2.0) * win_w)
                cy = int(win_y + ((y1 + y2) / 2.0) * win_h)
                return FastVisionResult(
                    found=True,
                    x=cx,
                    y=cy,
                    confidence=0.95,
                    matched_label=node.name,
                )

        return FastVisionResult(
            found=False,
            confidence=0.1,
            error_type="not_found",
        )
