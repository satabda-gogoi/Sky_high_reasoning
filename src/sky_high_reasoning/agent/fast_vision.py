"""Fast Vision interface and 2-point drag helper."""

from __future__ import annotations

import base64
import io
import json
import urllib.request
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


class HTTPFastVisionClient:
    """Adapter for an external Fast Vision HTTP service returning screen coordinates."""

    def __init__(
        self,
        endpoint_url: str,
        confidence_threshold: float = 0.55,
        timeout_seconds: float = 5.0,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.endpoint_url = endpoint_url
        self.confidence_threshold = confidence_threshold
        self.timeout_seconds = timeout_seconds
        self.headers = headers or {}

    def locate(self, image: Image.Image, query: str) -> FastVisionResult:
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        payload = {
            "query": query,
            "image_base64": b64,
            "width": image.width,
            "height": image.height,
        }
        req_headers = {"Content-Type": "application/json", **self.headers}
        req = urllib.request.Request(
            self.endpoint_url,
            data=json.dumps(payload).encode("utf-8"),
            headers=req_headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception:
            return FastVisionResult(found=False, confidence=0.0, error_type="not_found")

        found = bool(data.get("found", False))
        conf = float(data.get("confidence", 0.0))
        if not found:
            return FastVisionResult(found=False, confidence=conf, error_type="not_found")
        if conf < self.confidence_threshold:
            return FastVisionResult(found=False, confidence=conf, error_type="low_confidence")

        if "x_norm" in data and "y_norm" in data:
            x = int(float(data["x_norm"]) * image.width)
            y = int(float(data["y_norm"]) * image.height)
        else:
            x = int(data.get("x", 0))
            y = int(data.get("y", 0))

        return FastVisionResult(
            found=True,
            x=x,
            y=y,
            confidence=conf,
            matched_label=str(data.get("matched_label", query)),
        )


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
