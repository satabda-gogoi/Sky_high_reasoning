"""Fast Windows screen capture, change detection, and optional local OCR regions."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Iterable

import mss
from PIL import Image, ImageChops

from sky_high_reasoning.schemas import OCRRegion

_OCR_ENGINE = None
_OCR_UNAVAILABLE = False


def _get_ocr_engine():
    global _OCR_ENGINE, _OCR_UNAVAILABLE
    if _OCR_UNAVAILABLE:
        return None
    if _OCR_ENGINE is None:
        try:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore

            _OCR_ENGINE = RapidOCR()
        except Exception:
            _OCR_UNAVAILABLE = True
            return None
    return _OCR_ENGINE


def capture_screen(monitor_index: int = 1) -> Image.Image:
    """Capture a full monitor screenshot as an RGB PIL Image."""
    with mss.mss() as sct:
        monitors = sct.monitors
        idx = monitor_index if 0 <= monitor_index < len(monitors) else 1
        shot = sct.grab(monitors[idx])
        return Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")


def capture_region(left: int, top: int, width: int, height: int) -> Image.Image:
    """Capture a specific screen rectangle (e.g., a window) as an RGB PIL Image."""
    bbox = {
        "left": int(left),
        "top": int(top),
        "width": max(1, int(width)),
        "height": max(1, int(height)),
    }
    with mss.mss() as sct:
        shot = sct.grab(bbox)
        return Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")


def image_sha256(image: Image.Image) -> str:
    """Return a fast deterministic hash of a resized PNG representation."""
    thumb = image.resize((160, 90))
    buf = io.BytesIO()
    thumb.save(buf, format="PNG")
    return hashlib.sha256(buf.getvalue()).hexdigest()[:16]


def compute_image_diff_ratio(img_a: Image.Image, img_b: Image.Image) -> float:
    """Measure normalized visual difference in [0.0, 1.0] between two screenshots."""
    size = (320, 180)
    a = img_a.convert("L").resize(size)
    b = img_b.convert("L").resize(size)
    diff = ImageChops.difference(a, b)
    pixels = list(diff.getdata())
    changed = sum(1 for px in pixels if px > 12)
    return changed / max(1, len(pixels))


def save_screenshot(image: Image.Image, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    image.save(out, format="PNG")
    return out


def _classify_region(cx: float, cy: float) -> str:
    if cy < 0.14:
        if cx < 0.25:
            return "top-left"
        if cx > 0.75:
            return "top-right"
        return "top-bar"
    if cy > 0.88:
        return "bottom-bar"
    if cx < 0.25:
        return "left-sidebar"
    if cx > 0.75:
        return "right-panel"
    return "center"


def extract_ocr_regions(
    image: Image.Image,
    max_items: int = 45,
) -> list[OCRRegion]:
    """Run optional local RapidOCR to label visible text with coarse regions."""
    engine = _get_ocr_engine()
    if engine is None:
        return []
    try:
        import numpy as np  # type: ignore

        arr = np.array(image)
        result, _ = engine(arr)
    except Exception:
        return []

    if not result:
        return []

    w, h = image.size
    regions: list[OCRRegion] = []
    for item in result[:max_items]:
        box, text, conf = item
        clean_text = str(text).strip()
        if not clean_text or float(conf) < 0.45:
            continue
        xs: Iterable[float] = (pt[0] for pt in box)
        ys: Iterable[float] = (pt[1] for pt in box)
        x_list = list(xs)
        y_list = list(ys)
        x1, x2 = min(x_list) / max(1, w), max(x_list) / max(1, w)
        y1, y2 = min(y_list) / max(1, h), max(y_list) / max(1, h)
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        regions.append(
            OCRRegion(
                text=clean_text[:80],
                region=_classify_region(cx, cy),
                bbox_norm=[round(x1, 3), round(y1, 3), round(x2, 3), round(y2, 3)],
            )
        )
    return regions
