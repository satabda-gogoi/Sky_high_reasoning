"""Windows screen capture, UI Automation inspection, and trajectory recording."""

from .screen_capture import (
    capture_region,
    capture_screen,
    compute_image_diff_ratio,
    extract_ocr_regions,
    image_sha256,
)
from .uia_inspector import inspect_active_window_ui, prune_ui_nodes
from .windows_harvester import harvest_open_windows, harvest_sandbox_episodes

__all__ = [
    "capture_region",
    "capture_screen",
    "compute_image_diff_ratio",
    "extract_ocr_regions",
    "harvest_open_windows",
    "harvest_sandbox_episodes",
    "image_sha256",
    "inspect_active_window_ui",
    "prune_ui_nodes",
]
