"""Capture multimodal laptop screenshots (Windows apps, Sandbox, & isolated icon-UI HTML) for VLM training."""

from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes
import json
import shutil
import subprocess
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

from sky_high_reasoning.capture.screen_capture import capture_region, extract_ocr_regions
from sky_high_reasoning.capture.uia_inspector import inspect_window_by_hwnd
from sky_high_reasoning.capture.windows_harvester import (
    harvest_open_windows,
    harvest_sandbox_episodes,
)
from sky_high_reasoning.schemas import ActiveWindowInfo, CaptureStepRecord, UIElementNode

_HTML_ICON_HIDDEN_UI = """<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>SkyHigh VLM Icon & Hidden Menu Studio</title>
<style>
  body { margin:0; font-family: Segoe UI, sans-serif; background:#181b22; color:#eef2f7; }
  .topbar { display:flex; align-items:center; justify-content:space-between; padding:12px 18px; background:#232834; border-bottom:1px solid #353c4d; }
  .icon-btn { background:#2f3646; color:#fff; border:1px solid #485269; border-radius:6px; padding:8px 12px; font-size:16px; cursor:pointer; }
  .row { display:flex; gap:10px; align-items:center; }
  .layout { display:flex; height:560px; }
  .sidebar { width:220px; background:#1e232d; padding:14px; border-right:1px solid #303746; }
  .main { flex:1; padding:20px; overflow-y:auto; }
  .card { background:#242a37; border:1px solid #353d4f; border-radius:8px; padding:14px; margin-bottom:12px; }
  .hidden { display:none; }
  .btn { background:#3b82f6; color:#fff; border:none; border-radius:6px; padding:8px 14px; cursor:pointer; margin:4px 4px 4px 0; }
  .btn.alt { background:#374151; }
  .drawer { position:absolute; top:56px; right:18px; width:240px; background:#262c3a; border:1px solid #4b556b; border-radius:8px; padding:10px; box-shadow:0 8px 24px rgba(0,0,0,0.45); }
</style>
</head>
<body>
  <div class="topbar">
    <div class="row">
      <button id="btn-hamburger" class="icon-btn" aria-label="Navigation Menu" title="Menu">&#9776;</button>
      <strong>CloudWorkspace Desktop</strong>
    </div>
    <div class="row">
      <button id="btn-gear" class="icon-btn" aria-label="Gear Icon Settings" title="Settings">&#9881;</button>
      <button id="btn-dots" class="icon-btn" aria-label="More Options Overflow" title="More">&#8943;</button>
    </div>
  </div>
  <div id="overflow-drawer" class="drawer hidden">
    <button class="btn alt" style="width:100%" onclick="document.getElementById('status').innerText='Exported Diagnostics'">Diagnostics Export</button>
    <button class="btn alt" style="width:100%" onclick="showPage('settings')">Preferences</button>
  </div>
  <div class="layout">
    <div id="left-nav" class="sidebar">
      <button class="btn alt" style="width:100%" onclick="showPage('home')">Dashboard</button>
      <button class="btn alt" style="width:100%" onclick="showPage('network')">Network</button>
      <button class="btn alt" style="width:100%" onclick="showPage('advanced')">Advanced</button>
      <button class="btn alt" style="width:100%" onclick="showPage('scroll')">Long List</button>
    </div>
    <div class="main">
      <div id="page-home" class="card">
        <h3>Home Overview</h3>
        <p id="status">Ready</p>
        <button class="btn">Sync Workspace</button>
        <button class="btn alt">Recent Files</button>
      </div>
      <div id="page-settings" class="card hidden">
        <button class="btn alt" onclick="showPage('home')">Back</button>
        <h3>Settings</h3>
        <button class="btn" onclick="showPage('advanced')">Developer Options</button>
        <button class="btn alt">Dark Mode</button>
      </div>
      <div id="page-network" class="card hidden">
        <button class="btn alt" onclick="showPage('home')">Back</button>
        <h3>Network Panel</h3>
        <button class="btn alt">Proxy Toggle</button>
      </div>
      <div id="page-advanced" class="card hidden">
        <button class="btn alt" onclick="showPage('home')">Back</button>
        <h3>Advanced Controls</h3>
        <button class="btn">Enable Turbo Cache</button>
        <button class="btn alt">Clear Cache</button>
      </div>
      <div id="page-scroll" class="card hidden">
        <button class="btn alt" onclick="showPage('home')">Back</button>
        <h3>Scrollable Flags</h3>
        <div style="height:180px;overflow-y:auto;border:1px solid #3c4458;padding:8px;">
          <p>Flag 1</p><p>Flag 2</p><p>Flag 3</p><p>Flag 4</p><p>Flag 5</p><p>Flag 6</p>
          <button class="btn">Secret Reset Token</button>
        </div>
      </div>
    </div>
  </div>
<script>
  function showPage(name) {
    ['home','settings','network','advanced','scroll'].forEach(p => {
      document.getElementById('page-' + p).classList.add('hidden');
    });
    document.getElementById('page-' + name).classList.remove('hidden');
    document.getElementById('overflow-drawer').classList.add('hidden');
  }
  document.getElementById('btn-gear').onclick = () => showPage('settings');
  document.getElementById('btn-dots').onclick = () => document.getElementById('overflow-drawer').classList.toggle('hidden');
  document.getElementById('btn-hamburger').onclick = () => document.getElementById('left-nav').classList.toggle('hidden');
  const params = new URLSearchParams(location.search);
  const view = params.get('view');
  if (view === 'overflow') document.getElementById('overflow-drawer').classList.remove('hidden');
  else if (view) showPage(view);
</script>
</body>
</html>
"""


def _save_webp_resized(image: Image.Image, path: Path, max_edge: int = 960, quality: int = 75) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    rgb = image.convert("RGB")
    if max(rgb.size) > max_edge:
        rgb = rgb.copy()
        rgb.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
    rgb.save(path, format="WEBP", quality=quality)
    return path


def _find_browser_exe() -> Path | None:
    candidates = [
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def _find_hwnd_by_title(substr: str, timeout_sec: float = 8.0) -> int | None:
    user32 = ctypes.windll.user32
    EnumWindowsProc = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
    deadline = time.time() + timeout_sec
    sub_low = substr.lower()

    while time.time() < deadline:
        found: list[int] = []

        def _cb(hwnd, _lparam) -> bool:
            if not user32.IsWindowVisible(hwnd):
                return True
            ln = user32.GetWindowTextLengthW(hwnd)
            if ln <= 0:
                return True
            buf = ctypes.create_unicode_buffer(ln + 1)
            user32.GetWindowTextW(hwnd, buf, ln + 1)
            if sub_low in buf.value.lower():
                found.append(int(hwnd))
            return True

        user32.EnumWindows(EnumWindowsProc(_cb), 0)
        if found:
            return found[0]
        time.sleep(0.25)
    return None


def _close_hwnd(hwnd: int) -> None:
    ctypes.windll.user32.PostMessageW(hwnd, 0x0010, 0, 0)  # WM_CLOSE


def harvest_browser_icon_sandbox(
    output_root: str | Path = "data/raw",
    enable_ocr: bool = False,
) -> list[Path]:
    """Capture real Edge/Chrome screenshots of unlabeled icon buttons, drawers, and sub-pages."""
    browser = _find_browser_exe()
    if browser is None:
        return []

    root = Path(output_root)
    saved: list[Path] = []

    with tempfile.TemporaryDirectory(
        prefix="sky_high_vlm_browser_", ignore_cleanup_errors=True
    ) as tmp:
        tmp_dir = Path(tmp)
        html_path = tmp_dir / "icon_studio.html"
        html_path.write_text(_HTML_ICON_HIDDEN_UI, encoding="utf-8")

        views = [
            ("home", "Open Diagnostics Export via icon menu", "More Options Overflow"),
            ("overflow", "Click Diagnostics Export", "Diagnostics Export"),
            ("network", "Find Developer Options after wrong tab", "Back"),
            ("settings", "Open Developer Options", "Developer Options"),
            ("scroll", "Find Secret Reset Token below fold", "scroll_down"),
        ]

        for view_name, goal, action_label in views:
            profile_dir = tmp_dir / f"profile_{view_name}"
            url = f"{html_path.as_uri()}?view={view_name}"
            proc = subprocess.Popen(
                [
                    str(browser),
                    f"--user-data-dir={profile_dir}",
                    f"--app={url}",
                    "--no-first-run",
                    "--no-default-browser-check",
                    "--window-size=1100,720",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            hwnd = None
            try:
                hwnd = _find_hwnd_by_title("SkyHigh VLM Icon", timeout_sec=8.0)
                if hwnd is None:
                    continue
                time.sleep(0.9)
                rect = ctypes.wintypes.RECT()
                if not ctypes.windll.user32.GetWindowRect(hwnd, ctypes.byref(rect)):
                    continue
                w, h = rect.right - rect.left, rect.bottom - rect.top
                if w < 300 or h < 250:
                    continue

                win_info, ui_tree = inspect_window_by_hwnd(hwnd, max_depth=6, max_nodes=90)
                img = capture_region(rect.left, rect.top, w, h)
                ep_id = f"browser_{view_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:4]}"
                ep_dir = root / ep_id
                ep_dir.mkdir(parents=True, exist_ok=True)
                webp_path = _save_webp_resized(img, ep_dir / "step_001.webp")
                ocr = extract_ocr_regions(img) if enable_ocr else []

                rec = CaptureStepRecord(
                    episode_id=ep_id,
                    step_index=1,
                    timestamp_utc=datetime.now(timezone.utc).isoformat(),
                    screenshot_path=str(webp_path),
                    screenshot_hash=view_name,
                    active_window=ActiveWindowInfo(
                        process_name=browser.name,
                        title=win_info.title or "SkyHigh VLM Icon & Hidden Menu Studio",
                        width=w,
                        height=h,
                    ),
                    ui_tree=ui_tree,
                    ocr_regions=ocr,
                    user_action_type="scroll_down" if action_label == "scroll_down" else "click_left",
                    clicked_element_name="" if action_label == "scroll_down" else action_label,
                    screen_changed_after=True,
                )
                (ep_dir / "episode.jsonl").write_text(rec.model_dump_json() + "\n", encoding="utf-8")
                (ep_dir / "meta.json").write_text(
                    json.dumps({"episode_id": ep_id, "goal": goal, "view": view_name}) + "\n",
                    encoding="utf-8",
                )
                saved.append(ep_dir)
            finally:
                if hwnd is not None:
                    _close_hwnd(hwnd)
                    time.sleep(0.3)
                proc.terminate()
                try:
                    proc.wait(timeout=3.0)
                except Exception:
                    proc.kill()
    return saved


def harvest_builtin_windows_apps(
    output_root: str | Path = "data/raw",
    enable_ocr: bool = False,
) -> list[Path]:
    """Briefly launch standard harmless Windows apps (Notepad, Calculator, CharMap), capture UIA+WebP, and close."""
    root = Path(output_root)
    saved: list[Path] = []
    specs = [
        (["notepad.exe"], "Notepad", "notepad.exe", "Open Word wrap via View menu", "View"),
        (["charmap.exe"], "Character Map", "charmap.exe", "Open Advanced view in Character Map", "Advanced view"),
        (["calc.exe"], "Calculator", "ApplicationFrameHost.exe", "Switch Calculator to Scientific mode", "Open Navigation"),
    ]
    for cmd, title_sub, proc_name, goal, opener_hint in specs:
        before = _find_hwnd_by_title(title_sub, timeout_sec=0.3)
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        hwnd = None
        try:
            hwnd = _find_hwnd_by_title(title_sub, timeout_sec=6.0)
            if hwnd is None:
                continue
            time.sleep(0.9)
            rect = ctypes.wintypes.RECT()
            if not ctypes.windll.user32.GetWindowRect(hwnd, ctypes.byref(rect)):
                continue
            w, h = rect.right - rect.left, rect.bottom - rect.top
            if w < 200 or h < 150:
                continue
            win_info, ui_tree = inspect_window_by_hwnd(hwnd, max_depth=5, max_nodes=90)
            if not ui_tree:
                continue
            img = capture_region(rect.left, rect.top, w, h)
            ep_id = f"winapp_{cmd[0].replace('.exe', '')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:4]}"
            ep_dir = root / ep_id
            ep_dir.mkdir(parents=True, exist_ok=True)
            webp_path = _save_webp_resized(img, ep_dir / "step_001.webp")
            ocr = extract_ocr_regions(img) if enable_ocr else []
            rec = CaptureStepRecord(
                episode_id=ep_id,
                step_index=1,
                timestamp_utc=datetime.now(timezone.utc).isoformat(),
                screenshot_path=str(webp_path),
                screenshot_hash=ep_id,
                active_window=ActiveWindowInfo(process_name=proc_name, title=win_info.title or title_sub, width=w, height=h),
                ui_tree=ui_tree,
                ocr_regions=ocr,
                user_action_type="click_left",
                clicked_element_name=opener_hint,
                screen_changed_after=True,
            )
            (ep_dir / "episode.jsonl").write_text(rec.model_dump_json() + "\n", encoding="utf-8")
            (ep_dir / "meta.json").write_text(
                json.dumps({"episode_id": ep_id, "goal": goal}) + "\n",
                encoding="utf-8",
            )
            saved.append(ep_dir)
        finally:
            if before is None and hwnd is not None:
                _close_hwnd(hwnd)
                time.sleep(0.3)
            if before is None:
                try:
                    proc.terminate()
                except Exception:
                    pass
    return saved


def collect_laptop_vlm_captures(
    output_root: str | Path = "data/raw",
    include_open_windows: bool = True,
    include_browser_sandbox: bool = True,
    include_builtin_apps: bool = True,
    enable_ocr: bool = False,
) -> dict[str, int]:
    """Run all safe laptop screen capture sources into data/raw/."""
    sandbox_dirs = harvest_sandbox_episodes(output_root=output_root, enable_ocr=enable_ocr)
    browser_dirs = (
        harvest_browser_icon_sandbox(output_root=output_root, enable_ocr=enable_ocr)
        if include_browser_sandbox
        else []
    )
    builtin_dirs = (
        harvest_builtin_windows_apps(output_root=output_root, enable_ocr=enable_ocr)
        if include_builtin_apps
        else []
    )
    win_dirs = (
        harvest_open_windows(output_root=output_root, enable_ocr=enable_ocr, max_windows=6)
        if include_open_windows
        else []
    )
    return {
        "sandbox_episodes": len(sandbox_dirs),
        "browser_icon_views": len(browser_dirs),
        "builtin_windows_apps": len(builtin_dirs),
        "open_windows": len(win_dirs),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture multimodal laptop GUI dataset for VLM training")
    parser.add_argument("--out", default="data/raw")
    parser.add_argument("--no-windows", action="store_true")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--ocr", action="store_true")
    args = parser.parse_args()

    stats = collect_laptop_vlm_captures(
        output_root=args.out,
        include_open_windows=not args.no_windows,
        include_browser_sandbox=not args.no_browser,
        enable_ocr=args.ocr,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
