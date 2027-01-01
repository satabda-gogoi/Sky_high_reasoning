"""Interactive hidden-UI Windows testbench GUI with real clicker & screenshot-per-change loop."""

from __future__ import annotations

import argparse
import threading
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, ttk

from sky_high_reasoning.agent.fast_vision import (
    SkyHighInstantClient,
    UIAFallbackFastVisionMock,
)
from sky_high_reasoning.agent.router import DualModelRouter, ScreenStateSnapshot
from sky_high_reasoning.agent.tools import ActionExecutor
from sky_high_reasoning.capture.screen_capture import (
    capture_region,
    extract_ocr_regions,
    save_screenshot,
)
from sky_high_reasoning.reasoner.inference import build_reasoner
from sky_high_reasoning.schemas import ActiveWindowInfo, UIElementNode


class HiddenUITestApp:
    """Tkinter sandbox with nested menus, tabs, scroll fold, back navigation, and live Reasoner runner."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Sky_high_reasoning — Hidden-UI Test Sandbox")
        self.root.geometry("1040x680")
        self.root.resizable(False, False)

        self.current_page = "home"
        self.menu_open = False
        self.turbo_enabled = False
        self.dark_mode = False
        self.last_triggered = "None"
        self._running = False
        self._ui_lock = threading.Lock()
        self._tracked_widgets: list[tuple[tk.Widget, str, str, bool]] = []

        self._build_layout()
        self._render_sandbox()

    def _build_layout(self) -> None:
        outer = ttk.Frame(self.root, padding=10)
        outer.pack(fill="both", expand=True)

        # Left side: Interactive sandbox application
        self.sandbox_frame = ttk.LabelFrame(
            outer, text="Target App Sandbox (Hidden Menus / Settings / Scroll)", padding=10
        )
        self.sandbox_frame.pack(side="left", fill="both", expand=True, padx=(0, 8))

        self.top_bar = ttk.Frame(self.sandbox_frame)
        self.top_bar.pack(fill="x", pady=(0, 8))

        self.content_area = ttk.Frame(self.sandbox_frame)
        self.content_area.pack(fill="both", expand=True)

        self.status_banner = ttk.Label(
            self.sandbox_frame,
            text="Last clicked target: None",
            relief="sunken",
            padding=6,
        )
        self.status_banner.pack(fill="x", pady=(8, 0))

        # Right side: Test runner controls & step trace
        ctrl = ttk.LabelFrame(outer, text="Reasoner Loop Controls", padding=10, width=410)
        ctrl.pack(side="right", fill="y")
        ctrl.pack_propagate(False)

        ttk.Label(ctrl, text="Ask Reasoner to Find (Hidden Target / Goal):").pack(anchor="w")
        self.query_var = tk.StringVar(value="Enable Turbo Cache")
        ttk.Entry(ctrl, textvariable=self.query_var).pack(fill="x", pady=(2, 6))

        preset_frame = ttk.LabelFrame(ctrl, text="Quick Hidden-UI Test Cases", padding=6)
        preset_frame.pack(fill="x", pady=(0, 8))
        presets = [
            ("Hidden in Menu: Diagnostics Export", "Diagnostics Export"),
            ("Nested Tab: Enable Turbo Cache", "Enable Turbo Cache"),
            ("Below Scroll: Secret Reset Token", "Secret Reset Token"),
            ("Synonym: Dark Theme (-> Dark Mode)", "Dark Theme"),
            ("Impossible (found=False): Quantum Teleport", "Quantum Teleport Button"),
        ]
        for label, val in presets:
            ttk.Button(
                preset_frame,
                text=label,
                command=lambda v=val: self.query_var.set(v),
            ).pack(fill="x", pady=1)

        backend_frame = ttk.LabelFrame(ctrl, text="Reasoner & Fast Vision Backends", padding=6)
        backend_frame.pack(fill="x", pady=(0, 8))
        self.backend_var = tk.StringVar(value="heuristic_fallback")
        ttk.Combobox(
            backend_frame,
            textvariable=self.backend_var,
            values=[
                "heuristic_fallback",
                "llama_server_vision",
                "ollama_vision",
                "openai_vision",
                "ollama",
                "llama_cpp",
            ],
            state="readonly",
        ).pack(fill="x", pady=2)

        self.model_path_var = tk.StringVar(value="models/Qwen3-VL-2B-Instruct.Q4_K_M.gguf")
        path_row = ttk.Frame(backend_frame)
        path_row.pack(fill="x", pady=2)
        ttk.Entry(path_row, textvariable=self.model_path_var).pack(side="left", fill="x", expand=True)
        ttk.Button(path_row, text="GGUF...", width=7, command=self._browse_gguf).pack(
            side="right", padx=(4, 0)
        )

        self.mmproj_path_var = tk.StringVar(value="models/mmproj-Qwen3-VL-2B-Instruct.F16.gguf")
        mm_row = ttk.Frame(backend_frame)
        mm_row.pack(fill="x", pady=2)
        ttk.Entry(mm_row, textvariable=self.mmproj_path_var).pack(side="left", fill="x", expand=True)
        ttk.Button(mm_row, text="mmproj", width=7, command=self._browse_mmproj).pack(
            side="right", padx=(4, 0)
        )

        self.ollama_model_var = tk.StringVar(value="sky_high_reasoning")
        ttk.Label(backend_frame, text="Ollama model (e.g. qwen3-vl:2b / sky_high_reasoning):").pack(anchor="w")
        ttk.Entry(backend_frame, textvariable=self.ollama_model_var).pack(fill="x")

        self.fv_mode_var = tk.StringVar(value="mock")
        ttk.Label(backend_frame, text="Fast Vision mode (mock vs SkyHigh Instant v7):").pack(anchor="w", pady=(4, 0))
        ttk.Combobox(
            backend_frame,
            textvariable=self.fv_mode_var,
            values=["mock", "skyhigh_instant"],
            state="readonly",
        ).pack(fill="x", pady=2)

        self.tunnel_url_var = tk.StringVar(value="")
        self.tunnel_token_var = tk.StringVar(value="")
        ttk.Label(backend_frame, text="Colab Tunnel URL (for openai_vision / SkyHigh Instant):").pack(anchor="w")
        ttk.Entry(backend_frame, textvariable=self.tunnel_url_var).pack(fill="x")
        ttk.Label(backend_frame, text="Bearer Token:").pack(anchor="w")
        ttk.Entry(backend_frame, textvariable=self.tunnel_token_var, show="*").pack(fill="x")

        self.real_mouse_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            ctrl,
            text="Use real OS mouse clicker (pyautogui) + mss screenshots",
            variable=self.real_mouse_var,
        ).pack(anchor="w", pady=(2, 6))

        btn_row = ttk.Frame(ctrl)
        btn_row.pack(fill="x", pady=(0, 6))
        self.run_btn = ttk.Button(
            btn_row, text="Run Reasoner Loop", command=self._start_reasoner_run
        )
        self.run_btn.pack(side="left", fill="x", expand=True, padx=(0, 4))
        ttk.Button(btn_row, text="Reset UI", command=self._reset_sandbox).pack(side="right")

        ttk.Label(ctrl, text="Per-Change Screenshot & Reasoner Trace:").pack(anchor="w")
        self.log_box = scrolledtext.ScrolledText(ctrl, height=16, wrap="word", font=("Consolas", 9))
        self.log_box.pack(fill="both", expand=True, pady=(2, 0))

    def _browse_gguf(self) -> None:
        chosen = filedialog.askopenfilename(
            title="Select fine-tuned Reasoner GGUF",
            filetypes=[("GGUF models", "*.gguf"), ("All files", "*.*")],
        )
        if chosen:
            self.model_path_var.set(chosen)
            self.backend_var.set("llama_server_vision")

    def _browse_mmproj(self) -> None:
        chosen = filedialog.askopenfilename(
            title="Select Vision Projector mmproj GGUF",
            filetypes=[("GGUF models", "*.gguf"), ("All files", "*.*")],
        )
        if chosen:
            self.mmproj_path_var.set(chosen)
            self.backend_var.set("llama_server_vision")

    def _reset_sandbox(self) -> None:
        self.current_page = "home"
        self.menu_open = False
        self.last_triggered = "None"
        self._render_sandbox()
        self.status_banner.config(text="Last clicked target: None")

    def _log(self, msg: str) -> None:
        def _append() -> None:
            self.log_box.insert("end", msg + "\n")
            self.log_box.see("end")

        self.root.after(0, _append)

    def _clear_widgets(self, frame: ttk.Frame) -> None:
        for child in frame.winfo_children():
            child.destroy()

    def _track(self, widget: tk.Widget, name: str, ctype: str, expandable: bool = False) -> None:
        self._tracked_widgets.append((widget, name, ctype, expandable))

    def _trigger_target(self, label: str) -> None:
        self.last_triggered = label
        self.status_banner.config(text=f"Last clicked target: {label}")

    def _nav_to(self, page: str) -> None:
        self.current_page = page
        self.menu_open = False
        self._render_sandbox()

    def _toggle_menu(self) -> None:
        self.menu_open = not self.menu_open
        self._render_sandbox()

    def _render_sandbox(self) -> None:
        self._tracked_widgets = []
        self._clear_widgets(self.top_bar)
        self._clear_widgets(self.content_area)

        if self.current_page != "home":
            b_back = ttk.Button(
                self.top_bar, text="Back", command=lambda: self._nav_to("home")
            )
            b_back.pack(side="left", padx=(0, 6))
            self._track(b_back, "Back", "Button")

        b_menu = ttk.Button(self.top_bar, text="More Menu", command=self._toggle_menu)
        b_menu.pack(side="left", padx=(0, 6))
        self._track(b_menu, "More Menu", "MenuItem", expandable=True)

        b_settings = ttk.Button(
            self.top_bar, text="Settings", command=lambda: self._nav_to("settings_general")
        )
        b_settings.pack(side="left", padx=(0, 6))
        self._track(b_settings, "Settings", "Button", expandable=True)

        b_help = ttk.Button(
            self.top_bar, text="Help", command=lambda: self._trigger_target("Help")
        )
        b_help.pack(side="right")
        self._track(b_help, "Help", "Button")

        # Drawer / Dropdown when More Menu is open
        if self.menu_open:
            drawer = ttk.LabelFrame(self.content_area, text="More Menu Drawer", padding=8)
            drawer.pack(fill="x", pady=(0, 8))
            b_diag = ttk.Button(
                drawer,
                text="Diagnostics Export",
                command=lambda: self._trigger_target("Diagnostics Export"),
            )
            b_diag.pack(side="left", padx=4)
            self._track(b_diag, "Diagnostics Export", "MenuItem")

            b_pref = ttk.Button(
                drawer, text="Preferences", command=lambda: self._nav_to("settings_general")
            )
            b_pref.pack(side="left", padx=4)
            self._track(b_pref, "Preferences", "MenuItem", expandable=True)

        if self.current_page == "home":
            ttk.Label(
                self.content_area,
                text="Home Dashboard (Hidden items are inside More Menu, Settings tabs, or below scroll)",
                font=("Segoe UI", 10, "bold"),
            ).pack(anchor="w", pady=(6, 10))
            for title in ["Dashboard", "Profile", "Recent Activity"]:
                btn = ttk.Button(
                    self.content_area,
                    text=title,
                    command=lambda t=title: self._trigger_target(t),
                )
                btn.pack(anchor="w", pady=4)
                self._track(btn, title, "Button")

        elif self.current_page.startswith("settings_"):
            tab_row = ttk.Frame(self.content_area)
            tab_row.pack(fill="x", pady=(4, 8))
            for tab_id, label in [
                ("settings_general", "General"),
                ("settings_network", "Network"),
                ("settings_advanced", "Advanced"),
            ]:
                tb = ttk.Button(
                    tab_row, text=label, command=lambda p=tab_id: self._nav_to(p)
                )
                tb.pack(side="left", padx=(0, 6))
                self._track(tb, label, "TabItem", expandable=True)

            if self.current_page == "settings_general":
                self._render_scrollable_general()
            elif self.current_page == "settings_network":
                ttk.Label(
                    self.content_area, text="Network Settings (Distractor Subtree)"
                ).pack(anchor="w", pady=6)
                b_proxy = ttk.Button(
                    self.content_area,
                    text="Proxy Toggle",
                    command=lambda: self._trigger_target("Proxy Toggle"),
                )
                b_proxy.pack(anchor="w", pady=4)
                self._track(b_proxy, "Proxy Toggle", "Button")
            elif self.current_page == "settings_advanced":
                ttk.Label(
                    self.content_area, text="Advanced Settings", font=("Segoe UI", 10, "bold")
                ).pack(anchor="w", pady=6)
                b_turbo = ttk.Button(
                    self.content_area,
                    text="Enable Turbo Cache",
                    command=lambda: self._trigger_target("Enable Turbo Cache"),
                )
                b_turbo.pack(anchor="w", pady=4)
                self._track(b_turbo, "Enable Turbo Cache", "Button")

                b_clear = ttk.Button(
                    self.content_area,
                    text="Clear Cache",
                    command=lambda: self._trigger_target("Clear Cache"),
                )
                b_clear.pack(anchor="w", pady=4)
                self._track(b_clear, "Clear Cache", "Button")

        self.root.update_idletasks()

    def _render_scrollable_general(self) -> None:
        canvas_wrap = ttk.Frame(self.content_area)
        canvas_wrap.pack(fill="both", expand=True)

        self.scroll_canvas = tk.Canvas(canvas_wrap, height=260, highlightthickness=1)
        scrollbar = ttk.Scrollbar(
            canvas_wrap, orient="vertical", command=self.scroll_canvas.yview
        )
        inner = ttk.Frame(self.scroll_canvas)
        inner.bind(
            "<Configure>",
            lambda e: self.scroll_canvas.configure(scrollregion=self.scroll_canvas.bbox("all")),
        )
        self.scroll_canvas.create_window((0, 0), window=inner, anchor="nw")
        self.scroll_canvas.configure(yscrollcommand=scrollbar.set)
        self.scroll_canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        self._track(scrollbar, "Vertical ScrollBar", "ScrollBar")

        b_dark = ttk.Button(
            inner, text="Dark Mode", command=lambda: self._trigger_target("Dark Mode")
        )
        b_dark.pack(anchor="w", pady=6, padx=6)
        self._track(b_dark, "Dark Mode", "Button")

        for idx in range(1, 10):
            lbl_btn = ttk.Button(
                inner,
                text=f"Standard Option {idx}",
                command=lambda n=idx: self._trigger_target(f"Standard Option {n}"),
            )
            lbl_btn.pack(anchor="w", pady=6, padx=6)
            self._track(lbl_btn, f"Standard Option {idx}", "Button")

        b_secret = ttk.Button(
            inner,
            text="Secret Reset Token",
            command=lambda: self._trigger_target("Secret Reset Token"),
        )
        b_secret.pack(anchor="w", pady=8, padx=6)
        self._track(b_secret, "Secret Reset Token", "Button")

    def _get_window_rect(self) -> tuple[int, int, int, int]:
        return (
            self.root.winfo_rootx(),
            self.root.winfo_rooty(),
            max(1, self.root.winfo_width()),
            max(1, self.root.winfo_height()),
        )

    def _snapshot_ui_nodes(self) -> list[UIElementNode]:
        win_x, win_y, win_w, win_h = self._get_window_rect()
        nodes: list[UIElementNode] = []
        for widget, name, ctype, expandable in self._tracked_widgets:
            try:
                if not widget.winfo_exists():
                    continue
                wx = widget.winfo_rootx()
                wy = widget.winfo_rooty()
                ww = widget.winfo_width()
                wh = widget.winfo_height()
                if ww <= 1 or wh <= 1:
                    continue
                x1 = round((wx - win_x) / win_w, 3)
                y1 = round((wy - win_y) / win_h, 3)
                x2 = round((wx + ww - win_x) / win_w, 3)
                y2 = round((wy + wh - win_y) / win_h, 3)

                # Detect if inside scroll_canvas and scrolled out of viewport
                is_offscreen = y2 < 0.0 or y1 > 1.0 or x2 < 0.0 or x1 > 1.0
                if hasattr(self, "scroll_canvas") and self.scroll_canvas.winfo_exists():
                    if str(widget).startswith(str(self.scroll_canvas)):
                        cy1 = self.scroll_canvas.winfo_rooty()
                        cy2 = cy1 + self.scroll_canvas.winfo_height()
                        if wy + wh > cy2 or wy < cy1:
                            is_offscreen = True

                nodes.append(
                    UIElementNode(
                        name=name,
                        control_type=ctype,
                        is_enabled=True,
                        is_offscreen=is_offscreen,
                        is_expandable=expandable,
                        bbox_norm=[x1, y1, x2, y2],
                        depth=1,
                    )
                )
            except Exception:
                continue
        return nodes

    def _capture_snapshot(self, run_dir: Path, counter: list[int]) -> ScreenStateSnapshot:
        holder: dict = {}
        done = threading.Event()

        def _grab() -> None:
            self.root.update_idletasks()
            rect = self._get_window_rect()
            nodes = self._snapshot_ui_nodes()
            holder["rect"] = rect
            holder["nodes"] = nodes
            done.set()

        self.root.after(0, _grab)
        done.wait(timeout=3.0)
        rect = holder.get("rect", (0, 0, 1040, 680))
        nodes = holder.get("nodes", [])
        img = capture_region(*rect)
        counter[0] += 1
        shot_path = save_screenshot(img, run_dir / f"change_{counter[0]:02d}.png")
        ocr = extract_ocr_regions(img)
        return ScreenStateSnapshot(
            image=img,
            active_window=ActiveWindowInfo(
                process_name="sky_test_gui.exe",
                title=f"Sky_high_reasoning Sandbox ({self.current_page})",
                width=rect[2],
                height=rect[3],
            ),
            ui_tree=nodes,
            ocr_regions=ocr,
            screenshot_path=str(shot_path),
        )

    def _start_reasoner_run(self) -> None:
        if self._running:
            return
        query = self.query_var.get().strip()
        if not query:
            messagebox.showwarning("Missing Target", "Enter a target control/goal to find.")
            return

        self._running = True
        self.run_btn.config(state="disabled")
        self.log_box.delete("1.0", "end")

        thread = threading.Thread(target=self._run_loop_worker, args=(query,), daemon=True)
        thread.start()

    def _run_loop_worker(self, query: str) -> None:
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = Path("data/test_runs") / run_id
        shot_counter = [0]
        try:
            reasoner = build_reasoner(
                backend=self.backend_var.get(),
                gguf_path=self.model_path_var.get(),
                mmproj_path=self.mmproj_path_var.get(),
                ollama_model=self.ollama_model_var.get(),
                remote_url=self.tunnel_url_var.get().strip(),
                remote_token=self.tunnel_token_var.get().strip(),
            )
            nodes_cache: list[UIElementNode] = []
            rect_cache = [(0, 0, 1040, 680)]

            def _snapshot_and_cache() -> ScreenStateSnapshot:
                snap = self._capture_snapshot(run_dir, shot_counter)
                nodes_cache.clear()
                nodes_cache.extend(snap.ui_tree)
                rect_cache[0] = self._get_window_rect()
                self._log(
                    f"[screenshot] saved {snap.screenshot_path} "
                    f"(visible={sum(1 for n in snap.ui_tree if not n.is_offscreen)}, "
                    f"offscreen={sum(1 for n in snap.ui_tree if n.is_offscreen)})"
                )
                return snap

            if self.fv_mode_var.get() == "skyhigh_instant" and self.tunnel_url_var.get().strip():
                fast_vision = SkyHighInstantClient(
                    base_url=self.tunnel_url_var.get().strip(),
                    token=self.tunnel_token_var.get().strip(),
                    window_origin=lambda: rect_cache[0],
                )
            else:
                fast_vision = UIAFallbackFastVisionMock(
                    nodes_provider=lambda: list(nodes_cache),
                    window_origin=lambda: rect_cache[0],
                )
            executor = ActionExecutor(
                dry_run=not self.real_mouse_var.get(),
                settle_seconds=0.45,
            )

            # In dry-run mode (or if OS cursor is blocked), invoke the Tkinter widget at (x, y)
            orig_click = executor.click
            orig_scroll = executor.scroll

            def _click_with_widget_fallback(x: int, y: int) -> None:
                orig_click(x, y)
                if not self.real_mouse_var.get():
                    def _invoke_at_xy() -> None:
                        for w, _name, _ctype, _exp in list(self._tracked_widgets):
                            if not w.winfo_exists():
                                continue
                            wx, wy = w.winfo_rootx(), w.winfo_rooty()
                            ww, wh = w.winfo_width(), w.winfo_height()
                            if wx <= x <= wx + ww and wy <= y <= wy + wh:
                                if hasattr(w, "invoke"):
                                    w.invoke()
                                break
                    self.root.after(0, _invoke_at_xy)
                    time.sleep(0.25)

            def _scroll_with_canvas(direction: str, amount: int = 4) -> None:
                orig_scroll(direction, amount)
                if hasattr(self, "scroll_canvas"):
                    delta = -amount if direction == "up" else amount
                    self.root.after(0, lambda: self.scroll_canvas.yview_scroll(delta, "units"))
                    time.sleep(0.25)

            executor.click = _click_with_widget_fallback  # type: ignore[method-assign]
            executor.scroll = _scroll_with_canvas  # type: ignore[method-assign]

            router = DualModelRouter(
                fast_vision=fast_vision,
                reasoner=reasoner,
                executor=executor,
                snapshot_provider=_snapshot_and_cache,
                max_reasoner_steps=8,
            )

            self._log(f"=== Starting search for: '{query}' (backend={self.backend_var.get()}) ===")
            result = router.run_find_and_click(goal=f"Find and click {query}", target_query=query)
            for step in result.trace:
                r_tag = ""
                if step.reasoner_output is not None:
                    r_tag = (
                        f" | diag={step.reasoner_output.diagnosis}"
                        f" status={step.reasoner_output.status}"
                        f" found={step.reasoner_output.found}"
                    )
                self._log(
                    f"[step {step.step}] [{step.source}] {step.action}: {step.detail}{r_tag}"
                )
            self._log(
                f"=== FINISHED: success={result.success} found={result.found} | {result.reason} ==="
            )
        except Exception as exc:
            self._log(f"[ERROR] {exc}")
        finally:
            self._running = False
            self.root.after(0, lambda: self.run_btn.config(state="normal"))


def launch_test_gui() -> None:
    root = tk.Tk()
    HiddenUITestApp(root)
    root.mainloop()


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Sky_high_reasoning Hidden-UI Test GUI")
    parser.parse_args()
    launch_test_gui()


if __name__ == "__main__":
    main()
