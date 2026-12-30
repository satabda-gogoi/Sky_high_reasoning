"""Unit tests for DualModelRouter: Fast Vision fast-path, 2x drag, hidden UI, go_back, and found=False."""

from PIL import Image

from sky_high_reasoning.agent.fast_vision import FastVisionClient, FastVisionResult, UIAFallbackFastVisionMock
from sky_high_reasoning.agent.router import DualModelRouter, ScreenStateSnapshot
from sky_high_reasoning.agent.tools import ActionExecutor
from sky_high_reasoning.reasoner.inference import HeuristicReasoner
from sky_high_reasoning.schemas import ActiveWindowInfo, UIElementNode


class CountingFastVision:
    def __init__(self, inner: FastVisionClient) -> None:
        self.inner = inner
        self.calls: list[str] = []

    def locate(self, image: Image.Image, query: str) -> FastVisionResult:
        self.calls.append(query)
        return self.inner.locate(image, query)


class CountingReasoner:
    def __init__(self) -> None:
        self.inner = HeuristicReasoner()
        self.call_count = 0

    def reason(self, inp):
        self.call_count += 1
        return self.inner.reason(inp)


class SimulatedHiddenUISandbox:
    """Stateful screen simulator with Home -> More Menu / Settings -> Network / Advanced + Scroll."""

    def __init__(self) -> None:
        self.page = "home"
        self.scrolled = False
        self.clicked: list[str] = []
        self._img_idx = 0

    def current_nodes(self) -> list[UIElementNode]:
        if self.page == "home":
            return [
                UIElementNode(name="More Menu", control_type="MenuItem", is_expandable=True, bbox_norm=[0.1, 0.05, 0.2, 0.1]),
                UIElementNode(name="Settings", control_type="Button", is_expandable=True, bbox_norm=[0.25, 0.05, 0.35, 0.1]),
                UIElementNode(name="Dark Mode", control_type="Button", bbox_norm=[0.1, 0.3, 0.25, 0.36]),
            ]
        if self.page == "more_menu":
            return [
                UIElementNode(name="Back", control_type="Button", bbox_norm=[0.02, 0.05, 0.09, 0.1]),
                UIElementNode(name="Diagnostics Export", control_type="MenuItem", bbox_norm=[0.1, 0.2, 0.3, 0.26]),
            ]
        if self.page == "settings":
            return [
                UIElementNode(name="Back", control_type="Button", bbox_norm=[0.02, 0.05, 0.09, 0.1]),
                UIElementNode(name="Network", control_type="TabItem", is_expandable=True, bbox_norm=[0.12, 0.12, 0.22, 0.18]),
                UIElementNode(name="Advanced", control_type="TabItem", is_expandable=True, bbox_norm=[0.25, 0.12, 0.35, 0.18]),
                UIElementNode(name="Vertical ScrollBar", control_type="ScrollBar", bbox_norm=[0.95, 0.2, 0.99, 0.9]),
                UIElementNode(
                    name="Secret Reset Token",
                    control_type="Button",
                    is_offscreen=not self.scrolled,
                    bbox_norm=[0.2, 0.7 if self.scrolled else 1.2, 0.4, 0.76 if self.scrolled else 1.26],
                ),
            ]
        if self.page == "network":
            return [
                UIElementNode(name="Back", control_type="Button", bbox_norm=[0.02, 0.05, 0.09, 0.1]),
                UIElementNode(name="Proxy Toggle", control_type="Button", bbox_norm=[0.2, 0.3, 0.35, 0.36]),
            ]
        if self.page == "advanced":
            return [
                UIElementNode(name="Back", control_type="Button", bbox_norm=[0.02, 0.05, 0.09, 0.1]),
                UIElementNode(name="Enable Turbo Cache", control_type="Button", bbox_norm=[0.2, 0.3, 0.4, 0.36]),
            ]
        return []

    def snapshot(self) -> ScreenStateSnapshot:
        self._img_idx += 1
        color = (len(self.page) * 23 % 255, (self._img_idx * 17) % 255, 80 if self.scrolled else 40)
        return ScreenStateSnapshot(
            image=Image.new("RGB", (640, 480), color=color),
            active_window=ActiveWindowInfo(process_name="sim.exe", title=f"Sim ({self.page})", width=640, height=480),
            ui_tree=self.current_nodes(),
        )

    def make_executor(self) -> ActionExecutor:
        exe = ActionExecutor(dry_run=True)
        orig_click = exe.click
        orig_scroll = exe.scroll

        def _click(x: int, y: int) -> None:
            orig_click(x, y)
            for node in self.current_nodes():
                if node.is_offscreen:
                    continue
                x1, y1, x2, y2 = node.bbox_norm
                cx = int(((x1 + x2) / 2.0) * 1920)
                cy = int(((y1 + y2) / 2.0) * 1080)
                if abs(cx - x) < 10 and abs(cy - y) < 10:
                    self.clicked.append(node.name)
                    if node.name == "More Menu":
                        self.page = "more_menu"
                    elif node.name == "Settings":
                        self.page = "settings"
                    elif node.name == "Network":
                        self.page = "network"
                    elif node.name == "Advanced":
                        self.page = "advanced"
                    elif node.name == "Back":
                        self.page = "settings" if self.page in ("network", "advanced") else "home"
                    break

        def _scroll(direction: str, amount: int = 4) -> None:
            orig_scroll(direction, amount)
            if direction == "down":
                self.scrolled = True

        exe.click = _click  # type: ignore[method-assign]
        exe.scroll = _scroll  # type: ignore[method-assign]
        return exe


def test_drag_runs_fast_vision_twice_and_bypasses_reasoner():
    sim = SimulatedHiddenUISandbox()
    fv = CountingFastVision(UIAFallbackFastVisionMock(sim.current_nodes))
    reasoner = CountingReasoner()
    router = DualModelRouter(
        fast_vision=fv,
        reasoner=reasoner,
        executor=sim.make_executor(),
        snapshot_provider=sim.snapshot,
    )
    res = router.run_drag("More Menu", "Settings")
    assert res.success is True
    assert reasoner.call_count == 0
    assert fv.calls == ["More Menu", "Settings"]


def test_hidden_menu_discovery_and_click():
    sim = SimulatedHiddenUISandbox()
    fv = CountingFastVision(UIAFallbackFastVisionMock(sim.current_nodes))
    reasoner = CountingReasoner()
    router = DualModelRouter(
        fast_vision=fv,
        reasoner=reasoner,
        executor=sim.make_executor(),
        snapshot_provider=sim.snapshot,
    )
    res = router.run_find_and_click("Click Diagnostics Export", "Diagnostics Export")
    assert res.success is True
    assert res.found is True
    assert reasoner.call_count >= 1
    assert "Diagnostics Export" in sim.clicked


def test_alternate_name_retry():
    sim = SimulatedHiddenUISandbox()
    fv = CountingFastVision(UIAFallbackFastVisionMock(sim.current_nodes))
    reasoner = CountingReasoner()
    router = DualModelRouter(
        fast_vision=fv,
        reasoner=reasoner,
        executor=sim.make_executor(),
        snapshot_provider=sim.snapshot,
    )
    res = router.run_find_and_click("Click Dark Theme", "Dark Theme")
    assert res.success is True
    assert "Dark Mode" in sim.clicked


def test_backtrack_from_wrong_panel_and_find_hidden_button():
    sim = SimulatedHiddenUISandbox()
    sim.page = "network"  # start inside wrong subtree
    fv = CountingFastVision(UIAFallbackFastVisionMock(sim.current_nodes))
    reasoner = CountingReasoner()
    router = DualModelRouter(
        fast_vision=fv,
        reasoner=reasoner,
        executor=sim.make_executor(),
        snapshot_provider=sim.snapshot,
        max_reasoner_steps=6,
    )
    res = router.run_find_and_click("Find Enable Turbo Cache", "Enable Turbo Cache")
    assert res.success is True
    assert res.found is True
    assert "Back" in sim.clicked
    assert "Enable Turbo Cache" in sim.clicked


def test_impossible_target_outputs_found_false():
    sim = SimulatedHiddenUISandbox()
    fv = CountingFastVision(UIAFallbackFastVisionMock(sim.current_nodes))
    reasoner = CountingReasoner()
    router = DualModelRouter(
        fast_vision=fv,
        reasoner=reasoner,
        executor=sim.make_executor(),
        snapshot_provider=sim.snapshot,
        max_reasoner_steps=6,
    )
    res = router.run_find_and_click("Click Quantum Teleport Button", "Quantum Teleport Button")
    assert res.success is False
    assert res.found is False
