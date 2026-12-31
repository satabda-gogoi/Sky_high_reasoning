"""Dual-model Fast Vision + Sky_high_reasoning escalation router."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from PIL import Image

from sky_high_reasoning.agent.fast_vision import (
    FastVisionClient,
    FastVisionResult,
    locate_drag_points,
)
from sky_high_reasoning.agent.tools import ActionExecutor
from sky_high_reasoning.capture.screen_capture import (
    compute_image_diff_ratio,
    image_sha256,
)
from sky_high_reasoning.reasoner.inference import ReasonerClient
from sky_high_reasoning.schemas import (
    ActionHistoryEntry,
    ActiveWindowInfo,
    FastVisionFailure,
    OCRRegion,
    ReasonerInput,
    ReasonerOutput,
    UIElementNode,
)


@dataclass
class ScreenStateSnapshot:
    image: Image.Image
    active_window: ActiveWindowInfo
    ui_tree: list[UIElementNode]
    ocr_regions: list[OCRRegion] = field(default_factory=list)
    screenshot_path: str | None = None


@dataclass
class AgentTraceStep:
    step: int
    source: str  # "fast_vision" | "reasoner" | "tool"
    action: str
    detail: str
    screenshot_hash: str
    screen_changed: bool
    reasoner_output: ReasonerOutput | None = None


@dataclass
class AgentRunResult:
    success: bool
    found: bool
    reason: str
    steps_taken: int
    trace: list[AgentTraceStep] = field(default_factory=list)


class DualModelRouter:
    """Routes fast direct clicks/drags to Fast Vision and escalates failures to Reasoner."""

    def __init__(
        self,
        fast_vision: FastVisionClient,
        reasoner: ReasonerClient,
        executor: ActionExecutor,
        snapshot_provider: Callable[[], ScreenStateSnapshot],
        max_reasoner_steps: int = 8,
    ) -> None:
        self.fast_vision = fast_vision
        self.reasoner = reasoner
        self.executor = executor
        self.snapshot_provider = snapshot_provider
        self.max_reasoner_steps = max_reasoner_steps

    def run_drag(self, from_query: str, to_query: str) -> AgentRunResult:
        """Dragging runs Fast Vision twice for 2 points; Reasoner is bypassed."""
        snap = self.snapshot_provider()
        shot_hash = image_sha256(snap.image)
        p1, p2 = locate_drag_points(self.fast_vision, snap.image, from_query, to_query)
        if p1.found and p2.found:
            self.executor.drag(p1.x, p1.y, p2.x, p2.y)
            return AgentRunResult(
                success=True,
                found=True,
                reason=f"Dragged '{from_query}' -> '{to_query}' via 2x Fast Vision",
                steps_taken=1,
                trace=[
                    AgentTraceStep(
                        step=1,
                        source="fast_vision",
                        action="fast_vision_drag",
                        detail=f"({p1.x},{p1.y}) -> ({p2.x},{p2.y})",
                        screenshot_hash=shot_hash,
                        screen_changed=True,
                    )
                ],
            )
        return AgentRunResult(
            success=False,
            found=False,
            reason=f"Fast Vision could not locate drag endpoints ({from_query} -> {to_query})",
            steps_taken=1,
        )

    def run_find_and_click(self, goal: str, target_query: str) -> AgentRunResult:
        """Attempt Fast Vision directly; on failure, loop screenshot->Reasoner->action until found or failed."""
        trace: list[AgentTraceStep] = []
        history: list[ActionHistoryEntry] = []
        tried_queries: list[str] = [target_query]

        snap = self.snapshot_provider()
        prev_hash = image_sha256(snap.image)

        # 1. Fast path: try Fast Vision immediately
        fv = self.fast_vision.locate(snap.image, target_query)
        if fv.found:
            self.executor.click(fv.x, fv.y)
            trace.append(
                AgentTraceStep(
                    step=1,
                    source="fast_vision",
                    action="click",
                    detail=f"Clicked '{target_query}' at ({fv.x},{fv.y})",
                    screenshot_hash=prev_hash,
                    screen_changed=True,
                )
            )
            return AgentRunResult(
                success=True,
                found=True,
                reason=f"Fast Vision directly found and clicked '{target_query}'.",
                steps_taken=1,
                trace=trace,
            )

        last_failure = FastVisionFailure(
            query=target_query,
            error_type=fv.error_type,
            confidence=fv.confidence,
            attempts=1,
        )

        # 2. Escalation loop: capture fresh screenshot per change and consult Reasoner
        for step_idx in range(1, self.max_reasoner_steps + 1):
            remaining = self.max_reasoner_steps - step_idx
            r_in = ReasonerInput(
                goal=goal,
                active_window=snap.active_window,
                fast_vision_failure=last_failure,
                ui_tree=snap.ui_tree,
                ocr_regions=snap.ocr_regions,
                action_history=history,
                tried_queries=tried_queries,
                step_budget_remaining=remaining,
                screenshot_path=snap.screenshot_path,
            )
            try:
                r_out = self.reasoner.reason(r_in, image=snap.image)
            except TypeError:
                r_out = self.reasoner.reason(r_in)

            if not r_out.found or r_out.status == "not_found" or r_out.next_action.tool == "none":
                trace.append(
                    AgentTraceStep(
                        step=step_idx,
                        source="reasoner",
                        action="not_found",
                        detail=r_out.reasoning_brief,
                        screenshot_hash=prev_hash,
                        screen_changed=False,
                        reasoner_output=r_out,
                    )
                )
                return AgentRunResult(
                    success=False,
                    found=False,
                    reason=r_out.reasoning_brief,
                    steps_taken=step_idx,
                    trace=trace,
                )

            act = r_out.next_action
            action_desc = act.tool
            executed = False

            if act.tool == "fast_vision_drag" and act.drag_from_query and act.drag_to_query:
                p1, p2 = locate_drag_points(
                    self.fast_vision, snap.image, act.drag_from_query, act.drag_to_query
                )
                if p1.found and p2.found:
                    self.executor.drag(p1.x, p1.y, p2.x, p2.y)
                    executed = True
                    action_desc = f"drag {act.drag_from_query} -> {act.drag_to_query}"

            elif act.tool in ("fast_vision_click", "go_back"):
                clicked_label = None
                for q in act.target_queries:
                    if q not in tried_queries:
                        tried_queries.append(q)
                    res: FastVisionResult = self.fast_vision.locate(snap.image, q)
                    if res.found:
                        self.executor.click(res.x, res.y)
                        executed = True
                        clicked_label = q
                        action_desc = f"{act.tool}('{q}') at ({res.x},{res.y})"
                        break
                if not executed and act.tool == "go_back":
                    self.executor.hotkey(["esc"])
                    executed = True
                    action_desc = "go_back(Esc)"

            elif act.tool == "scroll" and act.scroll_direction:
                self.executor.scroll(act.scroll_direction, act.scroll_amount)
                executed = True
                action_desc = f"scroll({act.scroll_direction})"

            elif act.tool == "hotkey" and act.hotkey:
                self.executor.hotkey(act.hotkey)
                executed = True
                action_desc = f"hotkey({'+'.join(act.hotkey)})"

            elif act.tool == "type" and act.text:
                self.executor.type_text(act.text)
                executed = True
                action_desc = f"type('{act.text}')"

            # Capture new screenshot & UI state after the action (per change)
            new_snap = self.snapshot_provider()
            new_hash = image_sha256(new_snap.image)
            changed = (
                new_hash != prev_hash
                or compute_image_diff_ratio(snap.image, new_snap.image) > 0.01
            )

            trace.append(
                AgentTraceStep(
                    step=step_idx,
                    source="reasoner",
                    action=act.tool,
                    detail=f"{action_desc} | {r_out.reasoning_brief}",
                    screenshot_hash=new_hash,
                    screen_changed=changed,
                    reasoner_output=r_out,
                )
            )
            history.append(
                ActionHistoryEntry(
                    step=step_idx,
                    tool=act.tool,
                    detail=action_desc,
                    result="ok" if executed else "no_match",
                    screen_changed=changed,
                )
            )

            snap = new_snap
            prev_hash = new_hash

            # If we clicked an alternate name matching the original goal or if target now appears for Fast Vision
            if r_out.status == "retry_alternate" and executed:
                return AgentRunResult(
                    success=True,
                    found=True,
                    reason=f"Clicked target via alternate name ({action_desc}).",
                    steps_taken=step_idx,
                    trace=trace,
                )

            # Re-check if original target is now visible to Fast Vision after menu/scroll/backtrack
            recheck = self.fast_vision.locate(snap.image, target_query)
            if recheck.found:
                self.executor.click(recheck.x, recheck.y)
                post_snap = self.snapshot_provider()
                trace.append(
                    AgentTraceStep(
                        step=step_idx + 1,
                        source="fast_vision",
                        action="click",
                        detail=f"Found & clicked '{target_query}' at ({recheck.x},{recheck.y})",
                        screenshot_hash=image_sha256(post_snap.image),
                        screen_changed=True,
                    )
                )
                return AgentRunResult(
                    success=True,
                    found=True,
                    reason=f"Reasoner navigated UI and Fast Vision clicked '{target_query}'.",
                    steps_taken=step_idx + 1,
                    trace=trace,
                )

            last_failure = FastVisionFailure(
                query=target_query,
                error_type="not_found" if changed else "no_effect",
                confidence=recheck.confidence,
                attempts=step_idx + 1,
            )

        return AgentRunResult(
            success=False,
            found=False,
            reason=f"Exhausted max_reasoner_steps ({self.max_reasoner_steps}) without finding '{target_query}'.",
            steps_taken=self.max_reasoner_steps,
            trace=trace,
        )
