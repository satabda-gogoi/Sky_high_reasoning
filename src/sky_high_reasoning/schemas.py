"""Strict Pydantic schemas defining the Reasoner I/O contract, UI snapshots, and trajectories."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field, model_validator

DiagnosisType = Literal[
    "hidden_in_menu",
    "scrolled_out",
    "alternate_name_needed",
    "wrong_subtree",
    "wrong_window",
    "disabled",
    "needs_drag",
    "impossible",
]

ReasonerStatus = Literal[
    "delegate_fast_vision",
    "execute_action",
    "retry_alternate",
    "go_back",
    "not_found",
]

ActionTool = Literal[
    "fast_vision_click",
    "fast_vision_drag",
    "scroll",
    "go_back",
    "hotkey",
    "type",
    "wait",
    "none",
]

FailureErrorType = Literal[
    "not_found",
    "low_confidence",
    "ambiguous",
    "no_effect",
]

ScrollDirection = Literal["up", "down", "left", "right"]


class ActiveWindowInfo(BaseModel):
    process_name: str = ""
    title: str = ""
    width: int = 1920
    height: int = 1080


class FastVisionFailure(BaseModel):
    query: str
    error_type: FailureErrorType = "not_found"
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    attempts: int = Field(default=1, ge=1)


class UIElementNode(BaseModel):
    name: str = ""
    control_type: str = "Control"
    automation_id: str = ""
    is_enabled: bool = True
    is_offscreen: bool = False
    is_expandable: bool = False
    is_expanded: bool = False
    has_children: bool = False
    bbox_norm: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])
    depth: int = 0


class OCRRegion(BaseModel):
    text: str
    region: str = "center"
    bbox_norm: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])


class ActionHistoryEntry(BaseModel):
    step: int
    tool: str
    detail: str
    result: str
    screen_changed: bool = True


class ReasonerInput(BaseModel):
    goal: str
    active_window: ActiveWindowInfo = Field(default_factory=ActiveWindowInfo)
    fast_vision_failure: FastVisionFailure
    ui_tree: list[UIElementNode] = Field(default_factory=list)
    ocr_regions: list[OCRRegion] = Field(default_factory=list)
    action_history: list[ActionHistoryEntry] = Field(default_factory=list)
    tried_queries: list[str] = Field(default_factory=list)
    step_budget_remaining: int = Field(default=8, ge=0)
    screenshot_path: str | None = None


class ReasonerNextAction(BaseModel):
    tool: ActionTool
    target_queries: list[str] = Field(default_factory=list)
    drag_from_query: str | None = None
    drag_to_query: str | None = None
    scroll_direction: ScrollDirection | None = None
    scroll_amount: int = 3
    hotkey: list[str] = Field(default_factory=list)
    text: str | None = None

    @model_validator(mode="after")
    def validate_tool_fields(self) -> "ReasonerNextAction":
        if self.tool == "fast_vision_click" and not self.target_queries:
            raise ValueError("fast_vision_click requires non-empty target_queries")
        if self.tool == "fast_vision_drag" and (
            not self.drag_from_query or not self.drag_to_query
        ):
            raise ValueError("fast_vision_drag requires drag_from_query and drag_to_query")
        if self.tool == "scroll" and not self.scroll_direction:
            raise ValueError("scroll requires scroll_direction")
        if self.tool == "hotkey" and not self.hotkey:
            raise ValueError("hotkey requires non-empty hotkey list")
        return self


class ReasonerOutput(BaseModel):
    diagnosis: DiagnosisType
    reasoning_brief: str = Field(min_length=1, max_length=400)
    status: ReasonerStatus
    found: bool
    next_action: ReasonerNextAction

    @model_validator(mode="after")
    def validate_not_found_consistency(self) -> "ReasonerOutput":
        if not self.found:
            if self.status != "not_found" or self.next_action.tool != "none":
                raise ValueError(
                    "When found=False, status must be 'not_found' and tool must be 'none'"
                )
        else:
            if self.status == "not_found" or self.next_action.tool == "none":
                raise ValueError(
                    "When found=True, status cannot be 'not_found' and tool cannot be 'none'"
                )
        return self


class CaptureStepRecord(BaseModel):
    """Single step captured from Windows PC for dataset building & Fast Vision alignment."""

    episode_id: str
    step_index: int
    timestamp_utc: str
    screenshot_path: str
    screenshot_hash: str
    active_window: ActiveWindowInfo
    ui_tree: list[UIElementNode] = Field(default_factory=list)
    ocr_regions: list[OCRRegion] = Field(default_factory=list)
    user_action_type: str = ""
    clicked_element_name: str = ""
    clicked_control_type: str = ""
    clicked_point_norm: list[float] | None = None
    screen_changed_after: bool = True
