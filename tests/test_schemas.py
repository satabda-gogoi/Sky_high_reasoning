"""Unit tests for Reasoner I/O schemas and validation guards."""

import pytest
from pydantic import ValidationError

from sky_high_reasoning.schemas import (
    FastVisionFailure,
    ReasonerInput,
    ReasonerNextAction,
    ReasonerOutput,
)


def test_not_found_consistency_guard():
    with pytest.raises(ValidationError):
        ReasonerOutput(
            diagnosis="impossible",
            reasoning_brief="Not found.",
            status="delegate_fast_vision",
            found=False,
            next_action=ReasonerNextAction(tool="none"),
        )


def test_valid_not_found_output():
    out = ReasonerOutput(
        diagnosis="impossible",
        reasoning_brief="Target absent after menu and synonym checks.",
        status="not_found",
        found=False,
        next_action=ReasonerNextAction(tool="none"),
    )
    assert out.found is False
    assert out.next_action.tool == "none"


def test_drag_action_requires_two_queries():
    with pytest.raises(ValidationError):
        ReasonerNextAction(tool="fast_vision_drag", drag_from_query="slider")


def test_reasoner_input_roundtrip():
    inp = ReasonerInput(
        goal="Click Diagnostics Export",
        fast_vision_failure=FastVisionFailure(query="Diagnostics Export"),
        tried_queries=["Diagnostics Export"],
    )
    parsed = ReasonerInput.model_validate_json(inp.model_dump_json())
    assert parsed.goal == "Click Diagnostics Export"
