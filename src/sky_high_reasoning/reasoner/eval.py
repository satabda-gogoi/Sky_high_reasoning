"""Offline evaluation harness for Reasoner accuracy, JSON validity, and latency."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from pydantic import BaseModel

from sky_high_reasoning.reasoner.inference import ReasonerClient, build_reasoner
from sky_high_reasoning.schemas import (
    ActionHistoryEntry,
    ActiveWindowInfo,
    FastVisionFailure,
    OCRRegion,
    ReasonerInput,
    ReasonerOutput,
    UIElementNode,
)


class EvalSummary(BaseModel):
    total: int
    valid_json: int
    diagnosis_match: int
    tool_match: int
    found_match: int
    avg_latency_ms: float


def _user_json_to_reasoner_input(payload: dict) -> ReasonerInput:
    win = payload.get("window", {})
    ui_tree = [
        UIElementNode(
            name=n.get("name", ""),
            control_type=n.get("type", "Control"),
            is_enabled=bool(n.get("enabled", True)),
            is_offscreen=bool(n.get("offscreen", False)),
            is_expandable=bool(n.get("expandable", False)),
            is_expanded=bool(n.get("expanded", False)),
            bbox_norm=n.get("bbox", [0.0, 0.0, 0.0, 0.0]),
        )
        for n in payload.get("ui_tree", [])
    ]
    ocr_regions = [
        OCRRegion(text=o.get("text", ""), region=o.get("region", "center"))
        for o in payload.get("ocr_regions", [])
    ]
    history = [
        ActionHistoryEntry(
            step=int(h.get("step", 1)),
            tool=h.get("tool", ""),
            detail=h.get("detail", ""),
            result=h.get("result", ""),
            screen_changed=bool(h.get("changed", True)),
        )
        for h in payload.get("history", [])
    ]
    return ReasonerInput(
        goal=payload["goal"],
        active_window=ActiveWindowInfo(
            process_name=win.get("process", ""),
            title=win.get("title", ""),
        ),
        fast_vision_failure=FastVisionFailure.model_validate(payload["fast_vision_failure"]),
        ui_tree=ui_tree,
        ocr_regions=ocr_regions,
        action_history=history,
        tried_queries=payload.get("tried_queries", []),
        step_budget_remaining=int(payload.get("step_budget_remaining", 5)),
    )


def evaluate_val_jsonl(
    reasoner: ReasonerClient,
    val_path: str | Path = "data/processed/val.jsonl",
    max_samples: int = 100,
) -> EvalSummary:
    """Evaluate a ReasonerClient against held-out ChatML validation JSONL rows."""
    path = Path(val_path)
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    lines = lines[:max_samples]

    valid_json = 0
    diag_match = 0
    tool_match = 0
    found_match = 0
    latencies_ms: list[float] = []

    for line in lines:
        row = json.loads(line)
        user_payload = json.loads(row["conversations"][1]["content"])
        expected = ReasonerOutput.model_validate_json(row["conversations"][2]["content"])
        r_in = _user_json_to_reasoner_input(user_payload)

        t0 = time.perf_counter()
        try:
            pred = reasoner.reason(r_in)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            valid_json += 1
            if pred.diagnosis == expected.diagnosis:
                diag_match += 1
            if pred.next_action.tool == expected.next_action.tool:
                tool_match += 1
            if pred.found == expected.found:
                found_match += 1
        except Exception:
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    total = len(lines)
    avg_ms = sum(latencies_ms) / max(1, len(latencies_ms))
    return EvalSummary(
        total=total,
        valid_json=valid_json,
        diagnosis_match=diag_match,
        tool_match=tool_match,
        found_match=found_match,
        avg_latency_ms=round(avg_ms, 2),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Sky_high_reasoning on val.jsonl")
    parser.add_argument("--backend", default="heuristic_fallback", choices=["heuristic_fallback", "ollama", "llama_cpp"])
    parser.add_argument("--gguf", default="models/sky_high_reasoning-q4_k_m.gguf")
    parser.add_argument("--ollama-model", default="sky_high_reasoning")
    parser.add_argument("--val-file", default="data/processed/val.jsonl")
    parser.add_argument("--max-val", type=int, default=150)
    args = parser.parse_args()

    client = build_reasoner(
        backend=args.backend,
        gguf_path=args.gguf,
        ollama_model=args.ollama_model,
    )
    summary = evaluate_val_jsonl(client, val_path=args.val_file, max_samples=args.max_val)
    print(summary.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
