"""Local Reasoner runtime supporting GGUF (llama.cpp), Ollama, and heuristic fallback."""

from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path
from typing import Protocol

from sky_high_reasoning.dataset.synthesizer import SYNONYM_MAP
from sky_high_reasoning.reasoner.prompt_builder import (
    REASONER_SYSTEM_PROMPT,
    format_reasoner_prompt,
)
from sky_high_reasoning.schemas import (
    ReasonerInput,
    ReasonerNextAction,
    ReasonerOutput,
)


class ReasonerClient(Protocol):
    def reason(self, inp: ReasonerInput) -> ReasonerOutput: ...


def _extract_json_object(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.DOTALL).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end >= start:
        return text[start : end + 1]
    return text


class OllamaReasoner:
    """Calls a local Ollama server running the exported Sky_high_reasoning GGUF."""

    def __init__(
        self,
        model: str = "sky_high_reasoning",
        url: str = "http://localhost:11434/api/chat",
        temperature: float = 0.1,
        timeout_seconds: float = 30.0,
    ) -> None:
        self.model = model
        self.url = url
        self.temperature = temperature
        self.timeout_seconds = timeout_seconds

    def reason(self, inp: ReasonerInput) -> ReasonerOutput:
        body = {
            "model": self.model,
            "stream": False,
            "format": "json",
            "options": {"temperature": self.temperature},
            "messages": [
                {"role": "system", "content": REASONER_SYSTEM_PROMPT},
                {"role": "user", "content": format_reasoner_prompt(inp)},
            ],
        }
        req = urllib.request.Request(
            self.url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        content = payload["message"]["content"]
        return ReasonerOutput.model_validate_json(_extract_json_object(content))


class LlamaCppReasoner:
    """Runs the quantized GGUF directly in-process via llama-cpp-python."""

    def __init__(
        self,
        model_path: str | Path,
        n_ctx: int = 2048,
        n_threads: int | None = None,
        temperature: float = 0.1,
        max_tokens: int = 384,
    ) -> None:
        from llama_cpp import Llama  # type: ignore

        kwargs: dict = {"model_path": str(model_path), "n_ctx": n_ctx, "verbose": False}
        if n_threads is not None:
            kwargs["n_threads"] = n_threads
        self._llm = Llama(**kwargs)
        self.temperature = temperature
        self.max_tokens = max_tokens

    def reason(self, inp: ReasonerInput) -> ReasonerOutput:
        response = self._llm.create_chat_completion(
            messages=[
                {"role": "system", "content": REASONER_SYSTEM_PROMPT},
                {"role": "user", "content": format_reasoner_prompt(inp)},
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            response_format={"type": "json_object"},
        )
        content = response["choices"][0]["message"]["content"]
        return ReasonerOutput.model_validate_json(_extract_json_object(content))


class HeuristicReasoner:
    """Deterministic fallback reasoner for offline/unit-test & pre-fine-tune GUI runs."""

    _OPENER_KEYWORDS = (
        "settings",
        "more",
        "menu",
        "advanced",
        "options",
        "preferences",
        "view",
        "file",
        "tools",
        "account",
        "system",
        "...",
        "☰",
    )

    def reason(self, inp: ReasonerInput) -> ReasonerOutput:
        tried_lower = {q.lower().strip() for q in inp.tried_queries}
        goal_low = inp.goal.lower()

        if inp.step_budget_remaining <= 0:
            return ReasonerOutput(
                diagnosis="impossible",
                reasoning_brief="Step budget exhausted without finding the target.",
                status="not_found",
                found=False,
                next_action=ReasonerNextAction(tool="none"),
            )

        # 1. Drag task delegation (never compute raw points)
        if "drag " in goal_low and " to " in goal_low:
            parts = inp.goal.split(" to ", 1)
            src = parts[0].replace("Drag ", "").replace("drag ", "").strip()
            dst = parts[1].strip()
            return ReasonerOutput(
                diagnosis="needs_drag",
                reasoning_brief="Drag requires two endpoints; delegate both to Fast Vision.",
                status="delegate_fast_vision",
                found=True,
                next_action=ReasonerNextAction(
                    tool="fast_vision_drag",
                    drag_from_query=src,
                    drag_to_query=dst,
                ),
            )

        # 2. Check for synonym / alternate label visible right now
        visible_names = [n.name for n in inp.ui_tree if n.name and not n.is_offscreen]
        for canonical, aliases in SYNONYM_MAP.items():
            all_forms = [canonical, *aliases]
            if any(f.lower() in goal_low or f.lower() == inp.fast_vision_failure.query.lower() for f in all_forms):
                for vname in visible_names:
                    if vname.lower() in {x.lower() for x in all_forms} and vname.lower() not in tried_lower:
                        return ReasonerOutput(
                            diagnosis="alternate_name_needed",
                            reasoning_brief=f"Target appears under alternate label '{vname}'.",
                            status="retry_alternate",
                            found=True,
                            next_action=ReasonerNextAction(
                                tool="fast_vision_click",
                                target_queries=[vname],
                            ),
                        )

        # 3. Check for known offscreen target first -> scroll immediately
        offscreen_match = any(
            n.is_offscreen and n.name and (n.name.lower() in goal_low or inp.fast_vision_failure.query.lower() in n.name.lower())
            for n in inp.ui_tree
        )
        has_scrollbar = any(n.control_type == "ScrollBar" for n in inp.ui_tree)
        already_scrolled_down = any(
            h.tool == "scroll" and "down" in h.detail.lower() for h in inp.action_history
        )
        if offscreen_match and not already_scrolled_down:
            return ReasonerOutput(
                diagnosis="scrolled_out",
                reasoning_brief="Target is offscreen inside a scrollable container; scroll down to reveal it.",
                status="execute_action",
                found=True,
                next_action=ReasonerNextAction(
                    tool="scroll", scroll_direction="down", scroll_amount=4
                ),
            )

        # 4. Explore untried menus, tabs, or expandable openers
        for node in inp.ui_tree:
            name = node.name.strip()
            if not name or name.lower() in tried_lower or "back" in name.lower():
                continue
            is_menu_candidate = (
                node.is_expandable
                or node.control_type in {"MenuItem", "TabItem", "Menu", "SplitButton"}
                or any(k in name.lower() for k in self._OPENER_KEYWORDS)
            )
            if is_menu_candidate and node.is_enabled and not node.is_offscreen:
                return ReasonerOutput(
                    diagnosis="hidden_in_menu",
                    reasoning_brief=f"Target is not visible; open '{name}' to check inside.",
                    status="delegate_fast_vision",
                    found=True,
                    next_action=ReasonerNextAction(
                        tool="fast_vision_click",
                        target_queries=[name],
                    ),
                )

        # 4b. Fallback scroll if a scrollbar exists and we haven't scrolled down yet
        if has_scrollbar and not already_scrolled_down:
            return ReasonerOutput(
                diagnosis="scrolled_out",
                reasoning_brief="Target may be below the current fold; scroll down to inspect.",
                status="execute_action",
                found=True,
                next_action=ReasonerNextAction(
                    tool="scroll", scroll_direction="down", scroll_amount=4
                ),
            )

        # 5. Backtrack if inside a sub-panel with a Back button
        back_node = next(
            (n for n in inp.ui_tree if n.name and "back" in n.name.lower() and n.is_enabled),
            None,
        )
        last_was_back = bool(inp.action_history and inp.action_history[-1].tool == "go_back")
        back_attempts = sum(1 for h in inp.action_history if h.tool == "go_back")
        if back_node and not last_was_back and back_attempts < 2:
            return ReasonerOutput(
                diagnosis="wrong_subtree",
                reasoning_brief=f"Current panel lacks the target; click '{back_node.name}' to go back.",
                status="go_back",
                found=True,
                next_action=ReasonerNextAction(
                    tool="go_back",
                    target_queries=[back_node.name, "Back"],
                ),
            )

        # 6. Exhausted -> fail cleanly
        return ReasonerOutput(
            diagnosis="impossible",
            reasoning_brief="No matching control, menu, or alternate label remains on screen.",
            status="not_found",
            found=False,
            next_action=ReasonerNextAction(tool="none"),
        )


def build_reasoner(
    backend: str = "heuristic_fallback",
    gguf_path: str | Path = "models/sky_high_reasoning-q4_k_m.gguf",
    ollama_model: str = "sky_high_reasoning",
    ollama_url: str = "http://localhost:11434/api/chat",
) -> ReasonerClient:
    """Factory that loads the requested local Reasoner backend."""
    if backend == "llama_cpp":
        if not Path(gguf_path).exists():
            raise FileNotFoundError(f"GGUF model not found at {gguf_path}")
        return LlamaCppReasoner(model_path=gguf_path)
    if backend == "ollama":
        return OllamaReasoner(model=ollama_model, url=ollama_url)
    return HeuristicReasoner()
