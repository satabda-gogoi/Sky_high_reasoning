"""Local Reasoner SLM prompt builder and inference engine."""

from .prompt_builder import REASONER_SYSTEM_PROMPT, format_reasoner_prompt

__all__ = [
    "REASONER_SYSTEM_PROMPT",
    "format_reasoner_prompt",
]
