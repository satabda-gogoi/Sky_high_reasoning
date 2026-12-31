"""Local Reasoner SLM prompt builder and inference engine."""

from .inference import (
    HeuristicReasoner,
    LlamaCppReasoner,
    OllamaReasoner,
    ReasonerClient,
    build_reasoner,
)
from .prompt_builder import (
    REASONER_SYSTEM_PROMPT,
    build_vlm_messages,
    format_reasoner_prompt,
)

__all__ = [
    "HeuristicReasoner",
    "LlamaCppReasoner",
    "OllamaReasoner",
    "REASONER_SYSTEM_PROMPT",
    "ReasonerClient",
    "build_reasoner",
    "build_vlm_messages",
    "format_reasoner_prompt",
]
