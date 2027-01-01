"""Local Reasoner SLM prompt builder and inference engine."""

from .inference import (
    HeuristicReasoner,
    LlamaCppReasoner,
    LlamaServerVisionReasoner,
    OllamaReasoner,
    OllamaVisionReasoner,
    OpenAIVisionReasoner,
    ReasonerClient,
    build_reasoner,
)
from .local_server import (
    LlamaServerManager,
    build_llama_server_command,
    find_llama_server,
)
from .prompt_builder import (
    REASONER_SYSTEM_PROMPT,
    build_vlm_messages,
    format_reasoner_prompt,
)

__all__ = [
    "HeuristicReasoner",
    "LlamaCppReasoner",
    "LlamaServerManager",
    "LlamaServerVisionReasoner",
    "OllamaReasoner",
    "OllamaVisionReasoner",
    "OpenAIVisionReasoner",
    "REASONER_SYSTEM_PROMPT",
    "ReasonerClient",
    "build_llama_server_command",
    "build_reasoner",
    "build_vlm_messages",
    "find_llama_server",
    "format_reasoner_prompt",
]
