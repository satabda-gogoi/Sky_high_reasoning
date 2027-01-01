"""Mocked unit tests for Modelfile and local llama-server VLM wiring (no heavy local model run)."""

from pathlib import Path
from unittest.mock import patch

from sky_high_reasoning.reasoner.inference import LlamaServerVisionReasoner, build_reasoner
from sky_high_reasoning.reasoner.local_server import (
    LlamaServerManager,
    build_llama_server_command,
)


def test_modelfile_references_downloaded_ggufs():
    mf = Path("models/Modelfile").read_text(encoding="utf-8")
    assert "Qwen3-VL-2B-Instruct.Q4_K_M.gguf" in mf
    assert "mmproj-Qwen3-VL-2B-Instruct.F16.gguf" in mf


def test_build_llama_server_command_includes_mmproj_and_jinja():
    cmd = build_llama_server_command(
        "llama-server.exe",
        "models/Qwen3-VL-2B-Instruct.Q4_K_M.gguf",
        "models/mmproj-Qwen3-VL-2B-Instruct.F16.gguf",
        port=8081,
    )
    assert "--mmproj" in cmd
    assert "--jinja" in cmd
    assert "8081" in cmd


def test_build_reasoner_llama_server_vision_mocked():
    with patch.object(LlamaServerManager, "ensure_running", return_value="http://127.0.0.1:8081"):
        client = build_reasoner("llama_server_vision")
    assert isinstance(client, LlamaServerVisionReasoner)
