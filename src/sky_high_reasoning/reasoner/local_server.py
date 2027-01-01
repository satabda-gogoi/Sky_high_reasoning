"""Local llama-server launcher for Qwen3-VL-2B GGUF + mmproj (for capable hardware)."""

from __future__ import annotations

import shutil
import subprocess
import time
import urllib.request
from pathlib import Path


def find_llama_server(extra_dirs: tuple[str | Path, ...] = ("tools/llama.cpp",)) -> Path | None:
    """Locate llama-server executable on PATH or under tools/llama.cpp."""
    on_path = shutil.which("llama-server") or shutil.which("llama-server.exe")
    if on_path:
        return Path(on_path)
    for base in extra_dirs:
        p = Path(base)
        if not p.exists():
            continue
        for candidate in (p / "llama-server.exe", p / "llama-server"):
            if candidate.exists():
                return candidate
        for found in p.rglob("llama-server*"):
            if found.is_file() and found.suffix in ("", ".exe"):
                return found
    return None


def build_llama_server_command(
    server_exe: str | Path,
    gguf_path: str | Path,
    mmproj_path: str | Path,
    host: str = "127.0.0.1",
    port: int = 8081,
    ctx_size: int = 4096,
    n_gpu_layers: int = 99,
) -> list[str]:
    """Build llama-server CLI command with --mmproj and --jinja for Qwen3-VL."""
    return [
        str(server_exe),
        "-m",
        str(gguf_path),
        "--mmproj",
        str(mmproj_path),
        "--jinja",
        "-c",
        str(ctx_size),
        "-ngl",
        str(n_gpu_layers),
        "--host",
        host,
        "--port",
        str(port),
    ]


def is_server_healthy(base_url: str = "http://127.0.0.1:8081", timeout: float = 1.5) -> bool:
    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/health", timeout=timeout) as resp:
            return resp.status == 200
    except Exception:
        return False


class LlamaServerManager:
    """Manages an on-demand llama-server subprocess for GGUF+mmproj Vision inference."""

    def __init__(
        self,
        gguf_path: str | Path = "models/Qwen3-VL-2B-Instruct.Q4_K_M.gguf",
        mmproj_path: str | Path = "models/mmproj-Qwen3-VL-2B-Instruct.F16.gguf",
        host: str = "127.0.0.1",
        port: int = 8081,
        ctx_size: int = 4096,
        n_gpu_layers: int = 99,
    ) -> None:
        self.gguf_path = Path(gguf_path)
        self.mmproj_path = Path(mmproj_path)
        self.host = host
        self.port = port
        self.ctx_size = ctx_size
        self.n_gpu_layers = n_gpu_layers
        self.base_url = f"http://{host}:{port}"
        self._proc: subprocess.Popen | None = None

    def ensure_running(self, startup_timeout: float = 45.0) -> str:
        if is_server_healthy(self.base_url):
            return self.base_url
        exe = find_llama_server()
        if exe is None:
            raise FileNotFoundError(
                "llama-server executable not found on PATH or in tools/llama.cpp. "
                "Install llama.cpp or use openai_vision with Colab vLLM."
            )
        if not self.gguf_path.exists():
            raise FileNotFoundError(f"GGUF file not found: {self.gguf_path}")
        if not self.mmproj_path.exists():
            raise FileNotFoundError(f"mmproj file not found: {self.mmproj_path}")

        cmd = build_llama_server_command(
            exe,
            self.gguf_path,
            self.mmproj_path,
            host=self.host,
            port=self.port,
            ctx_size=self.ctx_size,
            n_gpu_layers=self.n_gpu_layers,
        )
        self._proc = subprocess.Popen(
            cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        deadline = time.time() + startup_timeout
        while time.time() < deadline:
            if is_server_healthy(self.base_url):
                return self.base_url
            if self._proc.poll() is not None:
                raise RuntimeError(f"llama-server exited early with code {self._proc.returncode}")
            time.sleep(0.5)
        raise TimeoutError(f"llama-server did not become healthy within {startup_timeout}s")

    def stop(self) -> None:
        if self._proc is not None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5.0)
            except Exception:
                self._proc.kill()
            self._proc = None
