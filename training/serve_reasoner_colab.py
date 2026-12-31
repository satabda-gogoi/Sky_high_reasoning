"""Colab / GPU FastAPI proxy exposing OpenAI-compatible /v1/chat/completions for Sky_high_reasoning."""

from __future__ import annotations

import argparse
import json
import os
import secrets
import urllib.request

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse


def create_app(vllm_url: str, token: str) -> FastAPI:
    app = FastAPI(title="Sky_high_reasoning VLM Server")

    def _auth(authorization: str = Header(default="")) -> None:
        if token and authorization != f"Bearer {token}":
            raise HTTPException(status_code=401, detail="Invalid bearer token")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/chat/completions", dependencies=[Depends(_auth)])
    def chat_completions(payload: dict) -> JSONResponse:
        req = urllib.request.Request(
            f"{vllm_url.rstrip('/')}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60.0) as resp:
            return JSONResponse(json.loads(resp.read().decode("utf-8")))

    return app


def main() -> None:
    import uvicorn  # type: ignore

    parser = argparse.ArgumentParser(description="Serve Sky_high_reasoning VLM proxy over FastAPI")
    parser.add_argument("--vllm-url", default="http://127.0.0.1:8000")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--token", default=os.environ.get("SKY_REASON_TOKEN", ""))
    args = parser.parse_args()

    tok = args.token or secrets.token_urlsafe(24)
    print(f"SKY_HIGH_REASONING_TOKEN={tok}", flush=True)
    uvicorn.run(create_app(args.vllm_url, tok), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
