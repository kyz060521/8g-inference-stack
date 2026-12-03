"""Streaming HTTP client for Ollama /api/chat with per-chunk timestamps.

The client is deliberately dumb: it measures arrival times and nothing else.
All semantic timing (eval_count, prompt_eval_duration) comes from the server's
final chunk, so the two sources can be cross-checked.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

import httpx


@dataclass
class RequestResult:
    ok: bool
    started_at: float                     # perf_counter at send
    ttft_s: float | None = None
    e2e_s: float = 0.0
    n_chunks: int = 0
    itl_s: list[float] = field(default_factory=list)
    server: dict = field(default_factory=dict)
    text: str = ""
    error: str | None = None

    @property
    def output_tokens(self) -> int:
        return int(self.server.get("eval_count", 0) or 0)

    @property
    def server_decode_tps(self) -> float:
        dur = float(self.server.get("eval_duration", 0) or 0) / 1e9
        return self.output_tokens / dur if dur > 0 else 0.0


async def chat_stream(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    prompt: str,
    *,
    num_predict: int = 128,
    num_ctx: int = 4096,
    temperature: float = 0.0,
    seed: int = 42,
    keep_alive: str = "15m",
    timeout_s: float = 300.0,
) -> RequestResult:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "keep_alive": keep_alive,
        "options": {
            "num_predict": num_predict,
            "num_ctx": num_ctx,
            "temperature": temperature,
            "top_p": 1.0,
            "seed": seed,
        },
    }
    t0 = time.perf_counter()
    first: float | None = None
    last = t0
    stamps: list[float] = []
    pieces: list[str] = []
    final: dict = {}

    try:
        async with client.stream(
            "POST", f"{base_url}/api/chat", json=body, timeout=timeout_s
        ) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line:
                    continue
                obj = json.loads(line)
                if obj.get("error"):
                    raise RuntimeError(obj["error"])
                piece = (obj.get("message") or {}).get("content", "")
                if piece:
                    now = time.perf_counter()
                    if first is None:
                        first = now
                    stamps.append(now)
                    pieces.append(piece)
                if obj.get("done"):
                    final = obj
                    break
        last = stamps[-1] if stamps else time.perf_counter()
        itl = [b - a for a, b in zip(stamps, stamps[1:])]
        return RequestResult(
            ok=True,
            started_at=t0,
            ttft_s=(first - t0) if first is not None else None,
            e2e_s=time.perf_counter() - t0,
            n_chunks=len(stamps),
            itl_s=itl,
            server={
                k: final.get(k)
                for k in (
                    "total_duration",
                    "load_duration",
                    "prompt_eval_count",
                    "prompt_eval_duration",
                    "eval_count",
                    "eval_duration",
                )
            },
            text="".join(pieces),
        )
    except Exception as exc:  # noqa: BLE001 - a failed cell must not kill the run
        return RequestResult(
            ok=False,
            started_at=t0,
            e2e_s=time.perf_counter() - t0,
            error=f"{type(exc).__name__}: {exc}",
        )


def new_client(limit: int = 64, timeout_s: float = 300.0) -> httpx.AsyncClient:
    # trust_env=False is required: httpx reads the Windows registry proxy and,
    # unlike urllib, does not honour the "<local>" bypass list, so every
    # localhost call would otherwise be routed to the system proxy and 502.
    return httpx.AsyncClient(
        limits=httpx.Limits(max_connections=limit, max_keepalive_connections=limit),
        timeout=httpx.Timeout(timeout_s, connect=10.0),
        headers={"Content-Type": "application/json"},
        trust_env=False,
    )
