"""OpenAI-compatible streaming client (vLLM, TGI, SGLang, any /v1 server).

Same return contract as bench.client.chat_stream so the runner can swap backends
with a single flag. The difference: vLLM does not report server-side timing, so
prompt_eval/eval durations are estimated from the client-side stream and the
server-reported usage, and that limitation is recorded in the result.
"""
from __future__ import annotations

import json
import time

import httpx

from .client import RequestResult
from .http import get as http_get


async def chat_stream_openai(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    prompt: str,
    *,
    num_predict: int = 128,
    num_ctx: int | None = None,
    temperature: float = 0.0,
    seed: int = 42,
    keep_alive: str | None = None,
    timeout_s: float = 300.0,
) -> RequestResult:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "max_tokens": num_predict,
        "temperature": temperature,
        "top_p": 1.0,
        "stream_options": {"include_usage": True},
    }
    if seed is not None:
        body["seed"] = seed

    t0 = time.perf_counter()
    first: float | None = None
    stamps: list[float] = []
    pieces: list[str] = []
    usage: dict = {}

    try:
        async with client.stream(
            "POST", f"{base_url}/v1/chat/completions", json=body, timeout=timeout_s
        ) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data in ("", "[DONE]"):
                    if data == "[DONE]":
                        break
                    continue
                obj = json.loads(data)
                if obj.get("error"):
                    raise RuntimeError(str(obj["error"]))
                choices = obj.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    piece = delta.get("content") or ""
                    if piece:
                        now = time.perf_counter()
                        if first is None:
                            first = now
                        stamps.append(now)
                        pieces.append(piece)
                if obj.get("usage"):
                    usage = obj["usage"]

        e2e = time.perf_counter() - t0
        itl = [b - a for a, b in zip(stamps, stamps[1:])]
        out_tokens = int(usage.get("completion_tokens", len(pieces)) or len(pieces))
        in_tokens = int(usage.get("prompt_tokens", 0) or 0)
        # best-effort server-equivalent timing: time from first token to last
        decode_s = (stamps[-1] - stamps[0]) if len(stamps) >= 2 else max(e2e - (first - t0 if first else 0), 1e-6)
        return RequestResult(
            ok=True,
            started_at=t0,
            ttft_s=(first - t0) if first is not None else None,
            e2e_s=e2e,
            n_chunks=len(stamps),
            itl_s=itl,
            server={
                "prompt_eval_count": in_tokens,
                "eval_count": out_tokens,
                "prompt_eval_duration": None,   # not reported by vLLM
                "eval_duration": int(decode_s * 1e9) if out_tokens else None,
                "load_duration": None,
                "total_duration": int(e2e * 1e9),
            },
            text="".join(pieces),
        )
    except Exception as exc:  # noqa: BLE001
        return RequestResult(
            ok=False,
            started_at=t0,
            e2e_s=time.perf_counter() - t0,
            error=f"{type(exc).__name__}: {exc}",
        )


async def wait_ready(base_url: str, timeout_s: float = 900.0) -> dict:
    """Block until the OpenAI server answers /v1/models (vLLM loads for a while)."""
    deadline = time.time() + timeout_s
    last = ""
    while time.time() < deadline:
        try:
            r = http_get(f"{base_url}/v1/models", timeout=5.0)
            if r.status_code == 200:
                return r.json()
            last = f"HTTP {r.status_code}"
        except Exception as exc:  # noqa: BLE001
            last = str(exc)
        time.sleep(2.0)
    raise TimeoutError(f"{base_url} not ready in {timeout_s}s: {last}")
