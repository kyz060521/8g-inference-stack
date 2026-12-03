"""OpenAI-compatible inference gateway with admission control and metrics.

Why a gateway at all: the JD's "服务化与可观测" line asks for rate limiting,
timeouts, backpressure and SLO metrics that a bare model server does not give
you. This sits in front of Ollama (llama.cpp) or vLLM and stays engine-agnostic.

Endpoints
  POST /v1/chat/completions   OpenAI-compatible, streaming (SSE) and non-streaming
  GET  /v1/models
  GET  /metrics               Prometheus exposition
  GET  /healthz, /readyz

Environment
  UPSTREAM_BASE_URL   default http://127.0.0.1:11434
  UPSTREAM_KIND       ollama | openai        (default ollama)
  UPSTREAM_MODEL      model tag passed upstream (default qwen2.5:7b)
  SERVED_MODEL_NAME   alias exposed to clients (default same as upstream)
  MAX_CONCURRENCY     simultaneous upstream requests (default 4)
  MAX_QUEUE           waiting requests before 429 (default 32)
  QUEUE_TIMEOUT_S     max wait in queue (default 30)
  REQUEST_TIMEOUT_S   upstream request timeout (default 300)
"""
from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import AsyncIterator

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

UPSTREAM_BASE_URL = os.environ.get("UPSTREAM_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
UPSTREAM_KIND = os.environ.get("UPSTREAM_KIND", "ollama").lower()
UPSTREAM_MODEL = os.environ.get("UPSTREAM_MODEL", "qwen2.5:7b")
SERVED_MODEL_NAME = os.environ.get("SERVED_MODEL_NAME", UPSTREAM_MODEL)
MAX_CONCURRENCY = int(os.environ.get("MAX_CONCURRENCY", "4"))
MAX_QUEUE = int(os.environ.get("MAX_QUEUE", "32"))
QUEUE_TIMEOUT_S = float(os.environ.get("QUEUE_TIMEOUT_S", "30"))
REQUEST_TIMEOUT_S = float(os.environ.get("REQUEST_TIMEOUT_S", "300"))

TTFT = Histogram(
    "llm_ttft_seconds", "Time to first token as seen by the gateway",
    buckets=(0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 2, 3, 5, 8, 13, 21, 34),
)
ITL = Histogram(
    "llm_itl_seconds", "Inter-token latency as seen by the gateway",
    buckets=(0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.13, 0.21, 0.34, 0.55),
)
E2E = Histogram(
    "llm_e2e_seconds", "End-to-end request latency",
    buckets=(0.1, 0.25, 0.5, 1, 2, 4, 8, 15, 30, 60),
)
REQUESTS = Counter("llm_requests_total", "Requests by outcome", ["status", "stream"])
TOKENS = Counter("llm_tokens_total", "Tokens by kind", ["kind"])
INFLIGHT = Gauge("llm_inflight_requests", "Requests currently talking to upstream")
QUEUE_DEPTH = Gauge("llm_queue_depth", "Requests waiting for a concurrency slot")
REJECTED = Counter("llm_rejected_total", "Requests rejected by admission control", ["reason"])
UPSTREAM_ERRORS = Counter("llm_upstream_errors_total", "Upstream failures", ["kind"])
PROMPT_TOKENS = Histogram(
    "llm_prompt_tokens", "Prompt size in tokens",
    buckets=(32, 64, 128, 256, 512, 1024, 2048, 4096, 8192),
)


class Admission:
    """Bounded concurrency with a bounded waiting room (backpressure).

    Important: for streaming responses the slot must be held until the stream is
    finished, not until the response object is returned. Acquire/release are split
    for that reason; `slot()` is the convenience form for non-streaming calls.
    """

    def __init__(self, max_concurrency: int, max_queue: int, queue_timeout: float):
        self.sem = asyncio.Semaphore(max_concurrency)
        self.max_queue = max_queue
        self.queue_timeout = queue_timeout
        self.waiting = 0

    async def acquire(self) -> None:
        if self.waiting >= self.max_queue:
            REJECTED.labels(reason="queue_full").inc()
            raise TooManyRequests("queue_full")
        self.waiting += 1
        QUEUE_DEPTH.set(self.waiting)
        try:
            try:
                await asyncio.wait_for(self.sem.acquire(), timeout=self.queue_timeout)
            except asyncio.TimeoutError:
                REJECTED.labels(reason="queue_timeout").inc()
                raise TooManyRequests("queue_timeout")
        finally:
            self.waiting -= 1
            QUEUE_DEPTH.set(self.waiting)
        INFLIGHT.inc()

    def release(self) -> None:
        INFLIGHT.dec()
        self.sem.release()

    @asynccontextmanager
    async def slot(self):
        await self.acquire()
        try:
            yield
        finally:
            self.release()


class TooManyRequests(Exception):
    pass


admission = Admission(MAX_CONCURRENCY, MAX_QUEUE, QUEUE_TIMEOUT_S)
client: httpx.AsyncClient | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global client
    client = httpx.AsyncClient(
        timeout=httpx.Timeout(REQUEST_TIMEOUT_S, connect=10.0),
        limits=httpx.Limits(max_connections=MAX_CONCURRENCY * 2),
        trust_env=False,  # system proxy must never intercept localhost
    )
    yield
    await client.aclose()


app = FastAPI(title="llm-inference-gateway", lifespan=lifespan)


def _log(event: str, **fields) -> None:
    print(json.dumps({"ts": round(time.time(), 3), "event": event, **fields},
                     ensure_ascii=False), flush=True)


@app.get("/healthz")
async def healthz():
    return {"status": "ok"}


@app.get("/readyz")
async def readyz():
    try:
        r = await client.get(f"{UPSTREAM_BASE_URL}/api/version", timeout=3.0) \
            if UPSTREAM_KIND == "ollama" else await client.get(f"{UPSTREAM_BASE_URL}/v1/models", timeout=3.0)
        return {"status": "ready" if r.status_code == 200 else "degraded",
                "upstream": UPSTREAM_BASE_URL, "kind": UPSTREAM_KIND}
    except Exception as exc:  # noqa: BLE001
        return JSONResponse(status_code=503, content={"status": "unavailable", "error": str(exc)})


@app.get("/v1/models")
async def models():
    return {"object": "list", "data": [{
        "id": SERVED_MODEL_NAME, "object": "model", "created": int(time.time()),
        "owned_by": "local", "meta": {"upstream": UPSTREAM_BASE_URL, "kind": UPSTREAM_KIND},
    }]}


@app.get("/metrics")
async def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


def _upstream_body(payload: dict, stream: bool) -> dict:
    messages = payload.get("messages") or [{"role": "user", "content": payload.get("prompt", "")}]
    max_tokens = payload.get("max_tokens") or payload.get("num_predict") or 256
    temperature = payload.get("temperature", 0.0)
    seed = payload.get("seed", 42)
    if UPSTREAM_KIND == "ollama":
        return {
            "model": UPSTREAM_MODEL,
            "messages": messages,
            "stream": stream,
            "keep_alive": "30m",
            "options": {
                "num_predict": max_tokens,
                "temperature": temperature,
                "seed": seed,
                "top_p": payload.get("top_p", 1.0),
            },
        }
    return {
        "model": UPSTREAM_MODEL,
        "messages": messages,
        "stream": stream,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "stream_options": {"include_usage": True},
    }


def _sse(obj: dict) -> bytes:
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode()


async def _stream_ollama(payload: dict, req_id: str) -> AsyncIterator[bytes]:
    body = _upstream_body(payload, True)
    t0 = time.perf_counter()
    first: float | None = None
    last = t0
    n_out = 0
    async with client.stream("POST", f"{UPSTREAM_BASE_URL}/api/chat", json=body) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line:
                continue
            obj = json.loads(line)
            piece = (obj.get("message") or {}).get("content", "")
            if piece:
                now = time.perf_counter()
                if first is None:
                    first = now
                    TTFT.observe(now - t0)
                else:
                    ITL.observe(now - last)
                last = now
                n_out += 1
                yield _sse({"id": req_id, "object": "chat.completion.chunk",
                            "model": SERVED_MODEL_NAME,
                            "choices": [{"index": 0, "delta": {"content": piece},
                                         "finish_reason": None}]})
            if obj.get("done"):
                usage = {
                    "prompt_tokens": obj.get("prompt_eval_count", 0),
                    "completion_tokens": obj.get("eval_count", n_out),
                    "total_tokens": (obj.get("prompt_eval_count", 0) or 0) + (obj.get("eval_count", 0) or 0),
                }
                PROMPT_TOKENS.observe(usage["prompt_tokens"])
                TOKENS.labels(kind="prompt").inc(usage["prompt_tokens"])
                TOKENS.labels(kind="completion").inc(usage["completion_tokens"])
                E2E.observe(time.perf_counter() - t0)
                yield _sse({"id": req_id, "object": "chat.completion.chunk",
                            "model": SERVED_MODEL_NAME,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": obj.get("done_reason", "stop")}],
                            "usage": usage})
    yield b"data: [DONE]\n\n"


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    payload = await request.json()
    stream = bool(payload.get("stream", True))
    req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    t0 = time.perf_counter()

    try:
        await admission.acquire()
    except TooManyRequests as exc:
        REQUESTS.labels(status="rejected", stream=str(stream)).inc()
        _log("rejected", req_id=req_id, reason=str(exc))
        return JSONResponse(status_code=429, content={
            "error": {"message": f"admission control: {exc}", "type": "rate_limit_error"}})

    handoff = False
    try:
        if stream:
            inner = _stream_ollama(payload, req_id) if UPSTREAM_KIND == "ollama" else _stream_openai(payload, req_id)

            async def guarded():
                # the slot is held for the whole stream, not just until headers are sent
                try:
                    async for chunk in inner:
                        yield chunk
                finally:
                    admission.release()

            handoff = True
            REQUESTS.labels(status="ok", stream="True").inc()
            _log("stream_start", req_id=req_id)
            return StreamingResponse(guarded(), media_type="text/event-stream",
                                     headers={"X-Request-ID": req_id,
                                              "Cache-Control": "no-cache"})
        res = await _complete(payload, req_id)
        REQUESTS.labels(status="ok", stream="False").inc()
        E2E.observe(time.perf_counter() - t0)
        return JSONResponse(content=res, headers={"X-Request-ID": req_id})
    except httpx.HTTPStatusError as exc:
        UPSTREAM_ERRORS.labels(kind=f"http_{exc.response.status_code}").inc()
        REQUESTS.labels(status="upstream_error", stream=str(stream)).inc()
        _log("upstream_error", req_id=req_id, code=exc.response.status_code)
        return JSONResponse(status_code=502, content={
            "error": {"message": f"upstream {exc.response.status_code}", "type": "upstream_error"}})
    except Exception as exc:  # noqa: BLE001
        UPSTREAM_ERRORS.labels(kind=type(exc).__name__).inc()
        REQUESTS.labels(status="error", stream=str(stream)).inc()
        _log("error", req_id=req_id, error=str(exc))
        return JSONResponse(status_code=500, content={"error": {"message": str(exc)}})
    finally:
        if not handoff:
            admission.release()


async def _complete(payload: dict, req_id: str) -> dict:
    body = _upstream_body(payload, False)
    if UPSTREAM_KIND == "ollama":
        r = await client.post(f"{UPSTREAM_BASE_URL}/api/chat", json=body)
        r.raise_for_status()
        d = r.json()
        text = (d.get("message") or {}).get("content", "")
        usage = {"prompt_tokens": d.get("prompt_eval_count", 0),
                 "completion_tokens": d.get("eval_count", 0),
                 "total_tokens": (d.get("prompt_eval_count", 0) or 0) + (d.get("eval_count", 0) or 0)}
        PROMPT_TOKENS.observe(usage["prompt_tokens"])
        TOKENS.labels(kind="prompt").inc(usage["prompt_tokens"])
        TOKENS.labels(kind="completion").inc(usage["completion_tokens"])
        return {"id": req_id, "object": "chat.completion", "model": SERVED_MODEL_NAME,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                             "finish_reason": d.get("done_reason", "stop")}],
                "usage": usage}
    r = await client.post(f"{UPSTREAM_BASE_URL}/v1/chat/completions", json=body)
    r.raise_for_status()
    d = r.json()
    usage = d.get("usage", {})
    PROMPT_TOKENS.observe(usage.get("prompt_tokens", 0))
    TOKENS.labels(kind="prompt").inc(usage.get("prompt_tokens", 0))
    TOKENS.labels(kind="completion").inc(usage.get("completion_tokens", 0))
    return d


async def _stream_openai(payload: dict, req_id: str) -> AsyncIterator[bytes]:
    body = _upstream_body(payload, True)
    t0 = time.perf_counter()
    first: float | None = None
    last = t0
    async with client.stream("POST", f"{UPSTREAM_BASE_URL}/v1/chat/completions", json=body) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data in ("", "[DONE]"):
                if data == "[DONE]":
                    break
                continue
            obj = json.loads(data)
            choices = obj.get("choices") or []
            piece = ""
            if choices:
                piece = (choices[0].get("delta") or {}).get("content") or ""
            if piece:
                now = time.perf_counter()
                if first is None:
                    first = now
                    TTFT.observe(now - t0)
                else:
                    ITL.observe(now - last)
                last = now
            if obj.get("usage"):
                usage = obj["usage"]
                TOKENS.labels(kind="prompt").inc(usage.get("prompt_tokens", 0))
                TOKENS.labels(kind="completion").inc(usage.get("completion_tokens", 0))
                PROMPT_TOKENS.observe(usage.get("prompt_tokens", 0))
            yield f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode()
    E2E.observe(time.perf_counter() - t0)
    yield b"data: [DONE]\n\n"


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", "8000")), log_level="warning")
