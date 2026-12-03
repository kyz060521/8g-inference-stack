"""Burst load against the gateway, to exercise admission control.

  python -m serve.load_test --url http://127.0.0.1:8000 --requests 24 --concurrency 24
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import time

import httpx


async def one(client: httpx.AsyncClient, url: str, i: int) -> int:
    body = {
        "model": "qwen25-15b-q4km",
        "stream": False,
        "max_tokens": 128,
        "messages": [{"role": "user", "content": f"请求 {i}：用一百字说明推理服务中排队与背压的关系"}],
    }
    try:
        r = await client.post(f"{url}/v1/chat/completions", json=body, timeout=120)
        return r.status_code
    except Exception:
        return -1


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--requests", type=int, default=24)
    ap.add_argument("--concurrency", type=int, default=24)
    args = ap.parse_args()

    # trust_env=False: the Windows registry proxy must not intercept localhost
    limits = httpx.Limits(max_connections=args.concurrency)
    async with httpx.AsyncClient(limits=limits, timeout=httpx.Timeout(120), trust_env=False) as c:
        t0 = time.perf_counter()
        sem = asyncio.Semaphore(args.concurrency)

        async def guarded(i: int) -> int:
            async with sem:
                return await one(c, args.url, i)

        codes = await asyncio.gather(*(guarded(i) for i in range(args.requests)))
        dt = time.perf_counter() - t0

    hist = collections.Counter(codes)
    print(f"burst: {args.requests} requests in {dt:.2f}s -> {dict(hist)}")
    ok = hist.get(200, 0)
    print(f"accepted={ok} rejected={args.requests - ok} "
          f"(429 means admission control engaged)")


if __name__ == "__main__":
    asyncio.run(main())
