"""Two-phase SLO load test against the live gateway, for Prometheus/Grafana.

Phase 1 (steady): 30 s at concurrency 1  -> clean baseline series
Phase 2 (saturated): 30 s at concurrency 4 with a 3-slot limit -> queue builds up
Phase 3 (burst): 20 requests at once -> admission control returns 429

Client-side numbers are recorded too, so the Prometheus histogram can be checked
against what the client actually saw.

  python -m serve.slo_load --url http://127.0.0.1:8000 --run-id live1
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import json
import time
from pathlib import Path

import httpx


async def one(client: httpx.AsyncClient, url: str, i: int, max_tokens: int) -> dict:
    body = {
        "model": "qwen25-15b-q4km",
        "stream": True,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": f"请求 {i}：用一百字说明推理服务的排队与背压"}],
    }
    t0 = time.perf_counter()
    first = None
    n_chunks = 0
    try:
        async with client.stream("POST", f"{url}/v1/chat/completions", json=body) as r:
            if r.status_code != 200:
                await r.aread()
                return {"status": r.status_code, "ttft": None, "dur": time.perf_counter() - t0,
                        "chunks": 0}
            async for line in r.aiter_lines():
                if line.startswith("data:") and "delta" in line and '"content"' in line:
                    if first is None:
                        first = time.perf_counter()
                    n_chunks += 1
        return {"status": 200, "ttft": (first - t0) if first else None,
                "dur": time.perf_counter() - t0, "chunks": n_chunks}
    except Exception as exc:  # noqa: BLE001
        return {"status": -1, "error": str(exc)[:120], "ttft": None,
                "dur": time.perf_counter() - t0, "chunks": 0}


def pct(xs, q):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    pos = (len(xs) - 1) * q / 100
    lo, hi = int(pos), min(int(pos) + 1, len(xs) - 1)
    return round((xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)) * 1000, 1)


async def phase(client, url, concurrency: int, duration_s: float, max_tokens: int) -> list[dict]:
    end = time.perf_counter() + duration_s
    out: list[dict] = []

    async def worker(w: int) -> None:
        i = w
        while time.perf_counter() < end:
            out.append(await one(client, url, i, max_tokens))
            i += concurrency

    await asyncio.gather(*(worker(w) for w in range(concurrency)))
    return out


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--run-id", default="live")
    ap.add_argument("--out", default="results/slo_live.json")
    args = ap.parse_args()

    limits = httpx.Limits(max_connections=64)
    async with httpx.AsyncClient(limits=limits, timeout=httpx.Timeout(120), trust_env=False) as c:
        print("[phase1] steady concurrency=1 for 30s", flush=True)
        steady = await phase(c, args.url, 1, 30, 64)

        print("[phase2] saturated concurrency=4 for 30s", flush=True)
        sat = await phase(c, args.url, 4, 30, 64)

        print("[phase3] burst 20 at once", flush=True)
        burst = await asyncio.gather(*(one(c, args.url, 1000 + i, 128) for i in range(20)))

    def summarise(name: str, rows: list[dict]) -> dict:
        ok = [r for r in rows if r["status"] == 200]
        ttft = [r["ttft"] for r in ok if r["ttft"] is not None]
        return {
            "phase": name, "n": len(rows), "ok": len(ok),
            "rejected": sum(1 for r in rows if r["status"] == 429),
            "ttft_p50_ms": pct(ttft, 50), "ttft_p95_ms": pct(ttft, 95),
            "dur_p50_ms": pct([r["dur"] for r in ok], 50),
        }

    summary = [summarise("steady(c=1)", steady), summarise("saturated(c=4)", sat),
               summarise("burst(20)", burst)]
    payload = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "summary": summary}
    Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    for s in summary:
        print(f"  {s['phase']:<16} n={s['n']:<4} ok={s['ok']:<4} 429={s['rejected']:<3} "
              f"ttft_p50={s['ttft_p50_ms']} ttft_p95={s['ttft_p95_ms']} dur_p50={s['dur_p50_ms']}")
    print(f"[write] {args.out}")


if __name__ == "__main__":
    asyncio.run(main())
