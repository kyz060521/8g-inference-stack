"""Measure TTFT with the same protocol as bench.stability (forced 64 tokens).

Non-streaming requests cannot reveal TTFT, so this opens a stream and times the
first content chunk. 5 reps per concurrency, median + range.

  wsl -d vllm -- /opt/vllm/bin/python -m bench.ttft_probe --base-url ... --model ...
"""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "tables" / "ttft.json"


async def one(ac: httpx.AsyncClient, base: str, model: str, i: int, max_tokens: int) -> float:
    t0 = time.perf_counter()
    async with ac.stream("POST", f"{base}/v1/chat/completions", json={
        "model": model,
        "messages": [{"role": "user", "content": f"计算 {i} + {i} 的值。只输出数字结果。"}],
        "max_tokens": max_tokens, "temperature": 0, "ignore_eos": True, "stream": True,
    }) as r:
        async for line in r.aiter_lines():
            if line.startswith("data: ") and line[6:].strip() != "[DONE]":
                try:
                    j = json.loads(line[6:])
                except json.JSONDecodeError:
                    continue
                if j["choices"][0].get("delta", {}).get("content"):
                    return (time.perf_counter() - t0) * 1000
    return float("nan")


async def run(conc: int, reps: int, base: str, model: str, max_tokens: int) -> dict:
    samples = []
    async with httpx.AsyncClient(timeout=180, trust_env=False) as ac:
        # warmup
        await asyncio.gather(*[one(ac, base, model, 0, 8) for _ in range(4)])
        for _ in range(reps):
            t0 = time.perf_counter()
            await asyncio.gather(*[one(ac, base, model, i, max_tokens) for i in range(conc)])
            samples.append(time.perf_counter() - t0)
    # per-request TTFT is what we want; gather() collapses them, so re-measure singly
    return {"wall_s": statistics.median(samples)}


async def single_ttfts(conc: int, reps: int, base: str, model: str, max_tokens: int) -> list[float]:
    out = []
    async with httpx.AsyncClient(timeout=180, trust_env=False) as ac:
        await asyncio.gather(*[one(ac, base, model, 0, 16) for _ in range(4)])
        for _ in range(reps):
            vals = await asyncio.gather(*[one(ac, base, model, i, max_tokens) for i in range(conc)])
            out.append(statistics.median([v for v in vals if v == v]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 8])
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--max-tokens", type=int, default=64)
    args = ap.parse_args()

    base = args.base_url.rstrip("/")
    res = {}
    for conc in args.concurrency:
        vals = asyncio.run(single_ttfts(conc, args.reps, base, args.model, args.max_tokens))
        res[f"c{conc}"] = {"ttft_median_ms": round(statistics.median(vals), 1),
                           "ttft_min_ms": round(min(vals), 1),
                           "ttft_max_ms": round(max(vals), 1)}
        print(f"  c={conc}: TTFT median {res[f'c{conc}']['ttft_median_ms']} ms "
              f"[{res[f'c{conc}']['ttft_min_ms']}–{res[f'c{conc}']['ttft_max_ms']}]", flush=True)

    prev = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    prev[args.model] = {**res, "protocol": "forced 64 tokens, ignore_eos, 5 reps, median",
                        "concurrency": args.concurrency}
    OUT.write_text(json.dumps(prev, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[write] {OUT}")


if __name__ == "__main__":
    main()
