"""Smoke test for the release artifact: serve it, measure it, prove it works.

Measures, against a live OpenAI-compatible endpoint:
  - TTFT (time to first streamed token)
  - TPOT (per-output-token time after the first)
  - aggregate output throughput at concurrency 1 and N

  python -m bench.serve_smoke --base-url http://127.0.0.1:8010 --concurrency 1 4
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
OUT = ROOT / "results" / "tables" / "release_smoke.json"

PROMPT = "把这句话改写成一句更简短的说明：页式注意力通过块表把逻辑地址映射到物理块，从而消除显存碎片。"


async def one(client: httpx.AsyncClient, url: str, model: str, max_tokens: int) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
    }
    t0 = time.perf_counter()
    ttft = None
    n_tok = 0
    async with client.stream("POST", url, json=payload) as r:
        r.raise_for_status()
        async for line in r.aiter_lines():
            if not line.startswith("data: "):
                continue
            data = line[6:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue
            delta = obj["choices"][0]["delta"].get("content") or ""
            if delta:
                if ttft is None:
                    ttft = time.perf_counter() - t0
                n_tok += 1
    t1 = time.perf_counter()
    tpot = (t1 - t0 - (ttft or 0)) / max(1, n_tok - 1)
    return {"ttft_ms": (ttft or 0) * 1000, "e2e_s": t1 - t0, "tokens": n_tok,
            "tpot_ms": tpot * 1000}


async def main_async(args) -> None:
    url = f"{args.base_url.rstrip('/')}/v1/chat/completions"
    model = args.model
    async with httpx.AsyncClient(timeout=300, trust_env=False) as client:
        # warmup
        await one(client, url, model, 8)
        out = {}
        for conc in args.concurrency:
            if conc == 1:
                rs = []
                t0 = time.perf_counter()
                for _ in range(args.reps):
                    rs.append(await one(client, url, model, args.max_tokens))
            else:
                t0 = time.perf_counter()
                rs = await asyncio.gather(*[one(client, url, model, args.max_tokens)
                                            for _ in range(conc)])
            wall = time.perf_counter() - t0
            toks = sum(r["tokens"] for r in rs)
            out[f"c{conc}"] = {
                "requests": len(rs),
                "ttft_p50_ms": round(statistics.median(r["ttft_ms"] for r in rs), 1),
                "ttft_max_ms": round(max(r["ttft_ms"] for r in rs), 1),
                "tpot_p50_ms": round(statistics.median(r["tpot_ms"] for r in rs), 2),
                "agg_out_tps": round(toks / wall, 1),
                "tokens": toks,
            }
            print(conc, json.dumps(out[f"c{conc}"], ensure_ascii=False), flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[write] {OUT}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8010")
    ap.add_argument("--model", default="qwen25-0.5b-distill-v1")
    ap.add_argument("--concurrency", nargs="+", type=int, default=[1, 4])
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--reps", type=int, default=3)
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
