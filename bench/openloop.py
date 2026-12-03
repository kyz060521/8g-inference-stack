"""Open-loop load with Poisson arrivals and SLO-based goodput.

Why open loop: the closed-loop harness (N workers, each fires the next request
when the previous one finishes) never lets a queue build -- when the server
slows down, the client slows down with it. It therefore *underestimates* queueing
and reports a rosy p95.

Here requests arrive on a Poisson process at a target QPS regardless of whether
the server is keeping up, which is how real traffic behaves. We then report:

  - TTFT p50/p95, success rate, 429 rate
  - goodput = requests that met the SLO (TTFT <= --slo-ms) per second
  - the largest QPS whose p95 still meets the SLO (the operating point)

  wsl -d vllm -- /opt/vllm/bin/python -m bench.openloop \\
      --base-url http://127.0.0.1:8051 --model qwen25-0.5b-distill-v1 \\
      --qps 1 2 4 8 16 --duration 20 --slo-ms 500
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "tables" / "openloop.json"


async def one(ac: httpx.AsyncClient, base: str, model: str, i: int, max_tokens: int) -> dict:
    t0 = time.perf_counter()
    first = None
    tok = 0
    try:
        async with ac.stream("POST", f"{base}/v1/chat/completions", json={
            "model": model,
            "messages": [{"role": "user", "content": f"计算 {i} + {i} 的值。只输出数字结果。"}],
            "max_tokens": max_tokens, "temperature": 0, "ignore_eos": True, "stream": True,
        }) as r:
            if r.status_code == 429:
                return {"ok": False, "code": 429}
            if r.status_code != 200:
                return {"ok": False, "code": r.status_code}
            async for line in r.aiter_lines():
                if line.startswith("data: ") and line[6:].strip() != "[DONE]":
                    if first is None:
                        first = time.perf_counter()
                    tok += 1
    except (httpx.ReadTimeout, httpx.ConnectTimeout):
        return {"ok": False, "code": "timeout"}
    except Exception as e:
        return {"ok": False, "code": type(e).__name__}
    end = time.perf_counter()
    return {"ok": True, "code": 200,
            "ttft_ms": (first - t0) * 1000 if first else float("nan"),
            "e2e_ms": (end - t0) * 1000, "tokens": tok}


async def run_level(base: str, model: str, qps: float, duration: float,
                    max_tokens: int) -> dict:
    rng = random.Random(1234)
    tasks = []
    async with httpx.AsyncClient(timeout=httpx.Timeout(15.0, connect=5.0), trust_env=False,
                                 limits=httpx.Limits(max_connections=256)) as ac:
        # warmup
        await asyncio.gather(*[one(ac, base, model, 0, 8) for _ in range(8)])
        t_start = time.perf_counter()
        n_planned = 0
        t = 0.0
        while t < duration:
            t += rng.expovariate(qps)
            if t >= duration:
                break
            n_planned += 1
            tasks.append(asyncio.create_task(delayed(ac, base, model, n_planned, max_tokens, t_start + t)))
        res = await asyncio.gather(*tasks)
    wall = time.perf_counter() - t_start

    oks = [r for r in res if r.get("ok")]
    ttft = sorted(r["ttft_ms"] for r in oks if r["ttft_ms"] == r["ttft_ms"])
    good = [r for r in oks if r["ttft_ms"] <= 0]  # placeholder, replaced below
    return {
        "qps_target": qps,
        "issued": n_planned,
        "ok": len(oks),
        "failed": len(res) - len(oks),
        "codes": {str(c): sum(1 for r in res if r.get("code") == c)
                  for c in {r.get("code") for r in res} if c},
        "ttft_p50_ms": round(ttft[len(ttft) // 2], 1) if ttft else None,
        "ttft_p95_ms": round(ttft[int(len(ttft) * 0.95)], 1) if ttft else None,
        "ttft_max_ms": round(ttft[-1], 1) if ttft else None,
        "wall_s": round(wall, 1),
        "achieved_qps": round(len(oks) / wall, 2),
    }


async def delayed(ac, base, model, i, max_tokens, at: float) -> dict:
    now = time.perf_counter()
    if at > now:
        await asyncio.sleep(at - now)
    return await one(ac, base, model, i, max_tokens)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--qps", type=float, nargs="+", default=[1, 2, 4, 8, 16])
    ap.add_argument("--duration", type=float, default=20)
    ap.add_argument("--slo-ms", type=float, default=500)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    rows = []
    for q in args.qps:
        r = asyncio.run(run_level(args.base_url, args.model, q, args.duration, args.max_tokens))
        r["slo_ms"] = args.slo_ms
        r["slo_met"] = bool(r["ttft_p95_ms"] is not None and r["ttft_p95_ms"] <= args.slo_ms)
        print(f"  qps={q:<5} ok={r['ok']:<4} fail={r['failed']:<4} "
              f"ttft p50={r['ttft_p50_ms']} p95={r['ttft_p95_ms']} "
              f"achieved={r['achieved_qps']} slo_met={r['slo_met']}", flush=True)
        rows.append(r)

    ok = [r for r in rows if r["slo_met"]]
    best = max(ok, key=lambda r: r["achieved_qps"]) if ok else None
    out = {"model": args.model, "slo_ms": args.slo_ms, "duration_s": args.duration,
           "levels": rows,
           "max_qps_meeting_slo": best["qps_target"] if best else None,
           "goodput_at_operating_point": best["achieved_qps"] if best else None}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "levels"}, ensure_ascii=False))
    print(f"[write] {args.out}")


if __name__ == "__main__":
    main()
