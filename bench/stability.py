"""Repeat a serving measurement N times and report median + range.

Motivation: the same model measured 666 tok/s in one session and 436 in another.
A single run is not a result. This harness warms the GPU first (so clocks ramp),
then repeats the load 5 times and reports median / min / max plus the SM clock
observed during the run, so a throttled sample is visible instead of silently
averaging into the claim.

  wsl -d vllm -- /opt/vllm/bin/python -m bench.stability \\
      --base-url http://127.0.0.1:8013 --model qwen25-0.5b-distill-v1 \\
      --concurrency 1 8 --reps 5
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "tables" / "stability.json"
NVIDIA_SMI = "/usr/lib/wsl/lib/nvidia-smi"


def clock() -> int | None:
    try:
        r = subprocess.run([NVIDIA_SMI, "--query-gpu=clocks.sm", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=5)
        return int(r.stdout.strip().splitlines()[0])
    except Exception:
        return None


def one_round(c: httpx.Client, base: str, model: str, conc: int, max_tokens: int) -> dict:
    """Fire `conc` concurrent non-streaming requests; use server-reported usage."""
    import asyncio

    async def worker(i: int) -> dict:
        async with httpx.AsyncClient(timeout=180, trust_env=False) as ac:
            t0 = time.perf_counter()
            r = await ac.post(f"{base}/v1/chat/completions", json={
                "model": model,
                "messages": [{"role": "user", "content": f"计算 {i} + {i} 的值。只输出数字结果。"}],
                "max_tokens": max_tokens, "temperature": 0, "ignore_eos": True,
            })
            dt = time.perf_counter() - t0
            j = r.json()
            return {"wall": dt, "tokens": j.get("usage", {}).get("completion_tokens", 0)}

    async def run_all():
        t_start = time.perf_counter()
        res = await asyncio.gather(*[worker(i) for i in range(conc)])
        wall = time.perf_counter() - t_start
        return res, wall

    import asyncio
    res, wall = asyncio.run(run_all())
    toks = sum(r["tokens"] for r in res)
    return {"agg_tps": toks / wall if wall else 0, "ttft_p50": float("nan"), "wall_s": wall}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 8])
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--warm-seconds", type=float, default=20)
    args = ap.parse_args()

    base = args.base_url.rstrip("/")
    c = httpx.Client(timeout=180, trust_env=False)
    print("[warmup]", end=" ", flush=True)
    for i in range(args.warmup):
        c.post(f"{base}/v1/chat/completions", json={
            "model": args.model, "messages": [{"role": "user", "content": "1+1=?"}],
            "max_tokens": 16, "temperature": 0})
    # keep the GPU busy until the SM clock actually ramps: an idle GPU measures
    # ~810 MHz and reports numbers ~40% below the warmed state
    import concurrent.futures as _cf

    def _one(_i: int) -> None:
        try:
            c.post(f"{base}/v1/chat/completions", json={
                "model": args.model,
                "messages": [{"role": "user", "content": "计算 123 + 456 的值。只输出数字结果。"}],
                "max_tokens": 32, "temperature": 0}, timeout=60)
        except Exception:
            pass

    pool = _cf.ThreadPoolExecutor(max_workers=8)
    t0 = time.time()
    while time.time() - t0 < args.warm_seconds:
        list(pool.map(_one, range(8)))       # 8 concurrent: single requests do not ramp the clock
        if clock() and clock() >= 2400:
            break
    pool.shutdown(wait=False)
    print("done", flush=True)

    out: dict = {"model": args.model, "reps": args.reps, "results": {}}
    for conc in args.concurrency:
        samples = []
        for r in range(args.reps):
            s = one_round(c, base, args.model, conc, args.max_tokens)
            s["clock_mhz"] = clock()
            samples.append(s)
            print(f"  c={conc} rep{r+1}: {s['agg_tps']:.1f} tok/s  ttft {s['ttft_p50']:.1f} ms  clock {s['clock_mhz']}", flush=True)
        tps = [s["agg_tps"] for s in samples]
        ttft = [s["ttft_p50"] for s in samples]
        out["results"][f"c{conc}"] = {
            "tps_median": round(statistics.median(tps), 1),
            "tps_min": round(min(tps), 1), "tps_max": round(max(tps), 1),
            "ttft_median_ms": round(statistics.median(ttft), 1),
            "ttft_min_ms": round(min(ttft), 1), "ttft_max_ms": round(max(ttft), 1),
            "clocks": [s["clock_mhz"] for s in samples],
        }
        print(f"  => c={conc}: median {out['results'][f'c{conc}']['tps_median']} tok/s "
              f"[{out['results'][f'c{conc}']['tps_min']}–{out['results'][f'c{conc}']['tps_max']}]", flush=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    prev = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    prev[args.model] = out
    OUT.write_text(json.dumps(prev, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[write] {OUT}")


if __name__ == "__main__":
    main()
