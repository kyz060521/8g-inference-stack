"""Microbenchmark: how much would output-side vocabulary trimming actually save?

Idea from the review: keep the tokenizer and the *input* embedding untouched, but
unbind lm_head and slice it down to the tokens we can emit. Input embedding only
does a gather (no bandwidth), while lm_head is read in full on every decode step.

This measures the GEMV cost of lm_head at several vocab sizes on the real 0.5B
hidden size, so we know the ceiling before touching vLLM internals.

  wsl -d vllm -- /opt/vllm/bin/python -m bench.vocab_trim_bench
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "tables" / "vocab_trim_bench.json"


def time_us(fn, warmup: int = 20, iters: int = 200) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1000 / iters      # ms -> us


def main() -> None:
    H = 896                     # Qwen2.5-0.5B hidden size
    x = torch.randn(1, H, device="cuda", dtype=torch.float16)
    rows = []
    for V in (151936, 100000, 50000, 40000, 20000):
        W = torch.randn(V, H, device="cuda", dtype=torch.float16) * 0.02
        us = time_us(lambda: torch.nn.functional.linear(x, W))
        gb = V * H * 2 / 1e9
        rows.append({"vocab": V, "gemv_us": round(us, 1),
                     "weight_mb": round(V * H * 2 / 1e6, 1),
                     "gbps": round(gb / (us / 1e6), 1) if us else None})
        del W
        torch.cuda.empty_cache()
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)

    base = next(r for r in rows if r["vocab"] == 151936)
    f40 = next(r for r in rows if r["vocab"] == 40000)
    saving_us = base["gemv_us"] - f40["gemv_us"]
    # full decode step at c=1 measured earlier: 154.5 tok/s -> 6.47 ms
    step_us = 1e6 / 154.5
    out = {"rows": rows,
           "step_us_at_154tps": round(step_us, 1),
           "lm_head_share": round(base["gemv_us"] / step_us, 3),
           "trim_40k_saving_us": round(saving_us, 1),
           "trim_40k_speedup_ceiling": round(step_us / (step_us - saving_us), 3)}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print(f"[write] {OUT}")


if __name__ == "__main__":
    main()
