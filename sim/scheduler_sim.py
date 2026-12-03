"""Discrete-event simulator: static batching vs continuous batching + paged KV.

Purpose: vLLM cannot run on this machine (Windows, 8 GB, no Linux), so the
*scheduling* behaviour its docs describe is reproduced here as an executable
model with explicit cost assumptions. Numbers from this file are labelled
"仿真" in the report; they explain mechanism, not real hardware performance.

The cost model is calibrated from measured llama.cpp numbers (see
results/tables/baseline_7b.csv): prefill ~2.6k tok/s -> 0.38 ms/token, and a
decode step at batch 1 costs ~19.7 ms on 7B-Q4. Batching amortises the weight
read: step(B) = step_read + (B - 1) * step_compute, where step_read dominates.

Run:  python -m sim.scheduler_sim --policy both --plot
"""
from __future__ import annotations

import argparse
import heapq
import json
import random
from dataclasses import dataclass, field
from pathlib import Path

BLOCK_SIZE = 16           # tokens per KV block (vLLM default 16)
NUM_BLOCKS = 512          # 512 * 16 = 8192 token slots of KV
MAX_NUM_SEQS = 8          # concurrent sequences per step
PREFILL_MS_PER_TOKEN = 0.38
DECODE_READ_MS = 16.5     # weight-read dominated part of a decode step
DECODE_COMPUTE_MS = 0.9   # extra compute per additional sequence in the batch


@dataclass
class Request:
    rid: int
    arrival: float
    prompt_len: int
    output_len: int
    state: str = "waiting"      # waiting | running | finished
    started: float | None = None
    first_token: float | None = None
    finished_at: float | None = None
    generated: int = 0
    blocks: list[int] = field(default_factory=list)
    tokens_in_kv: int = 0
    preemptions: int = 0

    @property
    def blocks_needed(self) -> int:
        return (self.prompt_len + self.output_len + BLOCK_SIZE - 1) // BLOCK_SIZE


class BlockManager:
    """Paged KV allocator with copy-free append and recompute-style preemption."""

    def __init__(self, num_blocks: int, block_size: int = BLOCK_SIZE):
        self.free = list(range(num_blocks))
        self.block_size = block_size
        self.num_blocks = num_blocks
        self.peak_used = 0
        self.alloc_events = 0
        self.preempt_events = 0

    @property
    def used(self) -> int:
        return self.num_blocks - len(self.free)

    def allocate(self, n: int) -> list[int] | None:
        if len(self.free) < n:
            return None
        out = [self.free.pop() for _ in range(n)]
        self.alloc_events += n
        self.peak_used = max(self.peak_used, self.used)
        return out

    def append(self, req: Request, tokens: int) -> bool:
        """Grow KV for `tokens` more positions; allocate blocks lazily."""
        need_blocks = (req.tokens_in_kv + tokens + self.block_size - 1) // self.block_size
        extra = need_blocks - len(req.blocks)
        if extra > 0:
            got = self.allocate(extra)
            if got is None:
                return False
            req.blocks.extend(got)
        req.tokens_in_kv += tokens
        self.peak_used = max(self.peak_used, self.used)
        return True

    def free_request(self, req: Request) -> None:
        self.free.extend(req.blocks)
        req.blocks = []
        req.tokens_in_kv = 0


def run_sim(policy: str, requests: list[Request], log: bool = False) -> dict:
    bm = BlockManager(NUM_BLOCKS)
    waiting = sorted(requests, key=lambda r: r.arrival)
    running: list[Request] = []
    now = 0.0
    finished: list[Request] = []
    idx = 0
    preemptions = 0
    steps = 0

    def admit() -> None:
        nonlocal idx, preemptions
        while idx < len(waiting) and waiting[idx].arrival <= now:
            r = waiting[idx]
            if len(running) >= MAX_NUM_SEQS:
                break
            if bm.append(r, r.prompt_len):
                r.state = "running"
                r.started = now
                running.append(r)
                idx += 1
            else:
                # paged allocator full: preempt the newest running request
                # (recompute strategy, as in vLLM's "recompute" preemption)
                victim = running[-1] if running else None
                if victim is None:
                    break
                bm.free_request(victim)
                victim.state = "waiting"
                victim.started = None
                victim.first_token = None
                victim.generated = 0
                victim.preemptions += 1
                preemptions += 1
                bm.preempt_events += 1
                running.remove(victim)
                waiting.insert(idx, victim)

    while idx < len(waiting) or running:
        if policy == "continuous":
            admit()
        elif not running:
            # static batching: form a batch, then admit nothing until it drains
            now = max(now, waiting[idx].arrival)
            admit()
        if not running:
            if idx < len(waiting):
                now = waiting[idx].arrival
                continue
            break

        steps += 1
        batch = list(running)
        # one decode step for the whole batch: read weights once
        step_ms = DECODE_READ_MS + DECODE_COMPUTE_MS * (len(batch) - 1)

        for r in batch:
            if r.first_token is None:
                r.first_token = now
            r.generated += 1
            ok = bm.append(r, 1)
            if not ok:
                bm.free_request(r)
                r.state = "waiting"
                r.started = None
                r.first_token = None
                r.generated = 0
                r.preemptions += 1
                preemptions += 1
                bm.preempt_events += 1
                running.remove(r)
                waiting.insert(idx, r)
                continue
            if r.generated >= r.output_len:
                r.state = "finished"
                r.finished_at = now + step_ms / 1000.0
                finished.append(r)
                running.remove(r)
                bm.free_request(r)

        now += step_ms / 1000.0
        if log and steps % 50 == 0:
            print(f"  t={now:.2f}s running={len(running)} waiting={idx} kv={bm.used}/{bm.num_blocks}")

    if not finished:
        return {"policy": policy, "n": 0}

    ttfts = [(r.first_token - r.arrival) * 1000 for r in finished if r.first_token is not None]
    lat = [(r.finished_at - r.arrival) * 1000 for r in finished if r.finished_at is not None]
    window = max(r.finished_at for r in finished) - min(r.arrival for r in finished)
    out_tokens = sum(r.output_len for r in finished)
    return {
        "policy": policy,
        "n": len(finished),
        "ttft_p50_ms": _pct(ttfts, 50),
        "ttft_p95_ms": _pct(ttfts, 95),
        "latency_p50_ms": _pct(lat, 50),
        "throughput_tok_s": out_tokens / window if window > 0 else 0,
        "kv_peak_blocks": bm.peak_used,
        "kv_peak_ratio": bm.peak_used / bm.num_blocks,
        "preemptions": preemptions,
        "steps": steps,
        "window_s": window,
    }


def _pct(xs: list[float], q: float) -> float:
    if not xs:
        return float("nan")
    xs = sorted(xs)
    pos = (len(xs) - 1) * q / 100
    lo, hi = int(pos), min(int(pos) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def make_workload(n: int = 48, seed: int = 7, model: str = "mixed") -> list[Request]:
    """Same arrival trace shared by both policies (paired comparison)."""
    rng = random.Random(seed)
    reqs = []
    t = 0.0
    for i in range(n):
        t += rng.expovariate(1 / 0.35)  # ~2.9 req/s offered load
        if model == "mixed":
            prompt = rng.choice([128, 256, 512, 1024])
            out = rng.choice([64, 128, 256])
        else:
            prompt, out = 512, 128
        reqs.append(Request(rid=i, arrival=t, prompt_len=prompt, output_len=out))
    return reqs


def plot(results: list[dict], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    labels = [r["policy"] for r in results]
    colors = ["#9aa5b1", "#2f6fed"]

    axes[0].bar(labels, [r["throughput_tok_s"] for r in results], color=colors)
    axes[0].set_title("Throughput (tok/s, simulated)")
    axes[0].set_ylabel("tok/s")
    for i, r in enumerate(results):
        axes[0].text(i, r["throughput_tok_s"], f"{r['throughput_tok_s']:.0f}",
                     ha="center", va="bottom", fontsize=10)

    x = range(len(results))
    axes[1].bar([i - 0.2 for i in x], [r["ttft_p50_ms"] for r in results], width=0.4,
                label="TTFT p50", color="#2f6fed")
    axes[1].bar([i + 0.2 for i in x], [r["latency_p50_ms"] for r in results], width=0.4,
                label="E2E p50", color="#c9d6f5")
    axes[1].set_xticks(list(x))
    axes[1].set_xticklabels(labels)
    axes[1].set_title("Latency (ms, simulated)")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    print(f"[plot] {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="both", choices=["static", "continuous", "both"])
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--out", default="results/figures/sim_batching.png")
    args = ap.parse_args()

    results = []
    if args.policy in ("static", "both"):
        reqs = make_workload(args.n, args.seed)
        for r in reqs:
            r.arrival = max(r.arrival, 0.0)
        results.append(run_sim("static", reqs))
    if args.policy in ("continuous", "both"):
        reqs = make_workload(args.n, args.seed)
        results.append(run_sim("continuous", reqs))

    for r in results:
        print(json.dumps(r, ensure_ascii=False, indent=2))
    Path("results/tables").mkdir(parents=True, exist_ok=True)
    Path("results/tables/sim_batching.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.plot:
        plot(results, Path(args.out))


if __name__ == "__main__":
    main()
