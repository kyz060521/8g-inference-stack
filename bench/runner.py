"""Closed-loop benchmark runner.

Protocol (docs/01-protocol.md §6):
  * C workers, each sends one request at a time and immediately sends the next;
  * every prompt carries a random nonce so Ollama's prefix cache cannot help;
  * warmup requests are excluded from the timed window;
  * each cell is repeated and the median is reported.
"""
from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .client import chat_stream, new_client
from .config import RESULTS_RAW, BenchConfig, ensure_dirs
from .gpu import GpuSampler
from .openai_client import chat_stream_openai
from .promptgen import PromptBuilder
from .stats import RunAggregate, summarize_ms, trimmed


@dataclass
class Cell:
    model_id: str
    input_tokens: int
    output_tokens: int
    concurrency: int = 1
    n_requests: int = 10
    warmup: int = 2
    mode: str = "unique"
    num_ctx: int = 4096
    tag: str = ""
    mix: list | None = None

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Cell":
        return cls(
            model_id=d["model"],
            input_tokens=int(d["input_tokens"]),
            output_tokens=int(d["output_tokens"]),
            concurrency=int(d.get("concurrency", 1)),
            n_requests=int(d.get("n_requests", 10)),
            warmup=int(d.get("warmup", 2)),
            mode=d.get("mode", "unique"),
            num_ctx=int(d.get("num_ctx", 4096)),
            tag=d.get("tag", ""),
            mix=d.get("mix"),
        )


@dataclass
class CellResult:
    cell: Cell
    aggregate: RunAggregate
    records: list[dict] = field(default_factory=list)
    repeat: int = 0


class BenchSession:
    def __init__(
        self,
        base_url: str,
        builder: PromptBuilder,
        plan_name: str,
        repeat: int = 3,
        backend: str = "ollama",
        template_overhead: int = 0,
    ):
        self.base_url = base_url
        self.builder = builder
        self.plan_name = plan_name
        self.repeat = repeat
        self.backend = backend
        self.template_overhead = template_overhead
        self.sender = chat_stream if backend == "ollama" else chat_stream_openai
        import random as _random
        self._rng = _random.Random(20261117)

    def _prompt(self, cell: Cell):
        """Subtract the chat template's fixed cost; mixed cells sample a length.

        `mix` lets one cell interleave short and long prompts, which is the only
        way to observe chunked prefill's real effect: a long prefill blocking the
        decode steps of other sequences.
        """
        planned = cell.input_tokens
        if cell.mix:
            total = sum(float(m.get("weight", 1)) for m in cell.mix)
            r = self._rng.uniform(0, total)
            acc = 0.0
            for m in cell.mix:
                acc += float(m.get("weight", 1))
                if r <= acc:
                    planned = int(m["input_tokens"])
                    break
        target = max(8, planned - self.template_overhead)
        bp = self.builder.build(target, cell.mode, prefix_tokens=max(1, target - 24))
        bp.planned = planned
        return bp

    async def _warmup(self, client, cell: Cell, quant: str) -> None:
        for _ in range(max(0, cell.warmup)):
            p = self._prompt(cell)
            await self.sender(
                client, self.base_url, cell.model_id, p.text,
                num_predict=min(16, cell.output_tokens), num_ctx=cell.num_ctx,
            )

    async def measure(self, cell: Cell, quant: str = "", repeat_idx: int = 0) -> CellResult:
        ensure_dirs()
        client = new_client(limit=max(8, cell.concurrency * 2))
        try:
            await self._warmup(client, cell, quant)

            per_worker: list[list[Any]] = [[] for _ in range(cell.concurrency)]
            sampler = GpuSampler(interval_s=0.2).start()
            idle_mem = sampler.trace.samples[-1].mem_used_mib if sampler.trace.samples else 0.0
            wall_start = time.perf_counter()

            base = cell.n_requests // cell.concurrency
            extra = cell.n_requests % cell.concurrency

            async def worker(w: int, count: int) -> None:
                for _ in range(count):
                    p = self._prompt(cell)
                    r = await self.sender(
                        client, self.base_url, cell.model_id, p.text,
                        num_predict=cell.output_tokens, num_ctx=cell.num_ctx,
                    )
                    r.prompt_tokens_local = p.local_tokens  # type: ignore[attr-defined]
                    r.planned_in = getattr(p, "planned", cell.input_tokens)  # type: ignore[attr-defined]
                    r.planned_in = getattr(p, "planned", cell.input_tokens)  # type: ignore[attr-defined]
                    per_worker[w].append(r)

            await asyncio.gather(
                *(worker(w, base + (1 if w < extra else 0)) for w in range(cell.concurrency))
            )
            wall = time.perf_counter() - wall_start
            trace = sampler.stop()
        finally:
            await client.aclose()

        results = [r for chunk in per_worker for r in chunk]
        ok = [r for r in results if r.ok]
        fails = [r for r in results if not r.ok]

        ttfts = [r.ttft_s * 1000 for r in ok if r.ttft_s is not None]
        ttfts, dropped_ttft = trimmed(ttfts)
        e2es = [r.e2e_s * 1000 for r in ok]
        e2es, dropped_e2e = trimmed(e2es)
        per_req_tpot = [
            (sum(r.itl_s) / len(r.itl_s) * 1000) for r in ok if len(r.itl_s) >= 2
        ]
        per_req_tpot, dropped_tpot = trimmed(per_req_tpot)

        total_out = sum(r.output_tokens for r in ok)
        prompt_actual = [int(r.server.get("prompt_eval_count", 0) or 0) for r in ok]
        prompt_actual = [p for p in prompt_actual if p > 0]
        prompt_eval_ms = [float(r.server.get("prompt_eval_duration", 0) or 0) / 1e6 for r in ok]
        eval_ms = [float(r.server.get("eval_duration", 0) or 0) / 1e6 for r in ok]

        agg = RunAggregate(
            model=cell.model_id,
            quant=quant,
            input_tokens_target=cell.input_tokens,
            input_tokens_actual=int(sum(prompt_actual) / len(prompt_actual)) if prompt_actual else 0,
            output_tokens=cell.output_tokens,
            concurrency=cell.concurrency,
            num_ctx=cell.num_ctx,
            mode=cell.mode,
            n_ok=len(ok),
            n_fail=len(fails),
            window_s=wall,
            ttft=summarize_ms(ttfts),
            tpot=summarize_ms(per_req_tpot),
            e2e=summarize_ms(e2es),
            agg_output_tps=total_out / wall if wall > 0 else 0.0,
            agg_req_per_s=len(ok) / wall if wall > 0 else 0.0,
            per_req_decode_tps=(
                sum(r.server_decode_tps for r in ok) / len(ok) if ok else 0.0
            ),
            server_ttft_ms=sum(prompt_eval_ms) / len(prompt_eval_ms) if prompt_eval_ms else 0.0,
            server_prompt_eval_ms=sum(prompt_eval_ms) / len(prompt_eval_ms) if prompt_eval_ms else 0.0,
            server_eval_ms=sum(eval_ms) / len(eval_ms) if eval_ms else 0.0,
            gpu_busy_ratio=(sum(prompt_eval_ms) + sum(eval_ms)) / 1000.0 / wall if wall > 0 else 0.0,
            vram_peak_mib=trace.peak_mem_mib,
            vram_idle_mib=idle_mem,
            gpu_util_mean=trace.mean_util,
            temp_max_c=trace.max_temp,
            power_mean_w=trace.mean_power,
            thermal_throttled=trace.any_throttle,
            dropped_outliers=dropped_ttft + dropped_e2e + dropped_tpot,
        )

        records = []
        for i, r in enumerate(results):
            records.append(
                {
                    "run_id": f"{self.plan_name}-{cell.model_id}-in{cell.input_tokens}"
                              f"-c{cell.concurrency}-r{repeat_idx}",
                    "model": cell.model_id,
                    "quant": quant,
                    "in_target": cell.input_tokens,
                    "planned_in": getattr(r, "planned_in", cell.input_tokens),
                    "planned_in": getattr(r, "planned_in", cell.input_tokens),
                    "in_actual": r.server.get("prompt_eval_count"),
                    "out_target": cell.output_tokens,
                    "concurrency": cell.concurrency,
                    "mode": cell.mode,
                    "num_ctx": cell.num_ctx,
                    "ok": r.ok,
                    "ttft_ms": round(r.ttft_s * 1000, 2) if r.ttft_s is not None else None,
                    "e2e_ms": round(r.e2e_s * 1000, 2),
                    "itl_ms": [round(x * 1000, 3) for x in r.itl_s],
                    "server": r.server,
                    "text_head": r.text[:120],
                    "error": r.error,
                }
            )
        return CellResult(cell=cell, aggregate=agg, records=records, repeat=repeat_idx)


def write_raw(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
