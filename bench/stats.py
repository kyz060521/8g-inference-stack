"""Latency / throughput statistics with explicit, reproducible definitions."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from statistics import mean
from typing import Iterable, Sequence


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolation percentile (same convention as numpy's default)."""
    if not values:
        return float("nan")
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    pos = (len(xs) - 1) * (q / 100.0)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return xs[int(pos)]
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def summarize_ms(values: Iterable[float]) -> dict[str, float]:
    xs = [v for v in values if v is not None and not math.isnan(v)]
    if not xs:
        return {"n": 0, "mean": float("nan"), "p50": float("nan"),
                "p95": float("nan"), "p99": float("nan"),
                "min": float("nan"), "max": float("nan")}
    out = {
        "n": len(xs),
        "mean": mean(xs),
        "p50": percentile(xs, 50),
        "p95": percentile(xs, 95),
        "min": min(xs),
        "max": max(xs),
    }
    out["p99"] = percentile(xs, 99) if len(xs) >= 20 else float("nan")
    return out


def trimmed(values: Sequence[float], limit: float = 3.0) -> tuple[list[float], int]:
    """Drop values beyond `limit` x median (protocol section 8). Returns (kept, dropped)."""
    if not values:
        return [], 0
    med = percentile(values, 50)
    if med <= 0:
        return list(values), 0
    kept = [v for v in values if v <= limit * med]
    return kept, len(values) - len(kept)


@dataclass
class RunAggregate:
    """Aggregate of one benchmark cell (all requests of one concurrency level)."""

    model: str
    quant: str
    input_tokens_target: int
    input_tokens_actual: int
    output_tokens: int
    concurrency: int
    n_ok: int
    n_fail: int
    window_s: float
    num_ctx: int = 4096
    mode: str = "unique"
    ttft: dict[str, float] = field(default_factory=dict)
    tpot: dict[str, float] = field(default_factory=dict)
    e2e: dict[str, float] = field(default_factory=dict)
    agg_output_tps: float = 0.0
    agg_req_per_s: float = 0.0
    per_req_decode_tps: float = 0.0
    server_ttft_ms: float = 0.0
    server_prompt_eval_ms: float = 0.0
    server_eval_ms: float = 0.0
    gpu_busy_ratio: float = 0.0
    vram_peak_mib: float = 0.0
    vram_idle_mib: float = 0.0
    gpu_util_mean: float = 0.0
    temp_max_c: float = 0.0
    power_mean_w: float = 0.0
    thermal_throttled: bool = False
    dropped_outliers: int = 0

    def to_row(self) -> dict[str, float | str | int]:
        return {
            "model": self.model,
            "quant": self.quant,
            "in_tok_target": self.input_tokens_target,
            "in_tok_actual": self.input_tokens_actual,
            "out_tok": self.output_tokens,
            "concurrency": self.concurrency,
            "num_ctx": self.num_ctx,
            "mode": self.mode,
            "n_ok": self.n_ok,
            "n_fail": self.n_fail,
            "window_s": round(self.window_s, 3),
            "ttft_p50_ms": round(self.ttft.get("p50", float("nan")), 1),
            "ttft_p95_ms": round(self.ttft.get("p95", float("nan")), 1),
            "ttft_mean_ms": round(self.ttft.get("mean", float("nan")), 1),
            "tpot_p50_ms": round(self.tpot.get("p50", float("nan")), 2),
            "tpot_p95_ms": round(self.tpot.get("p95", float("nan")), 2),
            "e2e_p50_ms": round(self.e2e.get("p50", float("nan")), 1),
            "e2e_p95_ms": round(self.e2e.get("p95", float("nan")), 1),
            "agg_output_tps": round(self.agg_output_tps, 2),
            "agg_req_per_s": round(self.agg_req_per_s, 3),
            "per_req_decode_tps": round(self.per_req_decode_tps, 2),
            "server_prompt_eval_ms": round(self.server_prompt_eval_ms, 1),
            "server_eval_ms": round(self.server_eval_ms, 1),
            "gpu_busy_ratio": round(self.gpu_busy_ratio, 3),
            "vram_peak_mib": round(self.vram_peak_mib, 0),
            "vram_idle_mib": round(self.vram_idle_mib, 0),
            "gpu_util_mean": round(self.gpu_util_mean, 1),
            "temp_max_c": round(self.temp_max_c, 1),
            "power_mean_w": round(self.power_mean_w, 1),
            "thermal_throttled": int(self.thermal_throttled),
            "dropped": self.dropped_outliers,
        }
