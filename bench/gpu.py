"""GPU telemetry sampler: 5 Hz nvidia-smi polling in a background thread.

Why a separate thread: TTFT/TPOT come from the client, but "is the GPU actually
busy" and "how much VRAM did we really touch" cannot be inferred from the API.
Protocol section 7 requires all three sources keyed by the same run_id.
"""
from __future__ import annotations

import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field

QUERY_FIELDS = (
    "memory.used,memory.total,utilization.gpu,utilization.memory,"
    "temperature.gpu,power.draw,clocks.sm,clocks.max.sm"
)


@dataclass
class GpuSample:
    t: float
    mem_used_mib: float
    mem_total_mib: float
    util_gpu: float
    util_mem: float
    temp_c: float
    power_w: float
    clock_sm: float
    clock_max: float


@dataclass
class GpuTrace:
    samples: list[GpuSample] = field(default_factory=list)
    interval_s: float = 0.2

    def _col(self, attr: str) -> list[float]:
        return [getattr(s, attr) for s in self.samples if getattr(s, attr) == getattr(s, attr)]

    @property
    def peak_mem_mib(self) -> float:
        return max(self._col("mem_used_mib"), default=0.0)

    @property
    def mean_util(self) -> float:
        vals = self._col("util_gpu")
        return sum(vals) / len(vals) if vals else 0.0

    @property
    def max_temp(self) -> float:
        return max(self._col("temp_c"), default=0.0)

    @property
    def mean_power(self) -> float:
        vals = self._col("power_w")
        return sum(vals) / len(vals) if vals else 0.0

    @property
    def any_throttle(self) -> bool:
        """Clock below 80% of max clock while util is high => thermal/power throttle."""
        pairs = [(s.clock_sm, s.clock_max, s.util_gpu) for s in self.samples]
        hot = [p for p in pairs if p[2] > 50 and p[1] > 0]
        if not hot:
            return False
        worst = min(c / m for c, m, _ in hot)
        return worst < 0.8

    def to_dict(self) -> dict:
        return {
            "interval_s": self.interval_s,
            "n_samples": len(self.samples),
            "peak_mem_mib": round(self.peak_mem_mib, 1),
            "mean_util": round(self.mean_util, 2),
            "max_temp_c": round(self.max_temp, 1),
            "mean_power_w": round(self.mean_power, 1),
            "throttled": self.any_throttle,
        }


class GpuSampler:
    def __init__(self, interval_s: float = 0.2):
        self.interval_s = interval_s
        self.trace = GpuTrace(interval_s=interval_s)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._available = shutil.which("nvidia-smi") is not None

    def _sample_once(self) -> GpuSample | None:
        try:
            out = subprocess.run(
                ["nvidia-smi", f"--query-gpu={QUERY_FIELDS}", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5, check=False,
            )
            line = out.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in line.split(",")]
            vals = [float(p) if p not in ("[N/A]", "N/A", "") else float("nan") for p in parts]
            return GpuSample(time.time(), *vals[:8])
        except Exception:
            return None

    def _loop(self) -> None:
        while not self._stop.is_set():
            s = self._sample_once()
            if s is not None:
                self.trace.samples.append(s)
            self._stop.wait(self.interval_s)

    def start(self) -> "GpuSampler":
        if not self._available:
            return self
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> GpuTrace:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        return self.trace
