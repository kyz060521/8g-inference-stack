"""Environment probe: the audit trail behind every number in the report."""
from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import psutil

from .config import OLLAMA_BIN, RESULTS_RAW, save_json


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception as exc:  # noqa: BLE001
        return f"<error: {exc}>"


def _nvidia() -> dict:
    out = _run([
        "nvidia-smi",
        "--query-gpu=name,memory.total,memory.free,driver_version,clocks.max.memory,"
        "clocks.max.sm,power.limit,temperature.gpu",
        "--format=csv,noheader",
    ])
    if not out or out.startswith("<error"):
        return {"available": False, "raw": out}
    keys = ["name", "memory_total_mib", "memory_free_mib", "driver", "max_mem_clock_mhz",
            "max_sm_clock_mhz", "power_limit_w", "temp_c"]
    vals = [v.strip() for v in out.splitlines()[0].split(",")]
    d: dict = {"available": True}
    d.update(dict(zip(keys, vals)))
    return d


def probe() -> dict:
    vm = psutil.virtual_memory()
    disk = psutil.disk_usage(str(Path.cwd().anchor))
    info = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "hostname": platform.node(),
        "os": f"{platform.system()} {platform.release()} {platform.version()}",
        "arch": platform.machine(),
        "cpu": {
            "model": platform.processor() or "unknown",
            "physical_cores": psutil.cpu_count(logical=False),
            "logical_cores": psutil.cpu_count(logical=True),
            "freq_mhz": round(psutil.cpu_freq().max, 0) if psutil.cpu_freq() else None,
        },
        "memory_gb": round(vm.total / 1e9, 1),
        "disk_free_gb": round(disk.free / 1e9, 1),
        "gpu": _nvidia(),
        "python": sys.version.split()[0],
        "ollama_version": _run([str(OLLAMA_BIN), "--version"]) if OLLAMA_BIN.exists() else "not found",
        "background_load": {
            "cpu_percent_1s": psutil.cpu_percent(interval=1.0),
            "gpu_util_percent": _run([
                "nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                "--format=csv,noheader,nounits"
            ]),
        },
    }
    RESULTS_RAW.mkdir(parents=True, exist_ok=True)
    save_json(RESULTS_RAW.parent / "env.json", info)
    return info


if __name__ == "__main__":
    print(json.dumps(probe(), ensure_ascii=False, indent=2))
