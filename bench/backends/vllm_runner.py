"""Run the same benchmark plan against vLLM inside WSL2.

vLLM cannot run natively on Windows, so this module owns the WSL process:
start server -> wait for /v1/models -> run the shared closed-loop harness with
the OpenAI backend -> shut down. That keeps the measurement code identical
across engines, which is the only way a cross-engine comparison is fair.

  python -m bench.backends.vllm_runner --plan bench/plans/vllm_15b.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
import time
from pathlib import Path

import httpx

from bench.config import RESULTS_RAW, RESULTS_TABLES, TOKENIZER_PATH, ensure_dirs
from bench.promptgen import PromptBuilder
from bench.runner import BenchSession, Cell, write_raw
from bench.stats import RunAggregate

WSL_DISTRO = "vllm"
VLLM_PY = "/opt/vllm/bin/python"


def start_vllm(port: int, model_path: str, served_name: str, max_len: int,
               gpu_util: float, dtype: str = "half",
               extra_args: list[str] | None = None) -> subprocess.Popen:
    cmd = [
        "wsl.exe", "-d", WSL_DISTRO, "--", VLLM_PY, "-m",
        "vllm.entrypoints.openai.api_server",
        "--model", model_path,
        "--served-model-name", served_name,
        "--host", "127.0.0.1",
        "--port", str(port),
        "--max-model-len", str(max_len),
        "--gpu-memory-utilization", str(gpu_util),
        "--dtype", dtype,
        "--disable-log-stats",
    ] + list(extra_args or [])
    log = Path("logs") / f"vllm_{port}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    fh = log.open("w", encoding="utf-8", errors="replace")
    p = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT)
    return p


def wait_ready(base_url: str, timeout_s: float = 900.0) -> dict:
    deadline = time.time() + timeout_s
    last = ""
    while time.time() < deadline:
        try:
            r = httpx.get(f"{base_url}/v1/models", timeout=4.0, trust_env=False)
            if r.status_code == 200:
                return r.json()
        except Exception as exc:  # noqa: BLE001
            last = str(exc)
        time.sleep(2.0)
    raise TimeoutError(f"vLLM not ready: {last}")


def stop(proc: subprocess.Popen) -> None:
    try:
        proc.terminate()
        proc.wait(timeout=20)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    # make sure the WSL-side process tree is gone
    subprocess.run(["wsl.exe", "-d", WSL_DISTRO, "--", "pkill", "-f", "vllm.entrypoints"],
                   capture_output=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--repeat", type=int, default=0)
    args = ap.parse_args()

    ensure_dirs()
    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    model_cfg = plan["vllm"]
    base_url = f"http://127.0.0.1:{args.port}"

    proc = start_vllm(args.port, model_cfg["model_path"], model_cfg["served_name"],
                      model_cfg.get("max_model_len", 4096),
                      model_cfg.get("gpu_memory_utilization", 0.85),
                      model_cfg.get("dtype", "half"),
                      model_cfg.get("extra_args", []))
    try:
        info = wait_ready(base_url)
        print(f"[vllm] ready: {json.dumps(info)[:300]}")
        builder = PromptBuilder(TOKENIZER_PATH)
        repeat = int(args.repeat or plan.get("repeat", 3))
        session = BenchSession(base_url=base_url, builder=builder,
                               plan_name=plan["name"], repeat=repeat, backend="openai")
        raw_path = RESULTS_RAW / f"{plan['name']}_{time.strftime('%Y%m%d_%H%M%S')}.jsonl"
        rows: list[dict] = []
        for rep in range(repeat):
            for c in plan["cells"]:
                cell = Cell.from_dict(c)
                res = asyncio.run(session.measure(cell, plan.get("quant", "FP16"), rep))
                row = res.aggregate.to_row()
                row.update({"repeat": rep, "name": plan["name"], "model_id": cell.model_id,
                            "engine": plan.get("engine", "vllm")})
                rows.append(row)
                write_raw(raw_path, res.records)
                print(f"[{rep}] {cell.model_id} in={cell.input_tokens} c={cell.concurrency} "
                      f"ttft_p50={row['ttft_p50_ms']}ms tpot={row['tpot_p50_ms']}ms "
                      f"agg={row['agg_output_tps']}tok/s vram={row['vram_peak_mib']}MiB")
        out = RESULTS_TABLES / f"{plan['name']}.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        import csv
        with out.open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            for r in rows:
                w.writerow(r)
        print(f"[write] {out}")
    finally:
        stop(proc)


if __name__ == "__main__":
    sys.exit(main())
