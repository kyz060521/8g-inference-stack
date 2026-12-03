"""Merge engine runs into one comparison table.

Reads results/tables/vllm_15b_fp16.csv (vLLM, FP16) and the Q8_0 rows of
results/tables/quant_15b.csv (llama.cpp via Ollama), writes
results/tables/vllm_vs_ollama.csv used by the report.

Quantization differs between the two rows on purpose: FP16 is the only format
vLLM can load from safetensors here, while llama.cpp needs GGUF. The report
states this explicitly rather than hiding it.

  python -m report.compare_engines
"""
from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
OUT = TABLES / "vllm_vs_ollama.csv"


def read(name: str) -> list[dict]:
    p = TABLES / name
    if not p.exists():
        return []
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def main() -> None:
    vllm = read("vllm_15b_fp16.csv")
    ollama = [r for r in read("quant_15b.csv") if "q8" in r.get("model", "")]

    rows = []
    for r in vllm:
        rows.append({
            "engine": "vLLM 0.6.6 (PagedAttention)",
            "model": r["model"], "quant": "FP16",
            "concurrency": r["concurrency"],
            "ttft_p50_ms": r["ttft_p50_ms"], "tpot_p50_ms": r["tpot_p50_ms"],
            "agg_output_tps": r["agg_output_tps"], "vram_peak_mib": r["vram_peak_mib"],
        })
    for r in ollama:
        rows.append({
            "engine": "Ollama 0.40 (llama.cpp)",
            "model": r["model"], "quant": "Q8_0",
            "concurrency": r["concurrency"],
            "ttft_p50_ms": r["ttft_p50_ms"], "tpot_p50_ms": r["tpot_p50_ms"],
            "agg_output_tps": r["agg_output_tps"], "vram_peak_mib": r["vram_peak_mib"],
        })

    if not rows:
        print("no inputs; skip")
        return
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"[write] {OUT} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
