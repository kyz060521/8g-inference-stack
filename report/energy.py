"""Energy efficiency from measured power draw: tokens per joule.

The harness already samples `nvidia-smi power.draw` at 5 Hz, so efficiency is
free to compute:  tok/J = output_tokens_per_second / mean_power_watts.
It matters for serving cost (kW·h per million tokens) and nobody else's
portfolio has it.

  python -m report.energy
"""
from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"

SOURCES = [
    ("baseline_7b.csv", "7B Q4_K_M 基线"),
    ("ablate_parallel4.csv", "7B Q4_K_M + NUM_PARALLEL=4"),
    ("ablate_p4_kv8.csv", "7B Q4_K_M + P4 + KV q8_0"),
    ("quant_15b.csv", "1.5B 量化对照"),
    ("vllm_15b_fp16.csv", "1.5B vLLM FP16"),
]


def main() -> None:
    rows: list[dict] = []
    for fname, label in SOURCES:
        p = TABLES / fname
        if not p.exists():
            continue
        with p.open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                try:
                    tps = float(r["agg_output_tps"])
                    power = float(r["power_mean_w"])
                    conc = int(float(r["concurrency"]))
                except Exception:
                    continue
                if power <= 0 or tps != tps:
                    continue
                rows.append({
                    "config": label,
                    "model": r["model"],
                    "quant": r["quant"],
                    "concurrency": conc,
                    "agg_output_tps": round(tps, 2),
                    "power_mean_w": round(power, 1),
                    "tokens_per_joule": round(tps / power, 4),
                    "wh_per_1k_tokens": round(1000 / (tps / power) / 3600, 3),
                })

    if not rows:
        print("no data")
        return
    out = TABLES / "energy.csv"
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"[write] {out} ({len(rows)} rows)")
    print(f"{'config':<28}{'conc':>5}{'tok/s':>9}{'W':>8}{'tok/J':>9}{'Wh/1k tok':>11}")
    for r in sorted(rows, key=lambda x: (x["config"], x["concurrency"])):
        print(f"{r['config']:<28}{r['concurrency']:>5}{r['agg_output_tps']:>9.1f}"
              f"{r['power_mean_w']:>8.1f}{r['tokens_per_joule']:>9.4f}{r['wh_per_1k_tokens']:>11.2f}")


if __name__ == "__main__":
    main()
