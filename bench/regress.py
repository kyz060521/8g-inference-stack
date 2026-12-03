"""Regression gate: fail the build when a change makes serving measured worse.

The JD asks for "可复现、可回归" optimization; a regression gate is what makes
"可回归" concrete. Thresholds are explicit and intentionally conservative: a
throughput win never justifies a tail-latency or accuracy regression.

  python -m bench.regress --baseline results/tables/baseline_7b.csv \
                          --candidate results/tables/ablate_parallel4.csv \
                          --min-throughput-gain 1.10 \
                          --max-ttft-p95-regression 1.20

Exit code 0 = pass, 1 = regression detected, 2 = missing input.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path


def load(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def index(rows: list[dict]) -> dict[tuple, dict]:
    out = {}
    for r in rows:
        key = (int(float(r["in_tok_target"])), int(float(r["concurrency"])))
        out[key] = r
    return out


def num(r: dict, k: str) -> float:
    try:
        return float(r[k])
    except Exception:
        return float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--baseline-eval", default=None)
    ap.add_argument("--candidate-eval", default=None)
    ap.add_argument("--min-throughput-gain", type=float, default=1.0,
                    help="required aggregate throughput ratio at the highest concurrency")
    ap.add_argument("--max-ttft-p95-regression", type=float, default=1.0,
                    help="allowed TTFT p95 growth ratio (1.2 = +20%)")
    ap.add_argument("--max-accuracy-drop-pp", type=float, default=1.0)
    ap.add_argument("--max-vram-regression", type=float, default=1.05,
                    help="allowed VRAM growth ratio (1.05 = +5%%)")
    args = ap.parse_args()

    b, c = Path(args.baseline), Path(args.candidate)
    if not b.exists() or not c.exists():
        print(f"missing input: {b if not b.exists() else c}")
        return 2

    bi, ci = index(load(b)), index(load(c))
    common = sorted(set(bi) & set(ci))
    if not common:
        print("no matching cells between baseline and candidate")
        return 2

    worst_key = max(common, key=lambda k: k[1])
    b_row, c_row = bi[worst_key], ci[worst_key]
    tput_ratio = num(c_row, "agg_output_tps") / max(num(b_row, "agg_output_tps"), 1e-9)
    ttft_ratio = num(c_row, "ttft_p95_ms") / max(num(b_row, "ttft_p95_ms"), 1e-9)
    vram_ratio = num(c_row, "vram_peak_mib") / max(num(b_row, "vram_peak_mib"), 1e-9)

    print(f"{'metric':<22}{'baseline':>12}{'candidate':>12}{'ratio':>10}  verdict")
    ok = True

    def line(name: str, a: float, bb: float, ratio: float, passed: bool) -> None:
        nonlocal ok
        ok = ok and passed
        print(f"{name:<22}{a:>12.2f}{bb:>12.2f}{ratio:>10.2f}  {'PASS' if passed else 'FAIL'}")

    line(f"throughput@{worst_key[1]}", num(b_row, "agg_output_tps"),
         num(c_row, "agg_output_tps"), tput_ratio, tput_ratio >= args.min_throughput_gain)
    line(f"ttft_p95@{worst_key[1]}", num(b_row, "ttft_p95_ms"),
         num(c_row, "ttft_p95_ms"), ttft_ratio, ttft_ratio <= args.max_ttft_p95_regression)
    line("vram_peak", num(b_row, "vram_peak_mib"), num(c_row, "vram_peak_mib"),
         vram_ratio, vram_ratio <= args.max_vram_regression)

    if args.baseline_eval and args.candidate_eval:
        be = json.loads(Path(args.baseline_eval).read_text(encoding="utf-8"))
        ce = json.loads(Path(args.candidate_eval).read_text(encoding="utf-8"))
        drop_pp = (be["accuracy"] - ce["accuracy"]) * 100
        print(f"{'accuracy_drop_pp':<22}{be['accuracy']*100:>11.2f}%{ce['accuracy']*100:>11.2f}%"
              f"{drop_pp:>10.2f}  {'PASS' if drop_pp <= args.max_accuracy_drop_pp else 'FAIL'}")
        ok = ok and drop_pp <= args.max_accuracy_drop_pp

    print("\nRESULT:", "PASS" if ok else "REGRESSION")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
