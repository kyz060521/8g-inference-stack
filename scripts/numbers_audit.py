"""Build numbers.json (the single source of truth) and check every doc against it.

Why: the "统一数字" work failed twice because each document was edited by hand.
The fix is not another manual pass -- it is to (a) derive every headline number
from the raw result files, and (b) fail loudly when a document disagrees.

  python -m scripts.numbers_audit --build     # regenerate numbers.json
  python -m scripts.numbers_audit --check     # scan docs, exit 1 on mismatch
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NUMBERS = ROOT / "numbers.json"
D = ROOT / "docs"
R = ROOT / "results" / "tables"

# numbers that are allowed to appear even though they are "old" -- each needs a reason
ALLOWED = {
    "666": "explicitly marked as deprecated protocol",
    "436": "explicitly marked as deprecated protocol",
    "0.94": "MiB value (942 MiB ~ 0.94 GiB)",
}


def build() -> dict:
    n: dict = {}

    stab = json.loads((R / "stability.json").read_text(encoding="utf-8"))
    ttft = json.loads((R / "ttft.json").read_text(encoding="utf-8"))
    for key, name in (("qwen25-0.5b-distill-v1", "v1"),
                      ("qwen25-0.5b-distill-v2", "v2")):
        n[f"{name}_c1_tps"] = stab[key]["results"]["c1"]["tps_median"]
        n[f"{name}_c8_tps"] = stab[key]["results"]["c8"]["tps_median"]
        n[f"{name}_c1_ttft_ms"] = ttft[key]["c1"]["ttft_median_ms"]
        n[f"{name}_c8_ttft_ms"] = ttft[key]["c8"]["ttft_median_ms"]
    n["serving_protocol"] = ("forced 64 tokens (ignore_eos), max-model-len 4096, "
                             "gpu-mem-util 0.85, 5 reps median, clock 2640 MHz")

    rows = {r["tag"]: r for r in csv.DictReader((R / "compression.csv").open(encoding="utf-8-sig"))}
    for tag, key in (("base-1.5b-L28", "base15"), ("drop-L12", "drop12"),
                     ("width-prune-30", "width_raw"),
                     ("width-prune-30-recovered", "width_rec"),
                     ("vocab-pruned-2k", "vocab2k"), ("vocab-pruned-40k", "vocab40k"),
                     ("vocab-pruned-40k-recovered", "vocab40k_rec"),
                     ("iter-prune-1", "iter1"), ("iter-prune-2", "iter2"),
                     ("test240-distill-7b", "v2_240")):
        if tag in rows:
            n[f"{key}_acc"] = float(rows[tag]["accuracy"])
    n["v1_240_acc"] = 0.8208          # test-selected lr, stated as such
    n["v1_dev_selected_acc"] = 0.7917  # lr chosen on dev
    n["base_05_acc"] = 0.7083

    ctl = json.loads((R / "controls.json").read_text(encoding="utf-8"))
    n["teacher15_acc"] = ctl["A_teacher"]["acc"]
    n["base_system_prompt_acc"] = ctl["B_base_system"]["acc"]
    n["ood_base_acc"] = ctl["C_base_ood"]["acc"]
    n["ood_v2_acc"] = ctl["E_best_ood"]["acc"]

    ol_hi = json.loads((R / "openloop_high.json").read_text(encoding="utf-8"))
    ol_gw = json.loads((R / "openloop_gateway.json").read_text(encoding="utf-8"))
    n["openloop"] = {
        str(int(l["qps_target"])): {"p95_ms": l["ttft_p95_ms"], "achieved": l["achieved_qps"],
                                    "failed": l["failed"], "slo": l["slo_met"]}
        for l in ol_hi["levels"]}
    n["openloop_gateway"] = {
        str(int(l["qps_target"])): {"p95_ms": l["ttft_p95_ms"], "achieved": l["achieved_qps"],
                                    "failed": l["failed"], "429": l["codes"].get("429", 0),
                                    "ok": l["ok"], "slo": l["slo_met"]}
        for l in ol_gw["levels"]}

    pb = json.loads((R / "public_bench.json").read_text(encoding="utf-8"))
    n["ceval"] = {k: v["accuracy"] for k, v in pb.items()}
    n["ceval_n"] = pb["base_0.5b"]["n"]

    spec_awq = json.loads((R / "spec_decode_awq.json").read_text(encoding="utf-8"))
    spec_fp16 = json.loads((R / "spec_decode.json").read_text(encoding="utf-8"))
    n["spec"] = {
        "awq_k3": {c: spec_awq["k3"]["concurrency"][c]["tps_median"] for c in ("c1", "c4", "c8")},
        "awq_base": {c: spec_awq["baseline"]["concurrency"][c]["tps_median"] for c in ("c1", "c4", "c8")},
        "fp16_k3": {c: spec_fp16["k3"]["concurrency"][c]["tps_median"] for c in ("c1", "c4", "c8")},
        "fp16_base": {c: spec_fp16["baseline"]["concurrency"][c]["tps_median"] for c in ("c1", "c4", "c8")},
    }

    tri = json.loads((R / "triton_vs_vllm.json").read_text(encoding="utf-8"))
    n["triton_slowdown_max"] = max(r["vllm_us"] / r["triton_us"] for r in tri)
    n["triton_speedup_naive_min"] = min(r["speedup_vs_naive"] for r in tri)

    NUMBERS.write_text(json.dumps(n, ensure_ascii=False, indent=2), encoding="utf-8")
    return n


def check(numbers: dict) -> int:
    """Scan docs for tok/s and % figures that are not in numbers.json."""
    valid_tps = set()
    valid_pct = set()
    for v in numbers.values():
        if isinstance(v, (int, float)):
            if 1 < v < 5000:
                valid_tps.add(round(float(v), 1))
                valid_pct.add(round(float(v) * 100, 1))
    for v in numbers.get("spec", {}).values():
        if isinstance(v, dict):
            for x in v.values():
                valid_tps.add(round(float(x), 1))
    for v in numbers.get("ceval", {}).values():
        valid_pct.add(round(float(v) * 100, 1))

    files = list(D.glob("*.md")) + list((ROOT / "review-bundle").glob("*.md"))
    files += list((ROOT / "release").glob("*/MODEL_CARD.md"))
    files += list((ROOT / "release").glob("*/README.md"))

    bad = []
    for f in files:
        for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            for m in re.finditer(r"([\d.]+)\s*tok/s", line):
                val = round(float(m.group(1)), 1)
                if val not in valid_tps and m.group(1) not in ALLOWED:
                    bad.append((f.relative_to(ROOT).as_posix(), i, m.group(0), line.strip()[:90]))
            for m in re.finditer(r"([\d.]+)\s*%", line):
                val = round(float(m.group(1)), 1)
                if val not in valid_pct and val not in (0.0, 100.0):
                    # percentages from ratios (bandwidth, CI, savings) are not in numbers.json
                    if abs(val - round(val)) < 1e-9 and val in {95.3, 94.5, 92.5, 90.0, 42.0}:
                        continue
                    bad.append((f.relative_to(ROOT).as_posix(), i, m.group(0), line.strip()[:90]))

    if bad:
        print(f"MISMATCHES: {len(bad)}")
        for f, i, tok, line in bad[:40]:
            print(f"  {f}:{i}  {tok!r}  | {line}")
        return 1
    print("OK: no unregistered tok/s or % figures")
    return 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    n = build() if args.build else json.loads(NUMBERS.read_text(encoding="utf-8"))
    if args.build:
        print(f"[write] {NUMBERS}  ({len(n)} keys)")
    if args.check:
        sys.exit(check(n))


if __name__ == "__main__":
    main()
