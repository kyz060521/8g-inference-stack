"""Aggregate the 3-seed OOD sweep into mean / std / range per variant.

Why: a single run cannot separate "variant A beats variant B" from "seed noise".
With 3 seeds we can report mean ± sd and state whether the gaps survive.

  python -m scripts.seed_stats
"""
from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "tables" / "seed_stats.json"


def main() -> None:
    rows = list(csv.reader((ROOT / "results" / "tables" / "compression.csv")
                           .open(encoding="utf-8-sig")))
    head = rows[0]
    data: dict[str, list[dict]] = {}
    for r in rows[1:]:
        if not r or not r[0].startswith("ood1000-"):
            continue
        d = dict(zip(head, r))
        tag = d["tag"]
        if "-s" in tag:
            base = tag.rsplit("-s", 1)[0].replace("ood1000-", "")
            data.setdefault(base, []).append(d)

    out = {}
    for variant, ds in sorted(data.items()):
        accs = [float(d["accuracy"]) for d in ds]
        arith = [float(d["arith"]) for d in ds]
        longctx = [float(d["longctx"]) for d in ds]
        fmt = [float(d["format"]) for d in ds]
        out[variant] = {
            "n_seeds": len(accs),
            "acc_mean": round(statistics.mean(accs) * 100, 2),
            "acc_sd": round(statistics.stdev(accs) * 100, 2) if len(accs) > 1 else 0.0,
            "acc_min": round(min(accs) * 100, 1),
            "acc_max": round(max(accs) * 100, 1),
            "arith_mean": round(statistics.mean(arith) * 100, 2),
            "longctx_mean": round(statistics.mean(longctx) * 100, 2),
            "longctx_sd": round(statistics.stdev(longctx) * 100, 2) if len(longctx) > 1 else 0.0,
            "format_mean": round(statistics.mean(fmt) * 100, 2),
        }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{'variant':<10} {'seeds':>5} {'acc mean±sd':>16} {'range':>14} {'arith':>7} {'longctx':>9} {'format':>7}")
    for k, v in out.items():
        print(f"{k:<10} {v['n_seeds']:>5} "
              f"{v['acc_mean']:>7.2f}±{v['acc_sd']:<7.2f} "
              f"{str(v['acc_min'])+'-'+str(v['acc_max']):>14} "
              f"{v['arith_mean']:>6.1f} {v['longctx_mean']:>8.1f} {v['format_mean']:>6.1f}")
    print(f"[write] {OUT}")


if __name__ == "__main__":
    main()
