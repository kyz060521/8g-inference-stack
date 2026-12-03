"""Learning-rate sweep for distillation, evaluated on the 240-item extended set.

Every run uses the same 1500 cached teacher samples, 1 epoch, SGD — only lr moves.
For each run we report the paired difference against the base model and the exact
McNemar p-value, so "bigger lr = better" can be tested rather than assumed.

  python -m bench.compare_distill
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "results" / "eval"
OUT = ROOT / "results" / "tables" / "distill_1500.json"


def load(tag: str) -> dict[str, dict]:
    p = EVAL / f"{tag}.jsonl"
    if not p.exists():
        return {}
    return {r["id"]: r for r in (json.loads(l) for l in p.open(encoding="utf-8") if l.strip())}


def mcnemar(a: dict[str, dict], b: dict[str, dict]) -> dict:
    ids = sorted(set(a) & set(b))
    base_only = sum(1 for i in ids if a[i]["correct"] and not b[i]["correct"])
    cand_only = sum(1 for i in ids if not a[i]["correct"] and b[i]["correct"])
    n = base_only + cand_only
    if n == 0:
        return {"n_pairs": len(ids), "base_only": 0, "cand_only": 0, "p_value": 1.0}
    k = min(base_only, cand_only)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return {"n_pairs": len(ids), "base_only": base_only, "cand_only": cand_only,
            "p_value": round(min(1.0, 2 * tail), 4)}


def lr_key(name: str) -> float:
    m = re.search(r"lr([0-9.]+e?-?[0-9]*)", name)
    try:
        return float(m.group(1)) if m else 0.0
    except ValueError:
        return 0.0


def main() -> None:
    base = load("ext-base")
    if not base:
        print("[skip] no ext-base dump yet")
        return
    tags = sorted([p.stem for p in EVAL.glob("ext-distill-*.jsonl")], key=lr_key)
    runs = []
    for tag in tags:
        cand = load(tag)
        if not cand:
            continue
        acc_b = sum(r["correct"] for r in base.values()) / len(base)
        acc_c = sum(r["correct"] for r in cand.values()) / len(cand)
        by_cat = {}
        for cat in sorted({r["cat"] for r in base.values()}):
            ids = [i for i in base if base[i]["cat"] == cat and i in cand]
            if not ids:
                continue
            by_cat[cat] = {
                "base": round(sum(base[i]["correct"] for i in ids) / len(ids), 4),
                "cand": round(sum(cand[i]["correct"] for i in ids) / len(ids), 4),
            }
        runs.append({
            "tag": tag,
            "lr": lr_key(tag),
            "base_acc": round(acc_b, 4),
            "cand_acc": round(acc_c, 4),
            "delta_pp": round((acc_c - acc_b) * 100, 2),
            "by_cat": by_cat,
            **mcnemar(base, cand),
        })
    result = {"n_items": len(base), "runs": runs}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"[write] {OUT}")


if __name__ == "__main__":
    main()
