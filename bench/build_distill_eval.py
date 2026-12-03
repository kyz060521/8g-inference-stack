"""A larger eval set (240 items) for detecting small distillation effects.

The official 120-item set has a 95% CI of roughly +-5pp, which is why a +2.5pp
distillation gain could not be called real. This set uses the same generators with
a different seed (777 vs 999 for the official set, 424242 for distillation
training), so it is disjoint in instances but identical in distribution.

Knowledge items are excluded: that generator returns a fixed list, so including it
would duplicate questions across sets.

  python -m bench.build_distill_eval
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.build_dataset import gen_arith, gen_extract, gen_format, gen_longctx  # noqa: E402

OUT = ROOT / "eval" / "dataset" / "eval_cn_240.jsonl"


def main() -> None:
    rng = random.Random(777)
    items = (gen_arith(rng, 72) + gen_extract(rng, 48)
             + gen_longctx(rng, 72) + gen_format(rng, 48))
    for it in items:
        it["id"] = it["id"].replace("-", "-x", 1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    cats: dict[str, int] = {}
    for it in items:
        cats[it["cat"]] = cats.get(it["cat"], 0) + 1
    print(f"[write] {OUT} n={len(items)} {cats}")


if __name__ == "__main__":
    main()
