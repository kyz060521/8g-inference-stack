"""Build two extra evaluation sets that close the review's methodology gaps.

1) eval_dev_48.jsonl  — a held-out *dev* set (new seed) used ONLY to choose the
   learning rate. The 240-item test set is then reported once, untouched.

2) eval_ood_60.jsonl  — an out-of-distribution *prompt style* set: the same
   underlying tasks, but the prompts are rewritten (chatty prefix, no "only
   output the number" instruction, no format hints). This tests whether the
   distilled model learned a *rule* or just the template.

Both are generated from the same generators with a different seed, so they are
disjoint in instances. The OOD set's answers come from the same generator, so the
judge still works.

  python -m bench.build_extra_sets
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.build_dataset import gen_arith, gen_extract, gen_format, gen_longctx  # noqa: E402

OUT = ROOT / "eval" / "dataset"

CHATTY = ["你好，", "麻烦你", "帮我个忙：", "问一下，", "想请你"]


def strip_format_hints(p: str) -> str:
    p = re.sub(r"只输出[^。]*。?", "", p)
    p = re.sub(r"不要单位[^。]*。?", "", p)
    p = re.sub(r"不要解释[^。]*。?", "", p)
    p = re.sub(r"只回答[^。]*。?", "", p)
    return p.strip().rstrip("，, ")


def make_ood(prompt: str, rng: random.Random, kind: str) -> str:
    base = strip_format_hints(prompt)
    pre = rng.choice(CHATTY)
    if kind == "json":
        return f"{pre}我想把这段信息整理成结构化数据，你看着办：{base}"
    if kind == "longctx":
        return f"{pre}帮我从下面这段话里找一下我要的信息：{base}"
    return f"{pre}{base}"


def main() -> None:
    # ---- dev (48) ----
    rng = random.Random(31337)
    dev = (gen_arith(rng, 14) + gen_extract(rng, 10)
           + gen_longctx(rng, 14) + gen_format(rng, 10))
    for it in dev:
        it["id"] = it["id"].replace("-", "-d", 1)
    with (OUT / "eval_dev_48.jsonl").open("w", encoding="utf-8") as f:
        for it in dev:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    # ---- OOD (60): same tasks, rewritten prompts ----
    rng2 = random.Random(4242)
    ood = (gen_arith(rng2, 18) + gen_extract(rng2, 15)
           + gen_longctx(rng2, 12) + gen_format(rng2, 15))
    for it in ood:
        it["id"] = it["id"].replace("-", "-o", 1)
        it["prompt_original"] = it["prompt"]
        it["prompt"] = make_ood(it["prompt"], rng2,
                                "json" if it["judge"] == "json" else it["cat"])
    with (OUT / "eval_ood_60.jsonl").open("w", encoding="utf-8") as f:
        for it in ood:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    print(f"[write] dev={len(dev)}  ood={len(ood)}")
    print("dev 示例:", dev[0]["prompt"][:60])
    print("ood 示例:", ood[0]["prompt"][:80])


if __name__ == "__main__":
    main()
