"""Build the gold-answer control dataset.

Why: v1 and v2 changed teacher, KD method, learning rate and data format at once.
The cleanest control is "train on the generator's own gold answers" -- if that
also reaches ~85%, the teacher contributed nothing and the gain is just
task-format SFT.

Prompts are the exact same 1500 (seed 424242) used by both teacher runs, so the
only difference between this and the KD datasets is the target text.

  python -m bench.build_gold_cache
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.gen_teacher7b import build_prompts  # noqa: E402

OUT = ROOT / "results" / "gold_cache.jsonl"


def main() -> None:
    items = build_prompts(1500)
    with OUT.open("w", encoding="utf-8") as f:
        for it in items:
            ans = it["answer"]
            if not isinstance(ans, str):
                ans = json.dumps(ans, ensure_ascii=False)
            f.write(json.dumps({"prompt": it["prompt"], "answer": ans,
                                "cat": it["cat"]}, ensure_ascii=False) + "\n")
    print(f"[write] {OUT}  ({len(items)} rows)")
    print("example:", items[0]["prompt"][:50], "->", items[0]["answer"][:40])


if __name__ == "__main__":
    main()
