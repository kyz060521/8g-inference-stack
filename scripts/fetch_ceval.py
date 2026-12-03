"""Fetch the C-Eval subset used for the public-benchmark check.

Why a script instead of a committed file: C-Eval is a research benchmark with
its own terms of use, so this repository does not redistribute it. Run this to
rebuild `eval/dataset/ceval_subset.jsonl` locally.

  pip install datasets
  HF_ENDPOINT=https://hf-mirror.com python -m scripts.fetch_ceval

The subset is 7 subjects from the `val` split (~136 items), the same set used in
report section 12.8. If upstream changes, the item count may differ -- the report
records the number it used.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "eval" / "dataset" / "ceval_subset.jsonl"

SUBJECTS = [
    "high_school_mathematics", "high_school_physics", "high_school_chemistry",
    "high_school_biology", "modern_chinese", "chinese_language_and_literature",
    "computer_network", "operating_system", "college_programming",
    "high_school_geography", "high_school_history", "law",
]


def main() -> int:
    try:
        from datasets import load_dataset
    except ImportError:
        print("需要 datasets：pip install datasets")
        return 1

    items = []
    for subj in SUBJECTS:
        try:
            d = load_dataset("ceval/ceval-exam", subj, split="val", trust_remote_code=True)
        except Exception as e:
            print(f"  skip {subj}: {type(e).__name__}")
            continue
        for row in d:
            items.append({"subject": subj, "question": row["question"],
                          "A": row["A"], "B": row["B"], "C": row["C"], "D": row["D"],
                          "answer": row["answer"]})
        if len(items) >= 240:
            break

    items = items[:240]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"[write] {OUT}  ({len(items)} items, {len({i['subject'] for i in items})} subjects)")
    print("请遵循 C-Eval 使用条款并引用其论文（见 NOTICE）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
