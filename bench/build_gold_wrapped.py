"""Gold answers, wrapped in the same output style the teacher produced.

Why: the plain gold targets are 1-3 tokens ("413"), so the gold-SFT control gets
far less supervision than teacher data (which includes the full JSON block or a
short sentence). Comparing them directly overstates "teacher vs truth".

This builder keeps every gold answer *correct* but renders it in the same style:
  - format: json.dumps(indent=4) inside no code fence (teacher style)
  - arith / extract: unchanged (they are naturally one token)
  - longctx: unchanged

  python -m bench.build_gold_wrapped
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.gen_teacher7b import build_prompts  # noqa: E402

OUT = ROOT / "results" / "gold_wrapped.jsonl"


def main() -> None:
    items = build_prompts(1500)
    n_changed = 0
    with OUT.open("w", encoding="utf-8") as f:
        for it in items:
            ans = it["answer"]
            if it["cat"] == "format":
                obj = ans if isinstance(ans, dict) else json.loads(ans)
                ans = json.dumps(obj, ensure_ascii=False, indent=4)
                n_changed += 1
            elif not isinstance(ans, str):
                ans = json.dumps(ans, ensure_ascii=False)
            f.write(json.dumps({"prompt": it["prompt"], "answer": ans,
                                "cat": it["cat"]}, ensure_ascii=False) + "\n")
    print(f"[write] {OUT}  ({len(items)} rows, {n_changed} format answers re-styled)")
    rows = [json.loads(l) for l in OUT.open(encoding="utf-8")]
    import statistics
    lens = [len(r["answer"]) for r in rows]
    print(f"answer chars: mean {statistics.mean(lens):.1f}, max {max(lens)}")


if __name__ == "__main__":
    main()
