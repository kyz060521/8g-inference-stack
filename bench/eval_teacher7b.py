"""Evaluate the 7B (Q4, Ollama) teacher on the 240-item test set.

Needed because the 7B teacher is the new upper bound candidate: 82.9% (1.5B) was
the old one. Sequence-level distillation can only inherit what the teacher
actually produces under the *same* judge and prompt format.

  python -m bench.eval_teacher7b
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval.judge import judge  # noqa: E402

DATA = ROOT / "eval" / "dataset" / "eval_cn_240.jsonl"
OUT = ROOT / "results" / "tables" / "teacher7b_test240.json"


def main() -> None:
    items = [json.loads(l) for l in DATA.open(encoding="utf-8")]
    c = httpx.Client(timeout=120, trust_env=False)
    per_cat, detail = {}, []
    for i, it in enumerate(items):
        r = c.post("http://127.0.0.1:11434/api/chat", json={
            "model": "qwen2.5:7b",
            "messages": [{"role": "user", "content": it["prompt"]}],
            "stream": False, "keep_alive": "30m",
            "options": {"temperature": 0, "num_predict": 64, "top_k": 1, "num_ctx": 2048},
        })
        ans = r.json()["message"]["content"].strip()
        ok, _ = judge(it, ans)
        per_cat.setdefault(it["cat"], []).append(int(ok))
        detail.append({"id": it["id"], "cat": it["cat"], "correct": bool(ok)})
        if (i + 1) % 40 == 0:
            acc = sum(sum(v) for v in per_cat.values()) / (i + 1)
            print(f"  {i+1}/{len(items)}  acc={acc*100:.1f}%", flush=True)

    acc = sum(sum(v) for v in per_cat.values()) / len(items)
    row = {"model": "qwen2.5:7b (Q4_K_M, Ollama)", "set": "test240",
           "acc": round(acc, 4),
           "by_cat": {k: round(sum(v) / len(v), 4) for k, v in per_cat.items()}}
    OUT.write_text(json.dumps({**row, "detail": detail}, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(json.dumps(row, ensure_ascii=False))
    print(f"[write] {OUT}")


if __name__ == "__main__":
    main()
