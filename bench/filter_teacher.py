"""Filter a teacher cache down to programmatically verifiable answers.

The 7B teacher scored ~94% on a 50-item pilot, so roughly 1 in 16 training targets
is simply wrong. For three of our four task types the answer is checkable without
a human:

  arith   -- compare the last number in the teacher text with the gold value
  extract -- normalised string equality with the gold span
  format  -- parse JSON and compare the required keys/values

  python -m bench.filter_teacher --src results/teacher7b_cache.jsonl \\
      --out results/teacher7b_filtered.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def gold_of(prompt: str) -> dict[str, str]:
    """Rebuild the gold answers by regenerating the same 1500 prompts."""
    if not hasattr(gold_of, "_map"):
        import sys
        sys.path.insert(0, str(ROOT))
        from bench.gen_teacher7b import build_prompts
        gold_of._map = {it["prompt"]: it for it in build_prompts(1500)}
    return gold_of._map.get(prompt, {})


def nums(s: str) -> list[str]:
    return re.findall(r"-?\d+(?:\.\d+)?", s.replace(",", ""))


def check_with_judge(item: dict, got: str) -> bool:
    import sys
    sys.path.insert(0, str(ROOT))
    from eval.judge import judge
    ok, _ = judge(item, got)
    return bool(ok)


def check(item: dict, got: str) -> bool:
    gold = str(item.get("answer", "")).strip()
    cat = item.get("cat", "")
    g = got.strip()
    if cat == "arith":
        gn = nums(gold)
        return bool(gn) and gn[-1] in nums(g)
    if cat == "extract":
        return g.strip().strip('"').strip() == gold.strip().strip('"')
    if cat == "format":
        try:
            a = json.loads(g[g.find("{"): g.rfind("}") + 1])
            b = json.loads(gold)
        except Exception:
            return False
        if set(a.keys()) != set(b.keys()):
            return False
        for k, v in b.items():
            av = a.get(k)
            if isinstance(v, (int, float)):
                try:
                    if abs(float(av) - float(v)) > 1e-6:
                        return False
                except Exception:
                    return False
            elif str(av).strip().lower() != str(v).strip().lower():
                return False
        return True
    return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = [json.loads(l) for l in (ROOT / args.src).open(encoding="utf-8")]
    kept, dropped = [], []
    by_cat: dict[str, list[int]] = {}
    for r in rows:
        it = gold_of(r["prompt"])
        ok = check_with_judge(it, r["answer"]) if it else False
        c = r.get("cat", "?")
        s = by_cat.setdefault(c, [0, 0])
        s[0] += int(ok)
        s[1] += 1
        (kept if ok else dropped).append(r)

    with (ROOT / args.out).open("w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"[filter] kept {len(kept)}/{len(rows)}  dropped {len(dropped)}")
    for c, (ok, n) in sorted(by_cat.items()):
        print(f"  {c}: {ok}/{n} = {ok/n*100:.1f}%")
    print(f"[write] {args.out}")


if __name__ == "__main__":
    main()
