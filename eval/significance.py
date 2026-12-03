"""Paired significance test for two eval runs (McNemar, exact binomial).

Why not just compare accuracy: with n=120 the 95% CI is roughly ±5pp, so a
1-2pp difference is noise. Paired testing uses only the discordant items
(A right/B wrong vs A wrong/B right), which is far more sensitive and is the
correct test for the claim "quantization did not degrade quality".

  python -m eval.significance --a q4km --b q8 --a-model Q4_K_M --b-model Q8_0
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

EVAL = Path(__file__).resolve().parents[1] / "results" / "eval"


def load(tag: str) -> dict[str, bool]:
    p = EVAL / f"{tag}.jsonl"
    if not p.exists():
        raise FileNotFoundError(p)
    out = {}
    for line in p.open(encoding="utf-8"):
        rec = json.loads(line)
        out[rec["id"]] = bool(rec["correct"])
    return out


def binom_two_sided(k: int, n: int) -> float:
    """Exact two-sided binomial p-value for k successes out of n at p=0.5."""
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="baseline tag, e.g. q4km")
    ap.add_argument("--b", required=True, help="candidate tag, e.g. q8")
    ap.add_argument("--a-model", default="A")
    ap.add_argument("--b-model", default="B")
    args = ap.parse_args()

    a, b = load(args.a), load(args.b)
    common = sorted(set(a) & set(b))
    both_right = sum(1 for i in common if a[i] and b[i])
    a_only = sum(1 for i in common if a[i] and not b[i])
    b_only = sum(1 for i in common if not a[i] and b[i])
    both_wrong = sum(1 for i in common if not a[i] and not b[i])
    n_disc = a_only + b_only
    p = binom_two_sided(min(a_only, b_only), n_disc)

    acc_a = sum(a[i] for i in common) / len(common)
    acc_b = sum(b[i] for i in common) / len(common)

    lines = [
        f"# McNemar 配对检验：{args.a_model} vs {args.b_model}",
        "",
        f"- 配对样本：{len(common)} 题",
        f"- {args.a_model} 准确率：{acc_a*100:.1f}%",
        f"- {args.b_model} 准确率：{acc_b*100:.1f}%",
        f"- 差值：{(acc_b-acc_a)*100:+.1f} pp",
        "",
        "| 配对结果 | 题数 |",
        "|---|---:|",
        f"| 两者都对 | {both_right} |",
        f"| 仅 {args.a_model} 对 | {a_only} |",
        f"| 仅 {args.b_model} 对 | {b_only} |",
        f"| 两者都错 | {both_wrong} |",
        "",
        f"不一致对数 n = {n_disc}，b = {a_only}，c = {b_only}",
        f"精确二项检验（p=0.5，双侧）：**p = {p:.3f}**",
        "",
    ]
    if n_disc == 0:
        lines.append("两者在全部题目上输出一致，无可检验差异。")
    elif p < 0.05:
        lines.append(f"**结论：差异显著（p<0.05）**，{args.b_model} 与 {args.a_model} 存在可检出的精度变化。")
    else:
        lines.append(
            f"**结论：差异不显著（p={p:.2f} ≥ 0.05）**。在 {len(common)} 题上无法拒绝"
            f"“两者精度相同”的原假设；这不是“证明无损”，而是“未观察到显著退化”。")

    text = "\n".join(lines)
    out = EVAL / f"mcnemar_{args.a}_vs_{args.b}.md"
    out.write_text(text, encoding="utf-8")
    print(text)
    print(f"\n[write] {out}")


if __name__ == "__main__":
    main()
