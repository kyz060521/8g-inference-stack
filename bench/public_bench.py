"""Public benchmark (C-Eval) to check that distillation did not destroy general ability.

Why C-Eval: our 120/240-item sets are self-built and share a generator with the
training data, so a reviewer can rightly ask "is 85.8% real or template memory?".
C-Eval is an external Chinese multiple-choice benchmark; a model that only learned
templates will be near chance here.

Scoring: one forward per item. All four options share the prompt prefix, so we
take the last-position logits once and compare log P(option letter). That is the
standard likelihood-ranking protocol and is far less noisy than generating text
from a 0.5B model.

  wsl -d vllm -- /opt/vllm/bin/python -m bench.public_bench --models base v1 v2 teacher
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")

import torch  # noqa: E402

def _require_subset(path):
    """C-Eval is not redistributed; fetch it first."""
    if not path.exists():
        raise SystemExit(
            f"缺少 {path.name}。C-Eval 不随仓库分发，请先运行：\n"
            "    python -m scripts.fetch_ceval"
        )
    return path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "tables" / "public_bench.json"
DATA = _require_subset(ROOT / "eval" / "dataset" / "ceval_subset.jsonl")

SUBJECTS = [
    "high_school_mathematics", "high_school_physics", "high_school_chemistry",
    "high_school_biology", "modern_chinese", "chinese_language_and_literature",
    "computer_network", "operating_system", "college_programming",
    "high_school_geography", "high_school_history", "law",
]

MODELS = {
    "base_0.5b": "models/qwen2.5-0.5b-instruct",
    "v1_1.5b_teacher": "./release/qwen25-0.5b-distill-v1/model",
    "v2_7b_teacher": "./release/qwen25-0.5b-distill-v2-7b/model",
    "teacher_1.5b": "models/qwen2.5-1.5b-instruct",
}


def build_subset(max_items: int = 240) -> list[dict]:
    if DATA.exists():
        return [json.loads(l) for l in DATA.open(encoding="utf-8")]
    from datasets import load_dataset
    items = []
    for subj in SUBJECTS:
        try:
            d = load_dataset("ceval/ceval-exam", subj, split="val", trust_remote_code=True)
        except Exception as e:
            print(f"  skip {subj}: {type(e).__name__}", flush=True)
            continue
        for row in d:
            items.append({"subject": subj, "question": row["question"],
                          "A": row["A"], "B": row["B"], "C": row["C"], "D": row["D"],
                          "answer": row["answer"]})
        if len(items) >= max_items:
            break
    items = items[:max_items]
    DATA.parent.mkdir(parents=True, exist_ok=True)
    with DATA.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"[write] {DATA}  ({len(items)} items)", flush=True)
    return items


def prompt_of(it: dict) -> str:
    return (f"以下是一道中文单项选择题。\n"
            f"问题：{it['question']}\n"
            f"A. {it['A']}\nB. {it['B']}\nC. {it['C']}\nD. {it['D']}\n答案：")


@torch.no_grad()
def evaluate(model, tok, items: list[dict]) -> dict:
    letters = ["A", "B", "C", "D"]
    ids_of = {}
    for L in letters:
        for cand in (L, " " + L):
            tid = tok(cand, add_special_tokens=False).input_ids
            if len(tid) == 1:
                ids_of[L] = tid[0]
                break
    correct, per_subject = 0, {}
    for it in items:
        text = tok.apply_chat_template([{"role": "user", "content": prompt_of(it)}],
                                       tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt").input_ids.cuda()
        logits = model(ids).logits[0, -1].float()
        lp = torch.log_softmax(logits, dim=-1)
        scores = {L: float(lp[ids_of[L]]) for L in letters}
        pred = max(scores, key=scores.get)
        ok = pred == it["answer"]
        correct += ok
        s = per_subject.setdefault(it["subject"], [0, 0])
        s[0] += ok
        s[1] += 1
    return {"accuracy": round(correct / len(items), 4),
            "n": len(items),
            "by_subject": {k: round(v[0] / v[1], 3) for k, v in per_subject.items()}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["base_0.5b", "v1_1.5b_teacher",
                                                    "v2_7b_teacher", "teacher_1.5b"])
    ap.add_argument("--max-items", type=int, default=240)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    items = build_subset(args.max_items)
    print(f"[data] {len(items)} items, subjects={len({i['subject'] for i in items})}", flush=True)

    results = {}
    for name in args.models:
        path = MODELS[name]
        p = Path(path) if str(path).startswith("/") else ROOT / path
        tok = AutoTokenizer.from_pretrained(p, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            p, torch_dtype=torch.float16, trust_remote_code=True).cuda().eval()
        r = evaluate(model, tok, items)
        results[name] = r
        print(f"  {name}: {r['accuracy']*100:.1f}%  {r['by_subject']}", flush=True)
        del model
        torch.cuda.empty_cache()

    Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v["accuracy"] for k, v in results.items()}, ensure_ascii=False))
    print(f"[write] {args.out}")


if __name__ == "__main__":
    main()
