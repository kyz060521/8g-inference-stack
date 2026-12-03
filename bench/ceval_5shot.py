"""C-Eval with 5-shot prompting, two scoring protocols, for comparison.

Our 136-item run used 0-shot, which understates absolute scores (published C-Eval
numbers are 5-shot). lm-eval-harness is the reference implementation, but installing
it here risks pulling torch/transformers versions that break the vLLM env (that
already happened once with `datasets`). So this reproduces the protocol directly:

  5-shot examples from the per-subject dev split
  score (a) log P(letter) at the answer position
        (b) length-normalised log P(option text)

Both are reported; whichever lands near the published ballpark is the one we keep.

  wsl -d vllm -- /opt/vllm/bin/python -m bench.ceval_5shot
"""
from __future__ import annotations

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
OUT = ROOT / "results" / "tables" / "ceval_5shot.json"
SUBSET = _require_subset(ROOT / "eval" / "dataset" / "ceval_subset.jsonl")

MODELS = {
    "base_0.5b": "models/qwen2.5-0.5b-instruct",
    "v2_7b_teacher": "./release/qwen25-0.5b-distill-v2-7b/model",
    "teacher_1.5b": "models/qwen2.5-1.5b-instruct",
}


def build_shots() -> dict[str, list[dict]]:
    from datasets import load_dataset
    shots: dict[str, list[dict]] = {}
    subjects = {json.loads(l)["subject"] for l in SUBSET.open(encoding="utf-8")}
    for s in sorted(subjects):
        try:
            d = load_dataset("ceval/ceval-exam", s, split="dev", trust_remote_code=True)
            shots[s] = [dict(r) for r in d][:5]
        except Exception as e:
            print(f"  no dev for {s}: {type(e).__name__}")
            shots[s] = []
    return shots


def head(subject: str) -> str:
    return f"以下是中国关于{subject}考试的单项选择题，请选出正确答案。\n\n"


def shot_text(r: dict) -> str:
    return (f"问题：{r['question']}\nA. {r['A']}\nB. {r['B']}\nC. {r['C']}\nD. {r['D']}\n"
            f"答案：{r['answer']}\n\n")


def prompt(it: dict, shots: dict[str, list[dict]]) -> str:
    p = head(it["subject"]) + "".join(shot_text(s) for s in shots.get(it["subject"], []))
    return p + (f"问题：{it['question']}\nA. {it['A']}\nB. {it['B']}\nC. {it['C']}\nD. {it['D']}\n答案：")


@torch.no_grad()
def eval_letters(model, tok, items, shots) -> float:
    ids_of = {}
    for L in "ABCD":
        for c in (L, " " + L):
            t = tok(c, add_special_tokens=False).input_ids
            if len(t) == 1:
                ids_of[L] = t[0]
                break
    correct = 0
    for it in items:
        ids = tok(prompt(it, shots), return_tensors="pt").input_ids.cuda()
        lp = torch.log_softmax(model(ids).logits[0, -1].float(), dim=-1)
        correct += max("ABCD", key=lambda L: float(lp[ids_of[L]])) == it["answer"]
    return correct / len(items)


@torch.no_grad()
def eval_text(model, tok, items, shots) -> float:
    correct = 0
    for it in items:
        ctx = prompt(it, shots)
        ctx_ids = tok(ctx, return_tensors="pt").input_ids.cuda()
        best, best_l = None, None
        for L in "ABCD":
            opt = str(it[L]).strip()
            opt_ids = tok(opt, add_special_tokens=False, return_tensors="pt").input_ids.cuda()
            full = torch.cat([ctx_ids, opt_ids], dim=1)
            lp = torch.log_softmax(model(full).logits[0].float(), dim=-1)
            tot = 0.0
            for j in range(opt_ids.shape[1]):
                tot += float(lp[ctx_ids.shape[1] - 1 + j, opt_ids[0, j]])
            avg = tot / max(1, opt_ids.shape[1])
            if best is None or avg > best:
                best, best_l = avg, L
        correct += best_l == it["answer"]
    return correct / len(items)


def main() -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    items = [json.loads(l) for l in SUBSET.open(encoding="utf-8")]
    shots = build_shots()
    print(f"[data] {len(items)} items, shots per subject: "
          f"{ {k: len(v) for k, v in shots.items()} }", flush=True)

    out = {}
    for name, path in MODELS.items():
        p = Path(path) if str(path).startswith("/") else ROOT / path
        if not p.exists():
            continue
        tok = AutoTokenizer.from_pretrained(p, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            p, torch_dtype=torch.float16, trust_remote_code=True).cuda().eval()
        a = eval_letters(model, tok, items, shots)
        b = eval_text(model, tok, items[:60], shots)     # slower, 60-item subsample
        out[name] = {"letter_5shot": round(a, 4), "text_5shot_60": round(b, 4)}
        print(f"  {name}: letter {a*100:.1f}%  text(60) {b*100:.1f}%", flush=True)
        del model
        torch.cuda.empty_cache()

    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False))
    print(f"[write] {OUT}")


if __name__ == "__main__":
    main()
