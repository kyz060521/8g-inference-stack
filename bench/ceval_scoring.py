"""C-Eval scoring sanity check: three protocols, compared on the same subset.

The first C-Eval attempt gave the 0.5B base 29.4% -- barely above the 25% chance
line -- while the published C-Eval for Qwen2.5-0.5B is much higher. That smells
like a scoring bug, not a weak model. Three candidate protocols:

  A. chat template + log P(letter A/B/C/D)     -- what we did first
  B. raw completion prompt + log P(letter)     -- drops the chat template
  C. raw completion + log P(option text)       -- lm-eval style, length-normalised

We score the same 136 items with each and see which recovers a plausible number
for the base model. Only after that do we compare base vs distilled.

  wsl -d vllm -- /opt/vllm/bin/python -m bench.ceval_scoring
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

def _require_subset(path):
    """C-Eval is not redistributed; fetch it first."""
    if not path.exists():
        raise SystemExit(
            f"缺少 {path.name}。C-Eval 不随仓库分发，请先运行：\n"
            "    python -m scripts.fetch_ceval"
        )
    return path

ROOT = Path(__file__).resolve().parents[1]
DATA = _require_subset(ROOT / "eval" / "dataset" / "ceval_subset.jsonl")


def load_items():
    return [json.loads(l) for l in DATA.open(encoding="utf-8")]


def prompt_raw(it: dict) -> str:
    return (f"问题：{it['question']}\n"
            f"A. {it['A']}\nB. {it['B']}\nC. {it['C']}\nD. {it['D']}\n答案：")


def prompt_chat(it: dict) -> str:
    return (f"以下是一道中文单项选择题。\n问题：{it['question']}\n"
            f"A. {it['A']}\nB. {it['B']}\nC. {it['C']}\nD. {it['D']}\n答案：")


@torch.no_grad()
def score_letter(model, tok, items, use_chat: bool) -> float:
    letters = ["A", "B", "C", "D"]
    ids_of = {}
    for L in letters:
        for cand in (L, " " + L):
            t = tok(cand, add_special_tokens=False).input_ids
            if len(t) == 1:
                ids_of[L] = t[0]
                break
    correct = 0
    for it in items:
        text = prompt_chat(it) if use_chat else prompt_raw(it)
        if use_chat:
            text = tok.apply_chat_template([{"role": "user", "content": text}],
                                           tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt").input_ids.cuda()
        lp = torch.log_softmax(model(ids).logits[0, -1].float(), dim=-1)
        scores = {L: float(lp[ids_of[L]]) for L in letters}
        correct += max(scores, key=scores.get) == it["answer"]
    return correct / len(items)


@torch.no_grad()
def score_text(model, tok, items) -> float:
    """log P(option text | prompt) / len(option), the lm-eval convention."""
    correct = 0
    for it in items:
        best, best_l = None, None
        for L in "ABCD":
            opt = str(it[L]).strip()
            ctx = prompt_raw(it)
            ctx_ids = tok(ctx, return_tensors="pt").input_ids.cuda()
            opt_ids = tok(opt, add_special_tokens=False, return_tensors="pt").input_ids.cuda()
            full = torch.cat([ctx_ids, opt_ids], dim=1)
            logits = model(full).logits[0].float()
            lp = torch.log_softmax(logits, dim=-1)
            # predict opt tokens from the context side
            tot = 0.0
            for j in range(opt_ids.shape[1]):
                pos = ctx_ids.shape[1] - 1 + j
                tot += float(lp[pos, opt_ids[0, j]])
            avg = tot / max(1, opt_ids.shape[1])
            if best is None or avg > best:
                best, best_l = avg, L
        correct += best_l == it["answer"]
    return correct / len(items)


def main() -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    items = load_items()
    model_dir = str(ROOT / "models" / "qwen2.5-0.5b-instruct")
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, torch_dtype=torch.float16, trust_remote_code=True).cuda().eval()

    sub = items[:60]           # 60 items is enough to compare protocols
    a = score_letter(model, tok, sub, use_chat=True)
    b = score_letter(model, tok, sub, use_chat=False)
    print(f"A  chat+letter     : {a*100:.1f}%")
    print(f"B  raw+letter      : {b*100:.1f}%")
    c = score_text(model, tok, sub[:30])
    print(f"C  raw+option text : {c*100:.1f}%  (30 items, slow)")
    print(f"chance             : 25.0%")


if __name__ == "__main__":
    main()
