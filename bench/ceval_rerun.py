"""Re-run C-Eval with the protocol that reproduces the published ballpark.

bench/ceval_scoring showed the chat template was costing ~15pp: 33.3% (chat) vs
48.3% (raw completion) for the base model, against a published ~50% for
Qwen2.5-0.5B. So the earlier "29.4%, barely above chance" number was a scoring
artefact, not a weak model.

This script re-evaluates every model with the raw-completion + letter-logprob
protocol on the full 136-item subset.

  wsl -d vllm -- /opt/vllm/bin/python -m bench.ceval_rerun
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
OUT = ROOT / "results" / "tables" / "ceval_v2.json"

MODELS = {
    "base_0.5b": "models/qwen2.5-0.5b-instruct",
    "v1_1.5b_teacher": "./release/qwen25-0.5b-distill-v1/model",
    "v2_7b_teacher": "./release/qwen25-0.5b-distill-v2-7b/model",
    "gold_sft": "models/gold-sft",
    "teacher_1.5b": "models/qwen2.5-1.5b-instruct",
}


def prompt_raw(it: dict) -> str:
    return (f"问题：{it['question']}\n"
            f"A. {it['A']}\nB. {it['B']}\nC. {it['C']}\nD. {it['D']}\n答案：")


@torch.no_grad()
def evaluate(model, tok, items) -> dict:
    letters = ["A", "B", "C", "D"]
    ids_of = {}
    for L in letters:
        for cand in (L, " " + L):
            t = tok(cand, add_special_tokens=False).input_ids
            if len(t) == 1:
                ids_of[L] = t[0]
                break
    correct, per_subj = 0, {}
    for it in items:
        ids = tok(prompt_raw(it), return_tensors="pt").input_ids.cuda()
        lp = torch.log_softmax(model(ids).logits[0, -1].float(), dim=-1)
        scores = {L: float(lp[ids_of[L]]) for L in letters}
        pred = max(scores, key=scores.get)
        ok = pred == it["answer"]
        correct += ok
        s = per_subj.setdefault(it["subject"], [0, 0])
        s[0] += ok
        s[1] += 1
    return {"accuracy": round(correct / len(items), 4), "n": len(items),
            "by_subject": {k: round(v[0] / v[1], 3) for k, v in per_subj.items()}}


def main() -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    items = [json.loads(l) for l in
             (ROOT / "eval" / "dataset" / "ceval_subset.jsonl").open(encoding="utf-8")]
    print(f"[data] {len(items)} items")
    out = {}
    for name, path in MODELS.items():
        p = Path(path) if str(path).startswith("/") else ROOT / path
        if not p.exists():
            print(f"  skip {name}: missing")
            continue
        tok = AutoTokenizer.from_pretrained(p, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            p, torch_dtype=torch.float16, trust_remote_code=True).cuda().eval()
        r = evaluate(model, tok, items)
        out[name] = r
        print(f"  {name}: {r['accuracy']*100:.1f}%")
        del model
        torch.cuda.empty_cache()

    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v["accuracy"] for k, v in out.items()}, ensure_ascii=False))
    print(f"[write] {OUT}")


if __name__ == "__main__":
    main()
