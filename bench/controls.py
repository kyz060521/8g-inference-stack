"""Close the review's methodology gaps with the missing controls.

Runs, in one process (models loaded once each):

  A. teacher 1.5B on the 240-item test set        -> the upper bound
  B. base 0.5B with a system prompt on 240         -> "is fine-tuning needed at all?"
  C. base 0.5B on the OOD (rewritten prompt) set   -> prompt-style robustness
  D. three students on the 48-item dev set         -> choose lr on dev, not test
  E. best student on the OOD set                   -> does the gain survive rewrites?

  wsl -d vllm -- /opt/vllm/bin/python -m bench.controls
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval.judge import judge  # noqa: E402

DATASET = ROOT / "eval" / "dataset"
OUT = ROOT / "results" / "tables" / "controls.json"
SYSTEM = "你是一个严谨的助手。回答要简短，只给结果。"


@torch.no_grad()
def run(model, tok, items, system: str | None, max_new: int = 96) -> dict:
    per_cat, detail = {}, []
    for it in items:
        msgs = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": it["prompt"]})
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt").input_ids.cuda()
        out = model.generate(ids, max_new_tokens=max_new, do_sample=False,
                             pad_token_id=tok.eos_token_id)
        ans = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
        ok, _ = judge(it, ans)
        per_cat.setdefault(it["cat"], []).append(int(ok))
        detail.append({"id": it["id"], "cat": it["cat"], "correct": bool(ok)})
    acc = sum(sum(v) for v in per_cat.values()) / max(1, len(items))
    return {"acc": round(acc, 4),
            "by_cat": {k: round(sum(v) / len(v), 4) for k, v in per_cat.items()},
            "detail": detail}


def load(name: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    p = ROOT / "models" / name
    tok = AutoTokenizer.from_pretrained(p, trust_remote_code=True)
    m = AutoModelForCausalLM.from_pretrained(
        p, torch_dtype=torch.float16, trust_remote_code=True).cuda().eval()
    return m, tok


def main() -> None:
    test240 = [json.loads(l) for l in (DATASET / "eval_cn_240.jsonl").open(encoding="utf-8")]
    dev48 = [json.loads(l) for l in (DATASET / "eval_dev_48.jsonl").open(encoding="utf-8")]
    ood60 = [json.loads(l) for l in (DATASET / "eval_ood_60.jsonl").open(encoding="utf-8")]

    res: dict = {}
    for tag, name, items, system, key in [
        ("teacher_1.5b_test240", "qwen2.5-1.5b-instruct", test240, None, "A_teacher"),
    ]:
        m, tok = load(name)
        r = run(m, tok, items, system)
        res[key] = {"model": name, "set": "test240", "system": bool(system), "acc": r["acc"],
                    "by_cat": r["by_cat"]}
        print(key, res[key], flush=True)
        del m; torch.cuda.empty_cache()

    m, tok = load("qwen2.5-0.5b-instruct")
    r = run(m, tok, test240, SYSTEM)
    res["B_base_system"] = {"model": "qwen2.5-0.5b-instruct", "set": "test240",
                            "system": True, "acc": r["acc"], "by_cat": r["by_cat"]}
    print("B_base_system", res["B_base_system"], flush=True)
    r = run(m, tok, ood60, None)
    res["C_base_ood"] = {"model": "qwen2.5-0.5b-instruct", "set": "ood60",
                         "system": False, "acc": r["acc"], "by_cat": r["by_cat"]}
    print("C_base_ood", res["C_base_ood"], flush=True)
    del m; torch.cuda.empty_cache()

    dev_scores = {}
    for lr in ("8e-4", "1.6e-3", "3.2e-3"):
        m, tok = load(f"distilled-lr{lr}")
        r = run(m, tok, dev48, None)
        dev_scores[lr] = r["acc"]
        print(f"dev lr={lr}: {r['acc']}", flush=True)
        if lr == "3.2e-3":
            ro = run(m, tok, ood60, None)
            res["E_best_ood"] = {"model": f"distilled-lr{lr}", "set": "ood60",
                                 "system": False, "acc": ro["acc"], "by_cat": ro["by_cat"]}
            print("E_best_ood", res["E_best_ood"], flush=True)
        del m; torch.cuda.empty_cache()

    res["D_dev_lr_sweep"] = dev_scores
    res["selected_by_dev"] = max(dev_scores, key=dev_scores.get)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "D_dev_lr_sweep"},
                     ensure_ascii=False, indent=2))
    print(f"[write] {OUT}")


if __name__ == "__main__":
    main()
