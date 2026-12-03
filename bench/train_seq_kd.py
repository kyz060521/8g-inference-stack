"""Sequence-level distillation: train the 0.5B student on a 7B teacher's answers.

Different from bench/distill.py in one important way: no top-k logits. The 7B
teacher is a Q4 GGUF behind Ollama, which cannot expose a logit distribution, so
we distil from hard targets only. This is weaker than logit KD and the teacher
carries 4-bit quantisation noise -- both are stated in the report.

  wsl -d vllm -- /opt/vllm/bin/python -m bench.train_seq_kd \\
      --data results/teacher7b_cache.jsonl --out models/distilled-7b-lr1.6e-3 --lr 1.6e-3
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="results/teacher7b_cache.jsonl")
    ap.add_argument("--model", default="models/qwen2.5-0.5b-instruct")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lr", type=float, default=1.6e-3)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    import random as _rnd
    _rnd.seed(args.seed)
    torch.manual_seed(args.seed)
    rows = [json.loads(l) for l in (ROOT / args.data).open(encoding="utf-8")]
    rows = [r for r in rows if r["answer"].strip()]
    print(f"[data] {len(rows)} teacher samples")

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    student = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float32, trust_remote_code=True
    ).cuda()
    student.train()

    opt = torch.optim.SGD(student.parameters(), lr=args.lr)
    step, run = 0, 0.0
    for ep in range(args.epochs):
        random.shuffle(rows)
        opt.zero_grad(set_to_none=True)
        for i, r in enumerate(rows):
            msgs = [{"role": "user", "content": r["prompt"]},
                    {"role": "assistant", "content": r["answer"]}]
            ids = tok(tok.apply_chat_template(msgs, tokenize=False),
                      return_tensors="pt").input_ids.cuda()
            p_ids = tok(tok.apply_chat_template(msgs[:1], tokenize=False,
                                                add_generation_prompt=True),
                        return_tensors="pt").input_ids.cuda()
            logits = student(ids).logits[:, p_ids.shape[1] - 1:-1].float()
            target = ids[:, p_ids.shape[1]:]
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1))
            (loss / args.accum).backward()
            run += float(loss)
            step += 1
            if (i + 1) % args.accum == 0:
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
            if (i + 1) % 200 == 0:
                print(f"  ep{ep} {i+1}/{len(rows)} loss={run/200:.4f}", flush=True)
                run = 0.0

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    student.half().save_pretrained(out, safe_serialization=True)
    tok.save_pretrained(out)
    (out / "kd_meta.json").write_text(json.dumps({
        "teacher": "qwen2.5:7b (Q4_K_M via Ollama)",
        "method": "sequence-level KD (CE on teacher answers, no logits)",
        "data": args.data, "samples": len(rows), "lr": args.lr, "epochs": args.epochs, "seed": args.seed,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[write] {out}")


if __name__ == "__main__":
    main()
