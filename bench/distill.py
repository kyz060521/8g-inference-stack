"""Distillation: Qwen2.5-1.5B teacher -> Qwen2.5-0.5B student.

This actually modifies the model (the student's weights), unlike quantization or
pruning. Method:

  pass 1  teacher generates a short greedy answer for N synthetic prompts drawn
          from the *same distribution* as the eval set but with a different seed,
          and we cache the teacher's top-k logits per generated position
  pass 2  student is trained with  CE(hard teacher tokens)  +  KL(top-k teacher
          || student, temperature T)  on the cached positions

Training data and evaluation data are disjoint instances of the same generator,
so an improvement on the eval set is not leakage.

  wsl -d vllm -- /opt/vllm/bin/python -m bench.distill \
      --teacher models/qwen2.5-1.5b-instruct --student models/qwen2.5-0.5b-instruct \
      --out models/distilled-0.5b --n 500 --max-new 32 --epochs 2
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.build_dataset import gen_arith, gen_extract, gen_format  # noqa: E402

TOPK = 64
T = 2.0
ALPHA = 0.7


def build_prompts(n: int) -> list[dict]:
    rng = random.Random(424242)          # different seed from the eval set
    a = gen_arith(rng, n // 2)
    e = gen_extract(rng, n // 6)
    f = gen_format(rng, n - len(a) - len(e))
    items = a + e + f
    rng.shuffle(items)
    return items


@torch.no_grad()
def teacher_cache(teacher, tok, items: list[dict], max_new: int, out: Path):
    cache = []
    t0 = time.time()
    for i, it in enumerate(items):
        text = tok.apply_chat_template([{"role": "user", "content": it["prompt"]}],
                                       tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt").input_ids.cuda()
        gen = teacher.generate(ids, max_new_tokens=max_new, do_sample=False,
                               pad_token_id=tok.eos_token_id)
        resp = gen[0, ids.shape[1]:]
        if resp.numel() == 0:
            continue
        seq = torch.cat([ids[0], resp], dim=0).unsqueeze(0)
        logits = teacher(seq).logits[0, ids.shape[1] - 1:-1]  # predicts resp tokens
        vals, idx = torch.topk(logits.float(), TOPK, dim=-1)
        cache.append({
            "prompt_ids": ids[0].tolist(),
            "resp_ids": resp.tolist(),
            "topk_idx": idx.cpu(),
            "topk_val": vals.cpu(),
        })
        if (i + 1) % 50 == 0:
            print(f"  teacher {i+1}/{len(items)}  {time.time()-t0:.0f}s", flush=True)
    torch.save(cache, out)
    print(f"[teacher] cached {len(cache)} samples -> {out} ({time.time()-t0:.0f}s)")


def train(student, tok, cache, epochs: int, lr: float, accum: int, out: Path) -> None:
    # SGD without momentum: AdamW on fp32-0.5B needs ~4 GB of optimizer state and
    # the 8 GB card ran out during backward ("CUDA error: unknown error").
    opt = torch.optim.SGD(student.parameters(), lr=lr)
    total_steps = math.ceil(len(cache) / accum) * epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps))
    k = 0
    for ep in range(epochs):
        random.shuffle(cache)
        opt.zero_grad(set_to_none=True)
        run = 0.0
        for i, s in enumerate(cache):
            ids = torch.tensor(s["prompt_ids"], device="cuda").unsqueeze(0)
            resp = torch.tensor(s["resp_ids"], device="cuda").unsqueeze(0)
            seq = torch.cat([ids, resp], dim=1)
            logits = student(seq).logits[0, ids.shape[1] - 1:-1].float()

            ce = F.cross_entropy(logits, resp[0])
            idx = s["topk_idx"].cuda()
            tv = s["topk_val"].cuda()
            t_p = F.softmax(tv / T, dim=-1)
            s_sel = logits.gather(-1, idx) / T
            s_lse = torch.logsumexp(s_sel, dim=-1, keepdim=True)
            kl = (t_p * (torch.log(t_p + 1e-9) - s_sel + s_lse)).sum(-1).mean()

            loss = (1 - ALPHA) * ce + ALPHA * (T * T) * kl
            (loss / accum).backward()
            run += float(loss)
            k += 1
            if (i + 1) % accum == 0:
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                if (k // accum) % 50 == 0:
                    torch.cuda.empty_cache()
                if (k // accum) % 25 == 0:
                    print(f"  ep{ep} step{k//accum} loss={run/(i%accum+1):.4f}", flush=True)
                    run = 0.0
    student.half().save_pretrained(out, safe_serialization=True)
    tok.save_pretrained(out)
    print(f"[student] saved -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--student", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--max-new", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--cache", default="results/distill_teacher_cache.pt")
    ap.add_argument("--reuse-cache", action="store_true")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.teacher, trust_remote_code=True)

    cache_path = Path(args.cache)
    if args.reuse_cache and cache_path.exists():
        cache = torch.load(cache_path, weights_only=False)
        print(f"[teacher] reuse cache with {len(cache)} samples")
    else:
        teacher = AutoModelForCausalLM.from_pretrained(
            args.teacher, torch_dtype=torch.float16, trust_remote_code=True
        ).cuda().eval()
        items = build_prompts(args.n)
        print(f"[data] {len(items)} prompts (seed 424242, same generators as eval)")
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        teacher_cache(teacher, tok, items, args.max_new, cache_path)
        cache = torch.load(cache_path, weights_only=False)
        del teacher
        torch.cuda.empty_cache()

    # train in fp32: fp16 master weights overflowed to NaN loss at step 25
    student = AutoModelForCausalLM.from_pretrained(
        args.student, torch_dtype=torch.float32, trust_remote_code=True
    ).cuda()
    student.train()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    train(student, tok, cache, args.epochs, args.lr, args.accum, out)
    (out / "distill_meta.json").write_text(json.dumps({
        "teacher": args.teacher, "student": args.student, "n": len(cache),
        "max_new": args.max_new, "epochs": args.epochs, "lr": args.lr,
        "temperature": T, "alpha": ALPHA, "topk": TOPK,
        "loss": "(1-alpha)*CE(hard teacher tokens) + alpha*T^2*KL(top-k)",
    }, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
