"""LoRA recovery + logit distillation for a depth-pruned model.

Why LoRA: full-parameter recovery of a 1.5B model does not fit an 8 GB card once
optimizer state is counted (we hit that wall twice already). LoRA freezes the
pruned backbone and trains rank-8 adapters (~0.3% of parameters), which is also
what LLM-Pruner reports using for recovery (3 hours / 50K samples on their setup).

Loss is the same as the distillation experiment: hard-label CE on teacher tokens
plus a temperature-scaled KL on the teacher's cached top-k logits.

  wsl -d vllm -- /opt/vllm/bin/python -m bench.recover_lora \
      --model models/pruned/qwen2.5-1.5b-instruct-drop12 \
      --out models/recovered/drop12-lora --steps 300
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import torch
import torch.nn.functional as F

T = 2.0
ALPHA = 0.7
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class LoRALinear(torch.nn.Module):
    def __init__(self, base: torch.nn.Linear, r: int = 8, alpha: int = 16):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        dev = base.weight.device
        self.A = torch.nn.Parameter(torch.randn(r, base.in_features, dtype=torch.float32, device=dev) * 0.01)
        self.B = torch.nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32, device=dev))
        self.scale = alpha / r

    def forward(self, x):
        out = self.base(x)
        lora = (x.to(self.A.dtype) @ self.A.t()) @ self.B.t()
        return out + (lora * self.scale).to(out.dtype)

    def merge(self) -> torch.nn.Linear:
        w = self.base.weight.data.float() + self.scale * (self.B @ self.A)
        self.base.weight.data = w.to(self.base.weight.dtype)
        return self.base


def inject_lora(model, r: int = 8, alpha: int = 16) -> int:
    n = 0
    for name, module in list(model.named_modules()):
        if not isinstance(module, torch.nn.Linear):
            continue
        if not any(t in name for t in TARGETS):
            continue
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child, LoRALinear(module, r, alpha))
        n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default="results/distill_teacher_cache.pt")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=8)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, trust_remote_code=True
    ).cuda()
    model.requires_grad_(False)   # freeze everything: norms/embeddings/lm_head must not train
    n_lora = inject_lora(model, args.rank)
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    print(f"[lora] injected {n_lora} adapters, trainable {n_train/1e6:.2f}M "
          f"({n_train / sum(p.numel() for p in model.parameters()) * 100:.2f}%)")

    cache = torch.load(args.cache, weights_only=False)
    print(f"[data] {len(cache)} cached teacher samples")
    model.train()
    opt = torch.optim.AdamW(trainable, lr=args.lr)
    total_opt_steps = math.ceil(args.steps / args.accum) * args.accum
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.steps // args.accum))

    step = 0
    run = 0.0
    while step < args.steps:
        random.shuffle(cache)
        for s in cache:
            ids = torch.tensor(s["prompt_ids"], device="cuda").unsqueeze(0)
            resp = torch.tensor(s["resp_ids"], device="cuda").unsqueeze(0)
            seq = torch.cat([ids, resp], dim=1)
            logits = model(seq).logits[0, ids.shape[1] - 1:-1].float()

            ce = F.cross_entropy(logits, resp[0])
            idx = s["topk_idx"].cuda()
            tv = s["topk_val"].cuda()
            t_p = F.softmax(tv / T, dim=-1)
            s_sel = logits.gather(-1, idx) / T
            s_lse = torch.logsumexp(s_sel, dim=-1, keepdim=True)
            kl = (t_p * (torch.log(t_p + 1e-9) - s_sel + s_lse)).sum(-1).mean()

            loss = (1 - ALPHA) * ce + ALPHA * (T * T) * kl
            (loss / args.accum).backward()
            run += float(loss)
            step += 1
            if step % args.accum == 0:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
            if step % 50 == 0:
                print(f"  step {step}/{args.steps} loss={run / 50:.4f}", flush=True)
                run = 0.0
            if step >= args.steps:
                break

    # merge adapters back so the artifact is a plain dense checkpoint
    model.eval()
    for name, module in list(model.named_modules()):
        if isinstance(module, LoRALinear):
            parent_name, _, child = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, child, module.merge())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model.half().save_pretrained(out, safe_serialization=True)
    tok.save_pretrained(out)
    (out / "recover_meta.json").write_text(json.dumps({
        "base": args.model, "method": "LoRA r=%d + logit KD (T=%.1f, alpha=%.1f)" % (args.rank, T, ALPHA),
        "steps": args.steps, "lr": args.lr, "samples": len(cache),
        "trainable_params": n_train,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[write] {out}")


if __name__ == "__main__":
    main()
