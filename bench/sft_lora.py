"""LoRA SFT: teach the model a set of facts it has never seen.

The point is not "fine-tuning works" but *what exactly* it changes:
  - recall of the taught facts under unseen phrasings   (should go 0 -> high)
  - answers about entities never seen in training       (should stay ~0)
  - the 120-item general eval                           (forgetting must be measured)

Training uses the same manual LoRA implementation as the pruning recovery, so no
extra dependency is needed on the 8 GB card.

  wsl -d vllm -- /opt/vllm/bin/python -m bench.sft_lora \
      --model models/qwen2.5-1.5b-instruct --out models/sft/qx-lora --epochs 8
"""
from __future__ import annotations

import argparse
import json
import random
import re
import unicodedata
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "eval" / "dataset" / "sft_facts"
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
SYSTEM = "你是设备参数助手。回答要简短，只给数值和单位。"


class LoRALinear(torch.nn.Module):
    def __init__(self, base: torch.nn.Linear, r: int = 16, alpha: int = 32):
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


def inject(model, r: int, alpha: int) -> int:
    n = 0
    for name, module in list(model.named_modules()):
        if isinstance(module, torch.nn.Linear) and any(t in name for t in TARGETS):
            parent_name, _, child = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, child, LoRALinear(module, r, alpha))
            n += 1
    return n


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).strip().lower()
    return re.sub(r"[\s，。、；：！？“”‘’（）()\[\]{}<>\"'`~!@#$%^&*_+=|\\/?,.:;-]+", "", s)


@torch.no_grad()
def eval_facts(model, tok, path: Path, max_new: int = 24) -> tuple[float, list[dict]]:
    items = [json.loads(l) for l in path.open(encoding="utf-8")]
    hits, detail = 0, []
    for it in items:
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": it["prompt"]}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt").input_ids.cuda()
        out = model.generate(ids, max_new_tokens=max_new, do_sample=False,
                             pad_token_id=tok.eos_token_id)
        ans = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
        ok = norm(it["answer"]) in norm(ans)
        hits += ok
        detail.append({**it, "pred": ans[:60], "ok": ok})
    return hits / max(1, len(items)), detail


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--replay", default=None, help="jsonl of general instruction pairs to mix in")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, trust_remote_code=True
    ).cuda()

    train = [json.loads(l) for l in (DATA / "train.jsonl").open(encoding="utf-8")]
    if args.replay:
        rep = [json.loads(l) for l in Path(args.replay).open(encoding="utf-8")]
        train = train + rep
        print(f"[data] fact={len(train)-len(rep)} replay={len(rep)} total={len(train)}")
    else:
        print(f"[data] train={len(train)}")

    if not args.eval_only:
        model.requires_grad_(False)
        n_lora = inject(model, args.rank, args.rank * 2)
        trainable = [p for p in model.parameters() if p.requires_grad]
        print(f"[lora] {n_lora} adapters, trainable {sum(p.numel() for p in trainable)/1e6:.2f}M")

        # pre-train sanity: the model should know nothing about QX devices
        acc0, _ = eval_facts(model, tok, DATA / "test_seen_para.jsonl")
        print(f"[before] test_seen_para = {acc0*100:.1f}%")

        model.train()
        opt = torch.optim.AdamW(trainable, lr=args.lr)
        steps_per_epoch = len(train)
        total = steps_per_epoch * args.epochs
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total // args.accum))
        step, run = 0, 0.0
        for ep in range(args.epochs):
            random.shuffle(train)
            for i, it in enumerate(train):
                msgs = [{"role": "system", "content": SYSTEM},
                        {"role": "user", "content": it["prompt"]},
                        {"role": "assistant", "content": it["answer"]}]
                text = tok.apply_chat_template(msgs, tokenize=False)
                ids = tok(text, return_tensors="pt").input_ids.cuda()
                p_ids = tok(tok.apply_chat_template(msgs[:2], tokenize=False,
                                                    add_generation_prompt=True),
                            return_tensors="pt").input_ids.cuda()
                logits = model(ids).logits[:, p_ids.shape[1] - 1:-1].float()
                target = ids[:, p_ids.shape[1]:]
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1))
                (loss / args.accum).backward()
                run += float(loss)
                step += 1
                if (i + 1) % args.accum == 0:
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)
                if (i + 1) % 40 == 0:
                    print(f"  ep{ep} {i+1}/{len(train)} loss={run/40:.4f}", flush=True)
                    run = 0.0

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
        print(f"[write] {out}")

    model.eval()
    report = {}
    for name in ("test_seen_para", "test_unseen_ent"):
        acc, detail = eval_facts(model, tok, DATA / f"{name}.jsonl")
        report[name] = round(acc, 4)
        print(f"[eval] {name} = {acc*100:.1f}%")
        (ROOT / "results" / "tables").mkdir(parents=True, exist_ok=True)
        with (ROOT / "results" / "tables" / f"sft_{name}_detail.jsonl").open("w", encoding="utf-8") as f:
            for d in detail:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
    (ROOT / "results" / "tables" / "sft_facts.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
