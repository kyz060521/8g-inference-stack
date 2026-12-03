"""Multi-adapter SFT: one small LoRA per attribute, routed by keyword.

Motivation: a single rank-16 adapter had to carry 5 attributes x 8 devices and
cost 4.2pp of general ability. Splitting the task into 5 tiny adapters means each
adapter only ever sees 32 fact pairs, and — more importantly — an unrelated query
never loads any adapter at all, so the base model keeps serving general traffic
untouched.

Honest measurement, three numbers:
  facts_routed   accuracy when the router picks the right attribute adapter
  general_on     the 120-item eval with an adapter *forcibly* active (worst case,
                 i.e. what happens if the router misroutes a general question)
  general_base   the 120-item eval with no adapter (what general traffic sees in
                 production when no keyword matches)

  wsl -d vllm -- /opt/vllm/bin/python -m bench.sft_multi_adapter
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "eval" / "dataset" / "sft_facts"
REPLAY = ROOT / "eval" / "dataset" / "replay" / "general_sft.jsonl"
ADAPTER_DIR = ROOT / "models" / "sft" / "adapters"
OUT = ROOT / "results" / "tables" / "sft_multi_adapter.json"

SYSTEM = "你是设备参数助手。回答要简短，只给数值和单位。"
KEYWORDS = {
    "额定功率": ["功率"],
    "保修年限": ["保修"],
    "工作温度上限": ["温度"],
    "整机重量": ["重量"],
    "防护等级": ["防护"],
}
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class LoRALinear(torch.nn.Module):
    def __init__(self, base: torch.nn.Linear, r: int = 8, alpha: int = 16):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        dev = base.weight.device
        # A random, B zero: standard LoRA init. With both zero the gradients are
        # identically zero (dL/dB ~ A = 0 and dL/dA ~ B = 0) and nothing trains.
        self.A = torch.nn.Parameter(torch.randn(r, base.in_features, dtype=torch.float32, device=dev) * 0.01)
        self.B = torch.nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32, device=dev))
        self.scale = alpha / r

    def forward(self, x):
        out = self.base(x)
        lora = (x.to(self.A.dtype) @ self.A.t()) @ self.B.t()
        return out + (lora * self.scale).to(out.dtype)

    def randomize(self):
        """Fresh trainable adapter: A random, B zero."""
        with torch.no_grad():
            self.A.normal_(0, 0.01)
            self.B.zero_()

    def clear(self):
        """Identity adapter (A = B = 0) -> model behaves as the base model."""
        with torch.no_grad():
            self.A.zero_()
            self.B.zero_()


def inject(model, r: int) -> list[LoRALinear]:
    mods = []
    for name, module in list(model.named_modules()):
        if isinstance(module, torch.nn.Linear) and any(t in name for t in TARGETS):
            parent_name, _, child = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            wrap = LoRALinear(module, r, r * 2)
            setattr(parent, child, wrap)
            mods.append(wrap)
    return mods


def route(prompt: str) -> str | None:
    for attr, kws in KEYWORDS.items():
        if any(k in prompt for k in kws):
            return attr
    return None


def chat(tok, prompt: str, answer: str | None = None):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
    if answer is not None:
        msgs.append({"role": "assistant", "content": answer})
        return tok.apply_chat_template(msgs, tokenize=False)
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def train_one(model, mods, tok, samples, epochs, lr, accum=4):
    for m in mods:
        m.randomize()
    for p in model.parameters():
        p.requires_grad_(False)
    trainable = []
    for m in mods:
        m.A.requires_grad_(True)
        m.B.requires_grad_(True)
        trainable += [m.A, m.B]
    opt = torch.optim.AdamW(trainable, lr=lr)
    model.train()
    step = 0
    for _ in range(epochs):
        random.shuffle(samples)
        opt.zero_grad(set_to_none=True)
        run = 0.0
        for i, s in enumerate(samples):
            ids = tok(chat(tok, s["prompt"], s["answer"]), return_tensors="pt").input_ids.cuda()
            p_ids = tok(chat(tok, s["prompt"]), return_tensors="pt").input_ids.cuda()
            logits = model(ids).logits[:, p_ids.shape[1] - 1:-1].float()
            target = ids[:, p_ids.shape[1]:]
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1))
            (loss / accum).backward()
            run += float(loss)
            step += 1
            if (i + 1) % accum == 0:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
    return step


@torch.no_grad()
def gen(model, tok, prompt: str, max_new: int = 24) -> str:
    ids = tok(chat(tok, prompt), return_tensors="pt").input_ids.cuda()
    out = model.generate(ids, max_new_tokens=max_new, do_sample=False,
                         pad_token_id=tok.eos_token_id)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)


def norm(s: str) -> str:
    import unicodedata
    s = unicodedata.normalize("NFKC", s).strip().lower()
    return re.sub(r"[\s，。、；：！？“”‘’（）()\[\]{}<>\"'`~!@#$%^&*_+=|\\/?,.:;-]+", "", s)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/qwen2.5-1.5b-instruct")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--replay", type=int, default=160, help="replay samples per adapter (0 = none)")
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, trust_remote_code=True
    ).cuda()
    mods = inject(model, args.rank)
    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[lora] {len(mods)} adapters-wrapped modules, rank={args.rank}")

    train = [json.loads(l) for l in (DATA / "train.jsonl").open(encoding="utf-8")]
    by_attr: dict[str, list[dict]] = {}
    for r in train:
        by_attr.setdefault(r["attr"], []).append(r)
    replay_pool = [json.loads(l) for l in REPLAY.open(encoding="utf-8")] if args.replay else []

    paths = {}
    for attr, samples in by_attr.items():
        path = ADAPTER_DIR / f"{attr}.pt"
        paths[attr] = path
        if args.eval_only and path.exists():
            continue
        mix = samples + (random.Random(7).sample(replay_pool, min(args.replay, len(replay_pool)))
                         if replay_pool else [])
        rng = random.Random(11)
        rng.shuffle(mix)
        steps = train_one(model, mods, tok, mix, args.epochs, args.lr)
        torch.save([{k: v.detach().clone().cpu() for k, v in
                     {"A": m.A, "B": m.B}.items()} for m in mods], path)
        print(f"[train] {attr}: {len(samples)} facts + {len(mix)-len(samples)} replay, "
              f"{steps} steps -> {path.name}", flush=True)

    def load(attr: str):
        state = torch.load(paths[attr], weights_only=True)
        with torch.no_grad():
            for m, s in zip(mods, state):
                m.A.copy_(s["A"].cuda())
                m.B.copy_(s["B"].cuda())

    def clear():
        for m in mods:
            m.clear()

    model.eval()
    result = {}
    # ---- facts, routed ----
    hits = total = 0
    for split in ("test_seen_para", "test_unseen_ent"):
        items = [json.loads(l) for l in (DATA / f"{split}.jsonl").open(encoding="utf-8")]
        for it in items:
            attr = it.get("attr") or route(it["prompt"])
            if attr in paths:
                load(attr)
            else:
                clear()
            ans = gen(model, tok, it["prompt"])
            hits += norm(it["answer"]) in norm(ans)
            total += 1
        print(f"[facts] {split}: {hits/max(1,total)*100:.1f}% cumulative", flush=True)
    result["facts_routed"] = round(hits / max(1, total), 4)
    result["facts_total"] = total

    # ---- general eval, adapter forcibly ON (worst case) ----
    import sys
    sys.path.insert(0, str(ROOT))
    from eval.judge import judge

    data = [json.loads(l) for l in
            (ROOT / "eval" / "dataset" / "eval_cn.jsonl").open(encoding="utf-8")]
    worst_hits = 0
    load("额定功率")
    for it in data:
        ans = gen(model, tok, it["prompt"], max_new=96)
        ok, _ = judge(it, ans)
        worst_hits += bool(ok)
    result["general_adapter_on"] = round(worst_hits / len(data), 4)
    print(f"[general] adapter always on: {result['general_adapter_on']*100:.1f}%", flush=True)

    # ---- general eval, no adapter (production path for unmatched queries) ----
    clear()
    base_hits = 0
    for it in data:
        ans = gen(model, tok, it["prompt"], max_new=96)
        ok, _ = judge(it, ans)
        base_hits += bool(ok)
    result["general_base"] = round(base_hits / len(data), 4)
    print(f"[general] no adapter: {result['general_base']*100:.1f}%", flush=True)

    result.update({"rank": args.rank, "lr": args.lr, "epochs": args.epochs,
                   "replay_per_adapter": args.replay, "n_adapters": len(paths)})
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"[write] {OUT}")


if __name__ == "__main__":
    main()
