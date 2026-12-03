"""Continued pre-training (CPT) on a domain corpus, with a forgetting probe.

What this experiment can and cannot show:
  - it CAN show the domain perplexity dropping on held-out domain text
  - it CAN show the cost: perplexity on out-of-domain text (this project's Python
    sources) and accuracy on the 120-item eval
  - it CANNOT show "new knowledge" in the sense of facts; CPT shifts the
    distribution, it does not insert a fact table

Corpus: this project's own Chinese technical docs (README + docs/*.md), split into
512-token blocks, 90/10 train/held-out. OOD probe: Python source files of the
same project (code + English docstrings), which the CPT corpus never contains.

  wsl -d vllm -- /opt/vllm/bin/python -m bench.cpt \
      --model models/qwen2.5-0.5b-instruct --out models/cpt/domain-0.5b --steps 400
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
SEQ = 512


def load_chunks(tok, texts: list[str], seq: int = SEQ) -> list[torch.Tensor]:
    ids = []
    for t in texts:
        if not t.strip():
            continue
        enc = tok(t, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
        for i in range(0, enc.numel() - seq + 1, seq):
            ids.append(enc[i:i + seq])
    return ids


@torch.no_grad()
def ppl(model, chunks: list[torch.Tensor], limit: int = 24) -> float:
    model.eval()
    losses = []
    for c in chunks[:limit]:
        x = c.unsqueeze(0).cuda()
        out = model(x)
        losses.append(F.cross_entropy(
            out.logits[:, :-1, :].reshape(-1, out.logits.shape[-1]),
            x[:, 1:].reshape(-1)).item())
    return math.exp(sum(losses) / max(1, len(losses)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--extra-text", default=None)
    ap.add_argument("--extra-repeat", type=int, default=1)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float32, trust_remote_code=True
    ).cuda()

    doc_files = [ROOT / "README.md"] + sorted((ROOT / "docs").glob("*.md"))
    texts = [p.read_text(encoding="utf-8") for p in doc_files]
    chunks = load_chunks(tok, texts)
    rng = random.Random(2026)
    idx = list(range(len(chunks)))
    rng.shuffle(idx)
    n_test = max(4, len(chunks) // 10)
    test_chunks = [chunks[i] for i in idx[:n_test]]
    train_chunks = [chunks[i] for i in idx[n_test:]]
    # replay: general text is mixed into training only, never into the held-out
    # domain split, so domain PPL stays a clean measurement
    if args.extra_text:
        extra = Path(args.extra_text).read_text(encoding="utf-8")
        extra_chunks = load_chunks(tok, [extra])
        train_chunks = train_chunks + extra_chunks * args.extra_repeat
        print(f"[replay] +{len(extra_chunks)} blocks x{args.extra_repeat}")
    print(f"[data] {len(doc_files)} docs -> {len(chunks)} blocks "
          f"(train {len(train_chunks)}, held-out {len(test_chunks)})")

    py_texts = [p.read_text(encoding="utf-8") for p in sorted((ROOT / "bench").glob("*.py"))]
    ood_chunks = load_chunks(tok, py_texts, seq=SEQ)

    before_domain = ppl(model, test_chunks)
    before_ood = ppl(model, ood_chunks)
    print(f"[before] domain PPL={before_domain:.2f}  ood(code) PPL={before_ood:.2f}")

    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
    run = 0.0
    for step in range(1, args.steps + 1):
        batch = [rng.choice(train_chunks) for _ in range(args.batch)]
        x = torch.stack(batch).cuda()
        out = model(x)
        loss = F.cross_entropy(out.logits[:, :-1, :].reshape(-1, out.logits.shape[-1]),
                               x[:, 1:].reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        run += float(loss)
        if step % 50 == 0:
            print(f"  step {step}/{args.steps} loss={run/50:.4f} lr={sched.get_last_lr()[0]:.2e}",
                  flush=True)
            run = 0.0

    after_domain = ppl(model, test_chunks)
    after_ood = ppl(model, ood_chunks)
    row = {
        "model": args.model, "steps": args.steps, "lr": args.lr,
        "domain_ppl_before": round(before_domain, 2),
        "domain_ppl_after": round(after_domain, 2),
        "domain_delta_pct": round((after_domain / before_domain - 1) * 100, 2),
        "ood_ppl_before": round(before_ood, 2),
        "ood_ppl_after": round(after_ood, 2),
        "ood_delta_pct": round((after_ood / before_ood - 1) * 100, 2),
        "train_blocks": len(train_chunks), "test_blocks": len(test_chunks),
    }
    print(json.dumps(row, ensure_ascii=False, indent=2))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model.half().save_pretrained(out, safe_serialization=True)
    tok.save_pretrained(out)
    (ROOT / "results" / "tables").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "tables" / "cpt.json").write_text(
        json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[write] {out}")


if __name__ == "__main__":
    main()
