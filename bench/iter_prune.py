"""Iterative (greedy) layer pruning with re-scoring after every deletion.

Why iterative: the 1.5B experiment showed L12 and L16 are each "safe" alone
(88.3% / 85.0%), but deleting both together dropped to 85.0% -- layers interact,
so a one-shot ranking by initial scores is wrong. This script deletes one layer,
re-computes every remaining layer's importance, deletes the next, and so on.

Importance = skip-KL. For each candidate layer we replace its output with its
input (identity skip) and measure KL(base_logits || skipped_logits) on a small
calibration batch. A layer whose removal barely changes the output distribution
is a layer we can afford to lose.

  wsl -d vllm -- /opt/vllm/bin/python -m bench.iter_prune \\
      --model models/qwen2.5-1.5b-instruct --steps 8 --calib 32 \\
      --out-dir ./models/iter-prune
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]


def load_calib(tok, n: int, max_len: int = 192) -> torch.Tensor:
    rows = [json.loads(l) for l in (ROOT / "results" / "teacher7b_cache.jsonl").open(encoding="utf-8")]
    texts = [r["prompt"] + "\n" + r["answer"] for r in rows[: n * 2]]
    batch = tok(texts[:n], return_tensors="pt", padding=True, truncation=True,
                max_length=max_len)
    return batch["input_ids"].cuda(), batch["attention_mask"].cuda()


@torch.no_grad()
def layer_kl(model, ids, mask, layer_idx: int) -> float:
    """KL(base || skip-layer) measured on the last non-pad token of each row."""
    base = model(input_ids=ids, attention_mask=mask).logits[:, -1, :].float()
    base_lp = F.log_softmax(base, dim=-1)

    def hook(_m, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        src = inp[0]
        return (src,) + out[1:] if isinstance(out, tuple) else src

    handle = model.model.layers[layer_idx].register_forward_hook(hook)
    try:
        alt = model(input_ids=ids, attention_mask=mask).logits[:, -1, :].float()
    finally:
        handle.remove()
    alt_lp = F.log_softmax(alt, dim=-1)
    return float(F.kl_div(alt_lp, base_lp, log_target=True, reduction="batchmean"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/qwen2.5-1.5b-instruct")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--calib", type=int, default=32)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--save-every", type=int, default=1)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    src = ROOT / args.model
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(src, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        src, torch_dtype=torch.float16, trust_remote_code=True).cuda().eval()
    ids, mask = load_calib(tok, args.calib)

    record = {"source": str(src), "steps": [], "kept_layers": list(range(len(model.model.layers)))}
    for step in range(1, args.steps + 1):
        layers = model.model.layers
        scores = {}
        for i in range(len(layers)):
            scores[i] = layer_kl(model, ids, mask, i)
        drop = min(scores, key=scores.get)
        print(f"step {step}: drop layer {drop} "
              f"(KL={scores[drop]:.4f}, next={sorted(scores.values())[1]:.4f})", flush=True)
        prev = list(layers)
        del layers[drop]
        # renumber so the remaining layers are contiguous 0..N-1
        for new_i, layer in enumerate(layers):
            layer._layer_idx = new_i
        del prev[drop]
        model.config.num_hidden_layers = len(layers)
        if model.config.__dict__.get("max_window_layers"):
            model.config.max_window_layers = len(layers)
        record["steps"].append({"step": step, "dropped": drop,
                                "kl": {str(k): round(v, 6) for k, v in scores.items()},
                                "layers_left": len(layers)})
        if step % args.save_every == 0:
            dest = out_dir / f"step-{step}"
            model.half().save_pretrained(dest, safe_serialization=True)
            tok.save_pretrained(dest)
            print(f"  [save] {dest}", flush=True)
        if len(layers) <= 2:
            break

    (ROOT / "results" / "tables" / "iter_prune.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"steps": len(record["steps"]),
                      "dropped_order": [s["dropped"] for s in record["steps"]]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
