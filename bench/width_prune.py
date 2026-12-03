"""Width pruning of the MLP intermediate dimension (Qwen2.5-1.5B).

Why width instead of depth: each decoder layer is ~2/3 MLP, and the MLP's
`intermediate_size` (8960) is where the redundancy lives. Removing one whole
layer buys only 3% of the weights; removing 30% of every MLP's intermediate
channels buys ~20% -- which is the first pruning axis on this model where a
speed effect could actually be measured, because decode is bandwidth-bound.

Importance per channel = mean(|activation|) x ||down_proj column|| (Wanda-style),
computed on the same training-side calibration data used elsewhere.

Slicing: gate_proj rows, up_proj rows, down_proj columns, and config
intermediate_size. No retraining here -- that is a separate step so we can see
how much damage the slice alone does.

  wsl -d vllm -- /opt/vllm/bin/python -m bench.width_prune \\
      --model models/qwen2.5-1.5b-instruct --ratio 0.3 \\
      --out ./models/width-prune-30
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/qwen2.5-1.5b-instruct")
    ap.add_argument("--ratio", type=float, default=0.3, help="fraction of intermediate channels to drop")
    ap.add_argument("--calib", type=int, default=64)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    src = ROOT / args.model
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(src, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        src, torch_dtype=torch.float16, trust_remote_code=True).cuda().eval()

    rows = [json.loads(l) for l in (ROOT / "results" / "teacher7b_cache.jsonl").open(encoding="utf-8")]
    texts = [r["prompt"] + "\n" + r["answer"] for r in rows[: args.calib]]
    batch = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=192)
    ids = batch["input_ids"].cuda()
    mask = batch["attention_mask"].cuda()

    # collect mean |activation| entering down_proj for every layer
    acts: dict[int, torch.Tensor] = {}

    def make_hook(idx: int):
        def hook(_m, inp, _out):
            x = inp[0].detach().float()
            m = mask.unsqueeze(-1).float()
            acts[idx] = (x.abs() * m).sum(dim=(0, 1)) / m.sum()
        return hook

    handles = [layer.mlp.down_proj.register_forward_hook(make_hook(i))
               for i, layer in enumerate(model.model.layers)]
    with torch.no_grad():
        model(input_ids=ids, attention_mask=mask)
    for h in handles:
        h.remove()

    keep_counts = []
    for i, layer in enumerate(model.model.layers):
        gate = layer.mlp.gate_proj
        up = layer.mlp.up_proj
        down = layer.mlp.down_proj
        score = acts[i] * down.weight.float().abs().norm(dim=0)   # (intermediate,)
        k = int(score.numel() * (1 - args.ratio))
        keep = torch.topk(score, k).indices.sort().values.to(gate.weight.device)
        keep_counts.append(k)
        layer.mlp.gate_proj = torch.nn.Linear(gate.in_features, k, bias=False,
                                              device=gate.weight.device, dtype=gate.weight.dtype)
        layer.mlp.gate_proj.weight.data = gate.weight.data[keep].clone()
        layer.mlp.up_proj = torch.nn.Linear(up.in_features, k, bias=False,
                                            device=up.weight.device, dtype=up.weight.dtype)
        layer.mlp.up_proj.weight.data = up.weight.data[keep].clone()
        layer.mlp.down_proj = torch.nn.Linear(k, down.out_features, bias=False,
                                             device=down.weight.device, dtype=down.weight.dtype)
        layer.mlp.down_proj.weight.data = down.weight.data[:, keep].clone()
        if i == 0:
            print(f"[layer0] intermediate {gate.out_features} -> {k}", flush=True)

    model.config.intermediate_size = keep_counts[0]
    model.half().save_pretrained(out, safe_serialization=True)
    tok.save_pretrained(out)
    meta = {"source": str(src), "ratio": args.ratio, "calib": args.calib,
            "intermediate": int(model.config.intermediate_size),
            "keep_counts_unique": sorted(set(keep_counts))}
    (out / "width_prune_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                               encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    main()
