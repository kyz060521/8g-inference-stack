"""Depth pruning by explicit layer index (not just tail truncation).

Why: the tail layer is the *most* influential one on this model (skip-KL 118,
the highest of layers 2..27), while middle layers 10-16 are the most redundant
(skip-KL 11-14). Dropping index 12 and dropping the last layer are not the same
experiment, and the earlier collapse was caused by the latter.

  wsl -d vllm -- /opt/vllm/bin/python -m bench.prune_layers \
      --src models/qwen2.5-1.5b-instruct --drop 12 16 25 --out-root models/pruned
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--drop", nargs="+", type=int, required=True)
    ap.add_argument("--out-root", default=None)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    src = Path(args.src)
    out_root = Path(args.out_root) if args.out_root else src.parent
    made = []

    for idx in args.drop:
        dst = out_root / f"{src.name}-drop{idx}"
        if dst.exists():
            shutil.rmtree(dst)
        tok = AutoTokenizer.from_pretrained(src, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            src, torch_dtype=torch.float16, trust_remote_code=True
        )
        total = model.config.num_hidden_layers
        layers = list(model.model.layers)
        if idx >= total:
            print(f"[skip] drop={idx} >= {total}")
            continue
        kept = [l for i, l in enumerate(layers) if i != idx]
        model.model.layers = torch.nn.ModuleList(kept)
        model.config.num_hidden_layers = len(kept)
        dst.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(dst, safe_serialization=True)
        tok.save_pretrained(dst)
        n_params = sum(p.numel() for p in model.parameters())
        size_gb = sum(p.numel() * p.element_size() for p in model.parameters()) / 1e9
        (dst / "prune_meta.json").write_text(json.dumps({
            "src": str(src), "dropped_index": idx, "layers_kept": len(kept),
            "layers_original": total, "params": n_params,
            "weights_gb": round(size_gb, 3),
            "method": "drop one interior layer by importance score, no retraining",
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[ok] {dst.name}: {total} -> {len(kept)} layers, "
              f"params {n_params/1e9:.3f}B, weights {size_gb:.2f} GB")
        made.append(str(dst))
        del model
        torch.cuda.empty_cache()

    print(json.dumps({"variants": made}, ensure_ascii=False))


if __name__ == "__main__":
    main()
