"""Depth pruning: drop trailing decoder layers and re-save the model.

This is ``structured`` pruning at the coarsest granularity — whole layers — which
needs no retraining and is what "layer dropping" papers do as a baseline. It is
the honest first experiment: it shows how much quality the model loses per layer
removed and how much faster it gets, without any recovery training.

  wsl -d vllm -- /opt/vllm/bin/python -m bench.prune_depth \
      --src models/qwen2.5-1.5b-instruct --keep 24 20 16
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
    ap.add_argument("--keep", nargs="+", type=int, required=True)
    ap.add_argument("--out-root", default=None)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    src = Path(args.src)
    out_root = Path(args.out_root) if args.out_root else src.parent
    made = []

    for keep in args.keep:
        dst = out_root / f"{src.name}-L{keep}"
        if dst.exists():
            shutil.rmtree(dst)
        tok = AutoTokenizer.from_pretrained(src, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            src, torch_dtype=torch.float16, trust_remote_code=True
        )
        total = model.config.num_hidden_layers
        if keep >= total:
            print(f"[skip] keep={keep} >= {total}")
            continue
        kept = list(model.model.layers)[:keep]
        model.model.layers = torch.nn.ModuleList(kept)
        model.config.num_hidden_layers = keep
        # keep rope / head config untouched: only depth changes
        dst.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(dst, safe_serialization=True)
        tok.save_pretrained(dst)
        n_params = sum(p.numel() for p in model.parameters())
        size_gb = sum(p.numel() * p.element_size() for p in model.parameters()) / 1e9
        (dst / "prune_meta.json").write_text(json.dumps({
            "src": str(src), "layers_kept": keep, "layers_original": total,
            "params": n_params, "weights_gb": round(size_gb, 3),
            "method": "drop trailing decoder layers (no retraining)",
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[ok] {dst.name}: layers {total} -> {keep}, "
              f"params {n_params/1e9:.3f}B, weights {size_gb:.2f} GB")
        made.append(str(dst))
        del model
        torch.cuda.empty_cache()

    print(json.dumps({"variants": made}, ensure_ascii=False))


if __name__ == "__main__":
    main()
