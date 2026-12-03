"""Delete whole decoder layers from an AWQ checkpoint, without re-quantising.

Why this works: AWQ stores per-module `qweight / qzeros / scales` grouped by
decoder layer. Deleting an entire layer removes a self-contained set of tensors,
so the remaining layers keep their quantisation parameters unchanged -- no
calibration needed. (Deleting *part* of a layer would require recalibration; we
never do that.)

  python -m bench.prune_awq --src <awq dir> --out <dir> --drop 12
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--drop", type=int, required=True, help="layer index to delete")
    args = ap.parse_args()

    src, out = Path(args.src), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    index = json.loads((src / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map: dict[str, str] = index["weight_map"]
    shards = sorted(set(weight_map.values()))
    drop_prefix = f"model.layers.{args.drop}."
    dropped = [k for k in weight_map if k.startswith(drop_prefix)]
    print(f"[drop] layer {args.drop}: {len(dropped)} tensors", flush=True)

    new_map, total = {}, 0
    for shard in shards:
        tensors = load_file(str(src / shard))
        keep: dict = {}
        for k, v in tensors.items():
            if k.startswith(drop_prefix):
                continue
            # renumber: every layer above the dropped one shifts down by 1, so the
            # remaining layers stay contiguous 0..N-1 (vLLM indexes by position)
            if k.startswith("model.layers."):
                rest = k[len("model.layers."):]
                idx_s, sep, tail = rest.partition(".")
                idx = int(idx_s)
                if idx > args.drop:
                    k = f"model.layers.{idx - 1}.{tail}"
            keep[k] = v
        del tensors
        for k in keep:
            new_map[k] = shard
            total += keep[k].numel() * keep[k].element_size()
        save_file(keep, str(out / shard), metadata={"format": "pt"})
        print(f"[write] {shard}: kept {len(keep)} tensors", flush=True)
        del keep

    (out / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": total}, "weight_map": new_map}, indent=2), encoding="utf-8")

    cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    cfg["num_hidden_layers"] -= 1
    (out / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")

    for f in ("generation_config.json", "tokenizer.json", "tokenizer_config.json",
              "vocab.json", "merges.txt", "LICENSE", "README.md"):
        if (src / f).exists():
            shutil.copy2(src / f, out / f)

    print(f"[done] {out}  layers={cfg['num_hidden_layers']}  bytes={total:,}")


if __name__ == "__main__":
    main()
