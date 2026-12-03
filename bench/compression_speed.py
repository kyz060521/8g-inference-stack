"""Clean decode-speed pass for compressed variants.

Why a second script: the accuracy harness generates for ~5 minutes before it
times the decode step, and on a 78 W laptop that leaves the GPU throttled — the
same pruned model measured 36.6 and 28.9 tok/s in two runs. Speed has to be
measured in a dedicated pass: load, warm up, sample clocks, then time.

  wsl -d vllm -- /opt/vllm/bin/python -m bench.compression_speed --dirs a b c
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "tables" / "compression_speed.csv"


def nvidia(fields: str) -> str:
    exe = shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi"
    try:
        return subprocess.run([exe, f"--query-gpu={fields}", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return ""


def cuda_time(fn, warmup=5, iters=20) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / 1000.0 / iters


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--tags", nargs="*", default=None)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows = []
    for i, d in enumerate(args.dirs):
        tag = args.tags[i] if args.tags and i < len(args.tags) else Path(d).name
        tok = AutoTokenizer.from_pretrained(d, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            d, torch_dtype=torch.float16, trust_remote_code=True
        ).cuda().eval()

        text = "推理服务的性能由请求排队、上下文预填充与逐 token 解码共同决定。" * 80
        ids = tok(text, return_tensors="pt", truncation=True, max_length=args.ctx)["input_ids"].cuda()
        with torch.no_grad():
            base = model(ids)
        past = tuple(base.past_key_values)
        nxt = base.logits[:, -1:, :].argmax(-1)

        def step():
            with torch.no_grad():
                return model(input_ids=nxt, past_key_values=past, use_cache=True)

        decode_s = cuda_time(step)
        clock = nvidia("clocks.sm,power.draw,temperature.gpu")
        weights_gb = sum(p.numel() * p.element_size() for p in model.parameters()) / 1e9

        row = {
            "tag": tag,
            "layers": model.config.num_hidden_layers,
            "weights_gb": round(weights_gb, 3),
            "decode_ms_per_step": round(decode_s * 1000, 3),
            "decode_tps": round(1 / decode_s, 1),
            "decode_gbps": round(weights_gb / decode_s, 1),
            "clocks_power_temp": clock,
        }
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

        del model
        torch.cuda.empty_cache()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"[write] {out_path}")


if __name__ == "__main__":
    main()
