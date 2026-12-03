"""Eager vs torch.compile (TorchInductor + CUDA graphs) on the same 1.5B decode.

Motivation: the phase profiler showed eager PyTorch decode reaching only
119 GB/s while llama.cpp reaches 242 GB/s on the identical card. This script
tests whether the compiler stack closes that gap: TorchInductor fuses the
elementwise chain and `mode="reduce-overhead"` turns the decode step into CUDA
graphs, removing per-token launch overhead.

Shape note: the decode loop keeps the cache length fixed (a real generate()
grows it and would trigger recompiles), which is exactly the regime where CUDA
graphs are legal and where the launch-overhead saving shows up.

  wsl -d vllm -- bash scripts/run_compile.sh
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch


def cuda_time(fn, warmup=3, iters=20) -> float:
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
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default="results/tables/torch_compile.csv")
    ap.add_argument("--prefill-tokens", type=int, default=512)
    ap.add_argument("--steps", type=int, default=32)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, trust_remote_code=True
    ).cuda().eval()

    n_params = sum(p.numel() for p in model.parameters())
    weights_gb = sum(p.numel() * p.element_size() for p in model.parameters()) / 1e9
    text = "推理服务的性能由请求排队、上下文预填充与逐 token 解码共同决定。" * 60
    ids = tok(text, return_tensors="pt", truncation=True,
              max_length=args.prefill_tokens)["input_ids"].cuda()

    # one fixed-shape decode step: same cache length every call (CUDAGraph-friendly)
    with torch.no_grad():
        base = model(ids)
    past = base.past_key_values
    past = tuple((k, v) for k, v in past)
    next_tok = base.logits[:, -1:, :].argmax(-1)

    def decode_step(m):
        with torch.no_grad():
            return m(input_ids=next_tok, past_key_values=past, use_cache=True)

    results = {}

    # ---- eager -----------------------------------------------------------
    eager_prefill = cuda_time(lambda: model(ids))
    eager_step = cuda_time(lambda: decode_step(model))
    results["eager"] = {
        "prefill_ms": round(eager_prefill * 1000, 2),
        "prefill_tflops": round(2.0 * n_params * ids.shape[1] / eager_prefill / 1e12, 2),
        "decode_ms_per_step": round(eager_step * 1000, 3),
        "decode_tps": round(1 / eager_step, 1),
        "decode_gbps": round(weights_gb / eager_step, 1),
    }

    # ---- compiled --------------------------------------------------------
    try:
        compiled = torch.compile(model, mode="reduce-overhead", dynamic=False)
        # warmup triggers compilation + graph capture
        compile_prefill = None
        with torch.no_grad():
            compiled(ids)
            decode_step(compiled)
        torch.cuda.synchronize()
        compile_prefill = cuda_time(lambda: compiled(ids), warmup=2, iters=10)
        comp_step = cuda_time(lambda: decode_step(compiled), warmup=3, iters=20)
        results["compiled"] = {
            "prefill_ms": round(compile_prefill * 1000, 2),
            "prefill_tflops": round(2.0 * n_params * ids.shape[1] / compile_prefill / 1e12, 2),
            "decode_ms_per_step": round(comp_step * 1000, 3),
            "decode_tps": round(1 / comp_step, 1),
            "decode_gbps": round(weights_gb / comp_step, 1),
        }
    except Exception as exc:  # noqa: BLE001
        results["compiled"] = {"error": f"{type(exc).__name__}: {exc}"[:400]}

    e, c = results["eager"], results.get("compiled", {})
    rows = []
    for label, r in (("eager", e), ("torch.compile", c)):
        rows.append({
            "mode": label,
            "prefill_ms": r.get("prefill_ms", ""),
            "prefill_tflops": r.get("prefill_tflops", ""),
            "decode_ms_per_step": r.get("decode_ms_per_step", ""),
            "decode_tps": r.get("decode_tps", ""),
            "decode_gbps": r.get("decode_gbps", ""),
            "error": r.get("error", ""),
        })

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)
    (out.parent / "torch_compile_meta.json").write_text(
        json.dumps({"gpu": torch.cuda.get_device_name(0),
                    "torch": torch.__version__,
                    "weights_gb": round(weights_gb, 3),
                    "prefill_tokens": int(ids.shape[1])}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))
    print(f"[write] {out}")


if __name__ == "__main__":
    main()
