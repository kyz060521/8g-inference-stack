"""Phase-level profiling + batch-scaling calibration on the real GPU.

Context: torch.profiler's CUPTI backend does not deliver CUDA kernel events in
this WSL2 setup (it records launches but zero kernel durations — see the
"probe" section of the output). Rather than report a broken timeline, this
script measures the two phases with CUDA events, which answers the question the
report actually needs:

  * prefill: 512 tokens -> latency, tok/s, achieved TFLOP/s  (compute-bound?)
  * decode:  1 token/step -> latency, tok/s, achieved GB/s   (bandwidth-bound?)
  * batch scaling: decode at batch 1/4/8 -> per-step cost and aggregate tok/s,
    which shows that the weight read is amortised across sequences.

It also records how many kernels are launched per token (from the CPU-side
profiler), which is the one thing CUPTI still gives us here.

  wsl -d vllm -- /opt/vllm/bin/python -m bench.profile_kernels --model <path>
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch


def cuda_time(fn, warmup: int = 3, iters: int = 10) -> float:
    """Mean wall time of fn() in seconds, measured with CUDA events."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / 1000.0 / iters


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default="results/profiler")
    ap.add_argument("--prefill-tokens", type=int, default=512)
    ap.add_argument("--decode-steps", type=int, default=32)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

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

    result: dict = {
        "model": args.model,
        "params_b": round(n_params / 1e9, 3),
        "weights_gb": round(weights_gb, 3),
        "device": torch.cuda.get_device_name(0),
        "prefill_tokens": int(ids.shape[1]),
        "decode_steps": args.decode_steps,
    }

    # ---- prefill -----------------------------------------------------------
    with torch.no_grad():
        prefill_s = cuda_time(lambda: model(ids))
    flops = 2.0 * n_params * int(ids.shape[1])
    result["prefill"] = {
        "latency_ms": round(prefill_s * 1000, 2),
        "tokens_per_s": round(int(ids.shape[1]) / prefill_s, 1),
        "ms_per_token": round(prefill_s * 1000 / int(ids.shape[1]), 4),
        "tflops_achieved": round(flops / prefill_s / 1e12, 2),
        "gbps_effective": round(weights_gb / prefill_s, 1),
    }

    # ---- decode: batch scaling -------------------------------------------
    with torch.no_grad():
        base = model(ids[:, :64])
        past = base.past_key_values
        past = tuple((k.repeat(1, 1, 1, 1), v.repeat(1, 1, 1, 1)) for k, v in past)

    scaling = []
    for batch in (1, 4, 8):
        state = {
            "pkv": tuple((k.repeat(batch, 1, 1, 1), v.repeat(batch, 1, 1, 1)) for k, v in past),
            "cur": ids[:, :1].repeat(batch, 1),
        }

        def step(state=state):
            with torch.no_grad():
                o = model(input_ids=state["cur"], past_key_values=state["pkv"], use_cache=True)
            state["pkv"] = o.past_key_values
            state["cur"] = o.logits[:, -1:, :].argmax(-1)

        s = cuda_time(step, warmup=2, iters=args.decode_steps)
        per_step_ms = s * 1000
        scaling.append({
            "batch": batch,
            "ms_per_step": round(per_step_ms, 3),
            "ms_per_token": round(per_step_ms / batch, 3),
            "aggregate_tokens_per_s": round(batch / s, 1),
            "gbps_effective": round(weights_gb / s, 1),
        })
    result["decode_scaling"] = scaling

    # ---- CUPTI probe (documented limitation) ------------------------------
    probe = {"kineto_available": torch.profiler.profiler.kineto_available(),
             "kernel_events": 0, "launch_calls": 0, "note": ""}
    try:
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CUDA,
                        torch.profiler.ProfilerActivity.CPU]
        ) as prof:
            with torch.no_grad():
                model(ids)
            torch.cuda.synchronize()
        evs = prof.events()
        probe["kernel_events"] = sum(
            1 for e in evs if getattr(e, "device_type", None) and str(e.device_type).endswith("CUDA"))
        probe["launch_calls"] = sum(1 for e in evs if "cudaLaunchKernel" in e.name)
        if probe["kernel_events"] == 0:
            probe["note"] = ("CUPTI produced no CUDA kernel events in this WSL2 setup; "
                             "phase timings above come from CUDA events instead.")
        prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=40)
    except Exception as exc:  # noqa: BLE001
        probe["note"] = f"profiler failed: {exc}"
    result["cupti_probe"] = probe

    (out / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                      encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"\n[write] {out/'summary.json'}")


if __name__ == "__main__":
    main()
