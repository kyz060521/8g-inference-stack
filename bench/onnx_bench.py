"""ONNX Runtime benchmark: the "convert and run on another engine" path.

Fills the missing link between "PyTorch checkpoint" and "deployed artifact":
  torch checkpoint -> ONNX (optimum) -> INT8 dynamic quantization -> ORT runtime

We report TTFT, decode tok/s and on-disk size for fp32 vs INT8, on CPU, because
that is the realistic edge target here (the 8 GB GPU is already busy with vLLM),
and compare with PyTorch-CPU as a sanity baseline.

  wsl -d vllm -- /opt/vllm/bin/python -m bench.onnx_bench \
      --model out/onnx/qwen2.5-0.5b --int8 out/onnx/qwen2.5-0.5b-int8
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "tables" / "onnx_bench.json"
PROMPT = "用一句话解释什么是 KV 缓存，并说明它为什么随上下文长度线性增长。"


def dir_size_gb(p: Path) -> float:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e9


def bench(ort_model, tok, n_new: int, reps: int) -> dict:
    """Engine-agnostic timing: TTFT and per-token decode from two generate() runs.

    generate(1) = prefill + 1 decode; generate(n) = prefill + n decodes.
    So per-token decode = (t_n - t_1) / (n - 1) and TTFT = t_1 - decode.
    """
    ids = tok(PROMPT, return_tensors="pt").input_ids
    ort_model.generate(ids, max_new_tokens=4, do_sample=False)  # warmup
    ttfts, tpss = [], []
    for _ in range(reps):
        t0 = time.perf_counter()
        ort_model.generate(ids, max_new_tokens=1, do_sample=False)
        t1 = time.perf_counter()
        ort_model.generate(ids, max_new_tokens=n_new, do_sample=False)
        t2 = time.perf_counter()
        per_tok = (t2 - t1) / max(1, n_new - 1)
        ttft = (t1 - t0) - per_tok
        ttfts.append(max(ttft, 0.0) * 1000)
        tpss.append(1.0 / per_tok if per_tok > 0 else 0.0)
    return {
        "prompt_tokens": int(ids.shape[1]),
        "ttft_ms": round(statistics.median(ttfts), 1),
        "decode_tps": round(statistics.median(tpss), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--int8", default=None)
    ap.add_argument("--n-new", type=int, default=32)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--quantize-only", action="store_true")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    result: dict = {}

    if args.int8 and not Path(args.int8).exists():
        from onnxruntime.quantization import QuantType, quantize_dynamic

        print("[quant] dynamic INT8 ...")
        t0 = time.time()
        Path(args.int8).mkdir(parents=True, exist_ok=True)
        quantize_dynamic(model_input=str(Path(args.model) / "model.onnx"),
                         model_output=str(Path(args.int8) / "model.onnx"),
                         weight_type=QuantType.QInt8,
                         use_external_data_format=True)
        print(f"[quant] done in {time.time()-t0:.0f}s")
        for f in Path(args.model).glob("*.json*"):
            (Path(args.int8) / f.name).write_bytes(f.read_bytes())
        for f in Path(args.model).glob("*.txt"):
            (Path(args.int8) / f.name).write_bytes(f.read_bytes())

    if args.quantize_only:
        return

    from optimum.onnxruntime import ORTModelForCausalLM

    print("[load] fp32 ...")
    m32 = ORTModelForCausalLM.from_pretrained(args.model, provider="CPUExecutionProvider")
    result["fp32"] = {**bench(m32, tok, args.n_new, args.reps),
                      "size_gb": round(dir_size_gb(Path(args.model)), 2)}
    print("fp32:", json.dumps(result["fp32"], ensure_ascii=False))

    if args.int8 and Path(args.int8).exists():
        print("[load] int8 ...")
        m8 = ORTModelForCausalLM.from_pretrained(args.int8, provider="CPUExecutionProvider")
        result["int8"] = {**bench(m8, tok, args.n_new, args.reps),
                          "size_gb": round(dir_size_gb(Path(args.int8)), 2)}
        print("int8:", json.dumps(result["int8"], ensure_ascii=False))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[write] {OUT}")


if __name__ == "__main__":
    main()
