"""Evaluate a model with vLLM's in-process LLM API (no HTTP / no ZMQ).

The OpenAI server cannot start in this WSL box (`ZMQError: Operation not
supported` when the engine subprocess spins up), so this path loads the engine
directly in the current process. Same judge, same greedy decoding, so results are
comparable with compression.csv.

  wsl -d vllm -- /opt/vllm/bin/python -m bench.eval_vllm \\
      --model models/qwen2.5-7b-instruct-awq \\
      --tag prune7b-base --layers 28 --weights-gb 5.2 --params-b 7.62
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval.judge import judge  # noqa: E402

OUT = ROOT / "results" / "tables" / "compression.csv"
FIELDS = ["tag", "layers", "params_b", "weights_gb", "accuracy", "arith", "extract",
          "longctx", "format", "knowledge", "eval_median_s", "prefill_ms",
          "decode_ms_per_step", "decode_tps", "decode_gbps"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--dataset", default="eval/dataset/eval_cn_120.jsonl")
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--max-model-len", type=int, default=1024)
    ap.add_argument("--layers", type=int, default=28)
    ap.add_argument("--params-b", type=float, default=7.62)
    ap.add_argument("--weights-gb", type=float, default=5.2)
    ap.add_argument("--quantization", default="awq_marlin")
    ap.add_argument("--gpu-util", type=float, default=0.95)
    ap.add_argument("--max-num-seqs", type=int, default=2)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    items = [json.loads(l) for l in (ROOT / args.dataset).open(encoding="utf-8")]
    tok = AutoTokenizer.from_pretrained(args.model)
    llm = LLM(model=args.model, quantization=args.quantization,
              max_model_len=args.max_model_len, gpu_memory_utilization=args.gpu_util,
              max_num_seqs=args.max_num_seqs,
              enforce_eager=True, swap_space=2, disable_log_stats=True)

    prompts = [tok.apply_chat_template([{"role": "user", "content": it["prompt"]}],
                                       tokenize=False, add_generation_prompt=True)
               for it in items]
    sp = SamplingParams(temperature=0, max_tokens=args.max_tokens)

    t0 = time.time()
    outs = llm.generate(prompts, sp)
    total_s = time.time() - t0

    per_cat, lat = {}, []
    for it, o in zip(items, outs):
        ans = o.outputs[0].text
        ok, _ = judge(it, ans)
        per_cat.setdefault(it["cat"], []).append(int(ok))
        lat.append(o.metrics.finished_time - o.metrics.arrival_time if o.metrics else 0)

    n = len(items)
    acc = sum(sum(v) for v in per_cat.values()) / n
    ntok = sum(len(o.outputs[0].token_ids) for o in outs)
    row = {
        "tag": args.tag, "layers": args.layers, "params_b": args.params_b,
        "weights_gb": args.weights_gb, "accuracy": round(acc, 4),
        "arith": round(sum(per_cat.get("arith", [0])) / max(1, len(per_cat.get("arith", [1]))), 4),
        "extract": round(sum(per_cat.get("extract", [0])) / max(1, len(per_cat.get("extract", [1]))), 4),
        "longctx": round(sum(per_cat.get("longctx", [0])) / max(1, len(per_cat.get("longctx", [1]))), 4),
        "format": round(sum(per_cat.get("format", [0])) / max(1, len(per_cat.get("format", [1]))), 4),
        "knowledge": "",
        "eval_median_s": round(sorted(lat)[n // 2], 3) if any(lat) else "",
        "prefill_ms": "", "decode_ms_per_step": "",
        "decode_tps": round(ntok / total_s, 1), "decode_gbps": "",
    }
    new = not OUT.exists()
    with OUT.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
    print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
