"""Evaluate any OpenAI-compatible endpoint on our datasets.

Used for the AWQ 7B pruning study: vLLM serves the model, so we never need to
load a 4-bit model through transformers. Greedy decoding, same judge as the
transformers path, so numbers are comparable with compression.csv.

  python -m bench.eval_openai --base-url http://127.0.0.1:8015 --model qwen7b-awq \\
      --tag prune7b-base --dataset eval/dataset/eval_cn_120.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval.judge import judge  # noqa: E402

OUT = ROOT / "results" / "tables" / "compression.csv"
FIELDS = ["tag", "layers", "params_b", "weights_gb", "accuracy", "arith", "extract",
          "longctx", "format", "knowledge", "eval_median_s", "prefill_ms",
          "decode_ms_per_step", "decode_tps", "decode_gbps"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8015")
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--dataset", default="eval/dataset/eval_cn_120.jsonl")
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--layers", type=int, default=28)
    ap.add_argument("--params-b", type=float, default=7.62)
    ap.add_argument("--weights-gb", type=float, default=5.2)
    args = ap.parse_args()

    items = [json.loads(l) for l in (ROOT / args.dataset).open(encoding="utf-8")]
    base = args.base_url.rstrip("/")
    c = httpx.Client(timeout=180, trust_env=False)

    # warm up
    c.post(f"{base}/v1/chat/completions", json={
        "model": args.model, "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 4, "temperature": 0})

    per_cat, lat, toks = {}, [], []
    for i, it in enumerate(items):
        t0 = time.time()
        r = c.post(f"{base}/v1/chat/completions", json={
            "model": args.model,
            "messages": [{"role": "user", "content": it["prompt"]}],
            "max_tokens": args.max_tokens, "temperature": 0, "top_p": 1,
        })
        dt = time.time() - t0
        ans = r.json()["choices"][0]["message"]["content"]
        ntok = r.json().get("usage", {}).get("completion_tokens", 0)
        ok, _ = judge(it, ans)
        per_cat.setdefault(it["cat"], []).append(int(ok))
        lat.append(dt)
        toks.append(ntok)
        if (i + 1) % 30 == 0:
            acc = sum(sum(v) for v in per_cat.values()) / (i + 1)
            print(f"  {i+1}/{len(items)} acc={acc*100:.1f}%", flush=True)

    n = len(items)
    acc = sum(sum(v) for v in per_cat.values()) / n
    med = sorted(lat)[n // 2]
    # approximate decode speed: (latency - first-token) is unknown from this API,
    # so report tokens/latency as an end-to-end rate and label it as such
    e2e_tps = sum(toks) / sum(lat)
    row = {
        "tag": args.tag, "layers": args.layers, "params_b": args.params_b,
        "weights_gb": args.weights_gb, "accuracy": round(acc, 4),
        "arith": round(sum(per_cat.get("arith", [0])) / max(1, len(per_cat.get("arith", [1]))), 4),
        "extract": round(sum(per_cat.get("extract", [0])) / max(1, len(per_cat.get("extract", [1]))), 4),
        "longctx": round(sum(per_cat.get("longctx", [0])) / max(1, len(per_cat.get("longctx", [1]))), 4),
        "format": round(sum(per_cat.get("format", [0])) / max(1, len(per_cat.get("format", [1]))), 4),
        "knowledge": "",
        "eval_median_s": round(med, 3), "prefill_ms": "", "decode_ms_per_step": "",
        "decode_tps": round(e2e_tps, 1), "decode_gbps": "",
    }
    new = not OUT.exists()
    with OUT.open("a", encoding="utf-8", newline="") as f:
        import csv
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
    print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
