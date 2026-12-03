"""Run the eval set against a live endpoint and score it.

Judging is deliberately mechanical: exact string match after normalisation,
single-letter choice, and a JSON schema+value check. No LLM-as-judge, because a
second model's opinion is not reproducible across runs.

  python -m eval.run_eval --model qwen25-15b-q8 --tag q8 --limit 120
  python -m eval.run_eval --backend openai --base-url http://127.0.0.1:8001 \
      --model Qwen/Qwen2.5-1.5B-Instruct --tag vllm_fp16
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
import unicodedata
from pathlib import Path

from bench.client import chat_stream, new_client
from bench.openai_client import chat_stream_openai
from eval.judge import judge  # noqa: E402

HERE = Path(__file__).parent
DATASET = HERE / "dataset" / "eval_cn.jsonl"
OUTDIR = HERE.parent / "results" / "eval"


# judging lives in eval/judge.py so local (torch-only) runs can reuse it
def load_items(limit: int | None) -> list[dict]:
    items = [json.loads(line) for line in DATASET.open(encoding="utf-8")]
    return items[:limit] if limit else items


async def run(args) -> None:
    items = load_items(args.limit)
    sender = chat_stream if args.backend == "ollama" else chat_stream_openai
    client = new_client(limit=max(2, args.concurrency))
    sem = asyncio.Semaphore(args.concurrency)
    records: list[dict] = []

    async def one(item: dict) -> None:
        async with sem:
            t0 = time.perf_counter()
            r = await sender(
                client, args.base_url, args.model, item["prompt"],
                num_predict=args.max_tokens,
                num_ctx=args.num_ctx,
                temperature=0.0,
                seed=42,
            )
            dt = time.perf_counter() - t0
        ok, pred = (False, "<request failed>") if not r.ok else judge(item, r.text)
        records.append({
            "id": item["id"], "cat": item["cat"], "correct": bool(ok),
            "pred": pred, "raw": r.text[:300], "latency_s": round(dt, 3),
            "out_tokens": r.output_tokens, "error": r.error,
            "prompt_tokens": (r.server or {}).get("prompt_eval_count"),
        })

    await asyncio.gather(*(one(it) for it in items))
    await client.aclose()

    OUTDIR.mkdir(parents=True, exist_ok=True)
    raw_path = OUTDIR / f"{args.tag}.jsonl"
    with raw_path.open("w", encoding="utf-8") as f:
        for rec in sorted(records, key=lambda x: x["id"]):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    by_cat: dict[str, dict] = {}
    for rec in records:
        c = by_cat.setdefault(rec["cat"], {"n": 0, "ok": 0})
        c["n"] += 1
        c["ok"] += int(rec["correct"])
    summary = {
        "tag": args.tag, "model": args.model, "backend": args.backend,
        "n": len(records), "accuracy": sum(r["correct"] for r in records) / max(1, len(records)),
        "by_category": {
            k: {"n": v["n"], "accuracy": v["ok"] / v["n"]} for k, v in sorted(by_cat.items())
        },
        "failed": [r["id"] for r in records if not r["correct"]],
        "mean_latency_s": sum(r["latency_s"] for r in records) / max(1, len(records)),
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (OUTDIR / f"{args.tag}.summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[{args.tag}] accuracy={summary['accuracy']:.3f} n={summary['n']} "
          f"mean_latency={summary['mean_latency_s']:.2f}s")
    for cat, v in summary["by_category"].items():
        print(f"   {cat:<10} {v['accuracy']:.3f}  (n={v['n']})")
    if summary["failed"]:
        print(f"   failed: {summary['failed'][:12]}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--backend", default="ollama", choices=["ollama", "openai"])
    p.add_argument("--base-url", default="http://127.0.0.1:11434")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--concurrency", type=int, default=2)
    p.add_argument("--num-ctx", type=int, default=4096)
    p.add_argument("--max-tokens", type=int, default=96)
    run_args = p.parse_args()
    asyncio.run(run(run_args))


if __name__ == "__main__":
    main()
