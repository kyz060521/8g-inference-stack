"""Generate a 7B teacher's answers for sequence-level distillation.

Why sequence-level: on an 8 GB card the 7B teacher must be a Q4 quantised GGUF
served by Ollama, and Ollama's API does not expose a top-k logit distribution.
So we distil from hard targets (the teacher's greedy output) instead of top-64
logits. That is a legitimate KD variant, but it is weaker than logit KD and the
teacher itself carries 4-bit quantisation noise -- both must be stated.

Prompts are the SAME 1500 as the 1.5B teacher run (seed 424242), so the two
teachers are directly comparable on identical inputs.

  python -m bench.gen_teacher7b --n 1500 --out results/teacher7b_cache.jsonl
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
OLLAMA = "http://127.0.0.1:11434"


def build_prompts(n: int) -> list[dict]:
    import random
    import sys
    sys.path.insert(0, str(ROOT))
    from eval.build_dataset import gen_arith, gen_extract, gen_format

    rng = random.Random(424242)          # identical to the 1.5B teacher run
    a = gen_arith(rng, n // 2)
    e = gen_extract(rng, n // 6)
    f = gen_format(rng, n - len(a) - len(e))
    items = a + e + f
    rng.shuffle(items)
    return items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2.5:7b")
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--max-new", type=int, default=32)
    ap.add_argument("--out", default="results/teacher7b_cache.jsonl")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    prompts = build_prompts(args.n)
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)

    done = 0
    if args.resume and out.exists():
        done = sum(1 for _ in out.open(encoding="utf-8"))
        print(f"[resume] {done} already generated", flush=True)

    client = httpx.Client(timeout=180, trust_env=False)
    # warm up / load the model once
    client.post(f"{OLLAMA}/api/chat", json={
        "model": args.model, "messages": [{"role": "user", "content": "hi"}],
        "stream": False, "keep_alive": "60m", "options": {"num_predict": 4}})

    t0 = time.time()
    mode = "a" if done else "w"
    with out.open(mode, encoding="utf-8") as f:
        for i, it in enumerate(prompts):
            if i < done:
                continue
            r = client.post(f"{OLLAMA}/api/chat", json={
                "model": args.model,
                "messages": [{"role": "user", "content": it["prompt"]}],
                "stream": False,
                "keep_alive": "60m",
                "options": {"temperature": 0, "num_predict": args.max_new,
                            "top_k": 1, "num_ctx": 2048},
            })
            r.raise_for_status()
            ans = r.json()["message"]["content"].strip()
            f.write(json.dumps({"prompt": it["prompt"], "answer": ans,
                                "cat": it["cat"]}, ensure_ascii=False) + "\n")
            f.flush()
            if (i + 1) % 50 == 0:
                el = time.time() - t0
                rate = (i + 1 - done) / el
                print(f"  {i+1}/{len(prompts)}  {rate:.2f} it/s  eta {(len(prompts)-i-1)/rate/60:.1f} min",
                      flush=True)
    print(f"[done] {out}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
