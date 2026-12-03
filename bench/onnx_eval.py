"""Accuracy check for the ONNX INT8 artifact (subset of the 240-item set).

Speed without quality is half a result: dynamic INT8 quantizes MatMul weights to
int8, and the usual failure mode is a slow drift on arithmetic. We run a 60-item
subset through the ORT model and compare against the fp16 PyTorch baseline that
was dumped during the distillation experiments (paired, same items).

  wsl -d vllm -- /opt/vllm/bin/python -m bench.onnx_eval \
      --model out/onnx/qwen2.5-0.5b-int8 --n 60
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))

from eval.judge import judge  # noqa: E402

DATA = ROOT / "eval" / "dataset" / "eval_cn_240.jsonl"
BASELINE = ROOT / "results" / "eval" / "ext-base.jsonl"
OUT_DIR = ROOT / "results" / "tables"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--max-new", type=int, default=96)
    ap.add_argument("--tag", default="onnx-int8")
    args = ap.parse_args()

    from optimum.onnxruntime import ORTModelForCausalLM
    from transformers import AutoTokenizer

    items = [json.loads(l) for l in DATA.open(encoding="utf-8")]
    rng = random.Random(11)
    sub = rng.sample(items, min(args.n, len(items)))

    base = {}
    if BASELINE.exists():
        base = {r["id"]: r["correct"] for r in
                (json.loads(l) for l in BASELINE.open(encoding="utf-8") if l.strip())}

    tok = AutoTokenizer.from_pretrained(args.model)
    model = ORTModelForCausalLM.from_pretrained(args.model, provider="CPUExecutionProvider")

    hits, pairs = 0, {"both": 0, "base_only": 0, "onnx_only": 0, "neither": 0}
    detail = []
    for it in sub:
        text = tok.apply_chat_template([{"role": "user", "content": it["prompt"]}],
                                       tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt").input_ids
        out = model.generate(ids, max_new_tokens=args.max_new, do_sample=False,
                            pad_token_id=tok.eos_token_id)
        ans = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
        ok, _ = judge(it, ans)
        hits += bool(ok)
        b = base.get(it["id"])
        if b is not None:
            key = ("both" if b and ok else "base_only" if b else
                   "onnx_only" if ok else "neither")
            pairs[key] += 1
        detail.append({"id": it["id"], "cat": it["cat"], "correct": bool(ok), "pred": ans[:60]})

    acc = hits / max(1, len(sub))
    base_acc = (sum(1 for i in sub if base.get(i["id"])) / len(sub)) if base else float("nan")
    row = {"tag": args.tag, "n": len(sub), "onnx_acc": round(acc, 4),
           "base_acc": round(base_acc, 4) if base else None,
           "delta_pp": round((acc - base_acc) * 100, 2) if base else None,
           "pairs": pairs}
    print(json.dumps(row, ensure_ascii=False, indent=2))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"onnx_{args.tag}_accuracy.json"
    out_path.write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
    dump = ROOT / "results" / "eval" / f"{args.tag}.jsonl"
    with dump.open("w", encoding="utf-8") as f:
        for d in detail:
            f.write(json.dumps(d, ensure_ascii=False))
            f.write("\n")
    print(f"[write] {out_path}")


if __name__ == "__main__":
    main()
