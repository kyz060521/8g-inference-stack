"""One evaluation harness for compressed variants (pruned / distilled / baseline).

Compression changes the model itself, so the comparison must hold everything else
fixed: same 120-item eval set, same greedy decoding, same fixed-shape decode
benchmark. Every variant is a local HF directory, so no server is involved and
the numbers are directly comparable across variants.

  wsl -d vllm -- /opt/vllm/bin/python -m bench.compression_eval \
      --model <dir> --tag base-1.5b
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.judge import judge  # noqa: E402  (same judge as the HTTP eval, no HTTP deps)

DATASET = ROOT / "eval" / "dataset" / "eval_cn.jsonl"
OUT = ROOT / "results" / "tables" / "compression.csv"


def cuda_time(fn, warmup=3, iters=15) -> float:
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


@torch.no_grad()
def run_eval(model, tok, items, max_new=96) -> tuple[float, dict, float, list]:
    per_cat: dict[str, list[int]] = {}
    detail = []
    lat = []
    for it in items:
        msgs = [{"role": "user", "content": it["prompt"]}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt").input_ids.cuda()
        t0 = time.perf_counter()
        out = model.generate(ids, max_new_tokens=max_new, do_sample=False,
                             pad_token_id=tok.pad_token_id or tok.eos_token_id)
        lat.append(time.perf_counter() - t0)
        ans = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
        ok, _ = judge(it, ans)
        per_cat.setdefault(it["cat"], []).append(int(ok))
        detail.append({"id": it["id"], "cat": it["cat"], "correct": bool(ok), "pred": ans[:60]})
    acc = sum(sum(v) for v in per_cat.values()) / max(1, sum(len(v) for v in per_cat.values()))
    return acc, {k: sum(v) / len(v) for k, v in per_cat.items()}, statistics.median(lat), detail


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--max-new", type=int, default=96)
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--dataset", default=str(DATASET))
    ap.add_argument("--dump-tag", default=None)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, trust_remote_code=True
    ).cuda().eval()

    n_params = sum(p.numel() for p in model.parameters())
    weights_gb = sum(p.numel() * p.element_size() for p in model.parameters()) / 1e9
    n_layers = model.config.num_hidden_layers

    items = [json.loads(line) for line in Path(args.dataset).open(encoding="utf-8")]
    if args.skip_eval:
        acc, cats, med_lat = float("nan"), {}, float("nan")
    else:
        acc, cats, med_lat, detail = run_eval(model, tok, items)
        if args.dump_tag:
            dump = ROOT / "results" / "eval" / f"{args.dump_tag}.jsonl"
            dump.parent.mkdir(parents=True, exist_ok=True)
            with dump.open("w", encoding="utf-8") as f:
                for d in detail:
                    f.write(json.dumps(d, ensure_ascii=False)); f.write("\n")

    text = "推理服务的性能由请求排队、上下文预填充与逐 token 解码共同决定。" * 60
    ids = tok(text, return_tensors="pt", truncation=True, max_length=512)["input_ids"].cuda()
    with torch.no_grad():
        base = model(ids)
    past = tuple(base.past_key_values)
    nxt = base.logits[:, -1:, :].argmax(-1)

    def step():
        with torch.no_grad():
            return model(input_ids=nxt, past_key_values=past, use_cache=True)

    prefill_s = cuda_time(lambda: model(ids))
    decode_s = cuda_time(step)

    row = {
        "tag": args.tag,
        "layers": n_layers,
        "params_b": round(n_params / 1e9, 3),
        "weights_gb": round(weights_gb, 3),
        "accuracy": round(acc, 4),
        "arith": round(cats.get("arith", float("nan")), 4),
        "longctx": round(cats.get("longctx", float("nan")), 4),
        "format": round(cats.get("format", float("nan")), 4),
        "knowledge": round(cats.get("knowledge", float("nan")), 4),
        "eval_median_s": round(med_lat, 3),
        "prefill_ms": round(prefill_s * 1000, 2),
        "decode_ms_per_step": round(decode_s * 1000, 3),
        "decode_tps": round(1 / decode_s, 1),
        "decode_gbps": round(weights_gb / decode_s, 1),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    new = not out_path.exists()
    with out_path.open("a", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new:
            w.writeheader()
        w.writerow(row)
    print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
