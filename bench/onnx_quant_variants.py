"""Try to rescue INT8: quantization variants, evaluated on the same 60 items.

The baseline dynamic quantization (per-tensor weights) collapses accuracy. Two
suspected causes, both testable in a few minutes:

  per_channel=True    one scale per output channel instead of one per tensor;
                      usually the single biggest win for transformer MatMuls
  exclude lm_head     the vocabulary projection is the most sensitive MatMul and
                      a small error there flips every token

Variants are written under out/onnx/ and each is scored with the same judge and
the same 60 items, so the comparison is paired.

  wsl -d vllm -- /opt/vllm/bin/python -m bench.onnx_quant_variants
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SRC = ROOT / "out" / "onnx" / "qwen2.5-0.5b"
OUT_JSON = ROOT / "results" / "tables" / "onnx_variants.json"

VARIANTS = [
    {"name": "int8-pertensor", "per_channel": False, "exclude": None},
    {"name": "int8-perchannel", "per_channel": True, "exclude": None},
    {"name": "int8-pc-nohead", "per_channel": True, "exclude": ["/lm_head/MatMul"]},
]


def prepare(v: dict) -> Path:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    dst = ROOT / "out" / "onnx" / f"qwen2.5-0.5b-{v['name']}"
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    quantize_dynamic(
        model_input=str(SRC / "model.onnx"),
        model_output=str(dst / "model.onnx"),
        weight_type=QuantType.QInt8,
        per_channel=v["per_channel"],
        nodes_to_exclude=v["exclude"] or [],
        use_external_data_format=True,
    )
    for f in SRC.glob("*.json*"):
        (dst / f.name).write_bytes(f.read_bytes())
    for f in SRC.glob("*.txt"):
        (dst / f.name).write_bytes(f.read_bytes())
    return dst


def main() -> None:
    import random

    from optimum.onnxruntime import ORTModelForCausalLM
    from transformers import AutoTokenizer

    from eval.judge import judge

    data = [json.loads(l) for l in
            (ROOT / "eval" / "dataset" / "eval_cn_240.jsonl").open(encoding="utf-8")]
    rng = random.Random(11)
    sub = rng.sample(data, 60)  # identical subset to the earlier runs

    tok = AutoTokenizer.from_pretrained(SRC)
    results = []
    for v in VARIANTS:
        print(f"[quant] {v['name']} ...", flush=True)
        dst = prepare(v)
        m = ORTModelForCausalLM.from_pretrained(dst, provider="CPUExecutionProvider")
        hits = 0
        for it in sub:
            text = tok.apply_chat_template([{"role": "user", "content": it["prompt"]}],
                                           tokenize=False, add_generation_prompt=True)
            ids = tok(text, return_tensors="pt").input_ids
            out = m.generate(ids, max_new_tokens=96, do_sample=False,
                             pad_token_id=tok.eos_token_id)
            ans = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
            ok, _ = judge(it, ans)
            hits += bool(ok)
        acc = hits / len(sub)
        row = {"name": v["name"], "per_channel": v["per_channel"],
               "exclude": v["exclude"], "acc": round(acc, 4),
               "size_gb": round(sum(f.stat().st_size for f in dst.rglob("*") if f.is_file()) / 1e9, 2)}
        print(json.dumps(row, ensure_ascii=False), flush=True)
        results.append(row)
        del m

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps({"base_acc": 0.7167, "n": len(sub), "variants": results},
                                   ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[write] {OUT_JSON}")


if __name__ == "__main__":
    main()
