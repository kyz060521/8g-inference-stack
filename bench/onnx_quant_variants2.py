"""Second round of INT8 rescue attempts: exclude sensitive subgraphs.

If neither per-channel nor excluding lm_head helps, the next hypothesis is that
attention projections (GQA: only 2 KV heads, small weight matrices) are the
fragile part, not the MLP. We quantize progressively smaller subgraphs to find
which one is actually int8-intolerant.

  v4  quantize MLP only        exclude every MatMul under self_attn
  v5  quantize MLP only        + exclude lm_head as well
  v6  per-channel, exclude both lm_head and attention

  wsl -d vllm -- /opt/vllm/bin/python -m bench.onnx_quant_variants2
"""
from __future__ import annotations

import json
import random
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SRC = ROOT / "out" / "onnx" / "qwen2.5-0.5b"
OUT_JSON = ROOT / "results" / "tables" / "onnx_variants2.json"


def matmul_nodes(model_path: Path) -> list[str]:
    import onnx

    m = onnx.load(str(model_path))
    return [n.name for n in m.graph.node if n.op_type == "MatMul"]


def prepare(name: str, exclude_substrings: list[str], per_channel: bool) -> Path:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    nodes = matmul_nodes(SRC / "model.onnx")
    excl = [n for n in nodes if any(s in n for s in exclude_substrings)]
    print(f"[exclude] {len(excl)}/{len(nodes)} MatMul nodes, e.g. {excl[:2]}", flush=True)

    dst = ROOT / "out" / "onnx" / f"qwen2.5-0.5b-{name}"
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    quantize_dynamic(
        model_input=str(SRC / "model.onnx"),
        model_output=str(dst / "model.onnx"),
        weight_type=QuantType.QInt8,
        per_channel=per_channel,
        nodes_to_exclude=excl,
        use_external_data_format=True,
    )
    for f in SRC.glob("*.json*"):
        (dst / f.name).write_bytes(f.read_bytes())
    for f in SRC.glob("*.txt"):
        (dst / f.name).write_bytes(f.read_bytes())
    return dst


def main() -> None:
    from optimum.onnxruntime import ORTModelForCausalLM
    from transformers import AutoTokenizer

    from eval.judge import judge

    data = [json.loads(l) for l in
            (ROOT / "eval" / "dataset" / "eval_cn_240.jsonl").open(encoding="utf-8")]
    rng = random.Random(11)
    sub = rng.sample(data, 60)

    tok = AutoTokenizer.from_pretrained(SRC)
    variants = [
        ("attn-fp32", ["self_attn"], False),
    ]
    results = []
    for name, subs, pc in variants:
        dst = prepare(name, subs, pc)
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
        row = {"name": name, "per_channel": pc, "acc": round(hits / len(sub), 4),
               "size_gb": round(sum(f.stat().st_size for f in dst.rglob("*") if f.is_file()) / 1e9, 2)}
        print(json.dumps(row, ensure_ascii=False), flush=True)
        results.append(row)
        del m

    OUT_JSON.write_text(json.dumps({"base_acc": 0.7167, "n": len(sub), "variants": results},
                                   ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[write] {OUT_JSON}")


if __name__ == "__main__":
    main()
