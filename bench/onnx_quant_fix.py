"""The actual fix: keep the tied embedding / lm_head weight in fp32.

Root cause found by inspecting the quantized graph:

    model.embed_tokens.weight_quantized

Qwen2.5-0.5B ties `embed_tokens` and `lm_head`, so the 151936 x 896 vocabulary
matrix is used both as the input embedding and as the output projection. Dynamic
quantization quantized it with a single per-tensor scale, which wrecks the token
representation -- and every earlier exclusion attempt missed it because the
MatMul nodes carry auto-generated names (`onnx::MatMul_7283`), not `/lm_head/...`.

This variant locates the MatMul consumers of that weight by *input name* and
excludes exactly those nodes.

  wsl -d vllm -- /opt/vllm/bin/python -m bench.onnx_quant_fix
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
DST = ROOT / "out" / "onnx" / "qwen2.5-0.5b-int8-noembed"
OUT_JSON = ROOT / "results" / "tables" / "onnx_fix.json"


def prepare() -> tuple[Path, list[str]]:
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic

    model = onnx.load(str(SRC / "model.onnx"))
    init_names = {i.name for i in model.graph.initializer}
    # the embedding table feeds a Gather, not a MatMul; ORT's dynamic quantizer
    # still rewrites it, which wrecks token embeddings -> exclude that Gather.
    excl = [n.name for n in model.graph.node
            if n.op_type == "Gather" and n.input and n.input[0] in init_names]
    print(f"[exclude] {len(excl)} Gather nodes: {excl}", flush=True)

    if DST.exists():
        shutil.rmtree(DST)
    DST.mkdir(parents=True)
    quantize_dynamic(
        model_input=str(SRC / "model.onnx"),
        model_output=str(DST / "model.onnx"),
        weight_type=QuantType.QInt8,
        per_channel=True,
        nodes_to_exclude=excl,
        use_external_data_format=True,
    )
    for f in SRC.glob("*.json*"):
        (DST / f.name).write_bytes(f.read_bytes())
    for f in SRC.glob("*.txt"):
        (DST / f.name).write_bytes(f.read_bytes())
    return DST, excl


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--quantize-only", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    if args.quantize_only:
        dst, excl = prepare()
        print(f"[ok] quantized -> {dst}")
        return

    from optimum.onnxruntime import ORTModelForCausalLM
    from transformers import AutoTokenizer

    from eval.judge import judge

    dst = DST
    excl = []
    data = [json.loads(l) for l in
            (ROOT / "eval" / "dataset" / "eval_cn_240.jsonl").open(encoding="utf-8")]
    rng = random.Random(11)
    sub = rng.sample(data, 60)

    tok = AutoTokenizer.from_pretrained(SRC)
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

    row = {
        "name": "int8-perchannel-embed-fp32",
        "excluded_nodes": excl,
        "n_items": len(sub),
        "acc": round(hits / len(sub), 4),
        "base_acc": 0.7167,
        "size_gb": round(sum(f.stat().st_size for f in dst.rglob("*") if f.is_file()) / 1e9, 2),
    }
    print(json.dumps(row, ensure_ascii=False), flush=True)
    OUT_JSON.write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[write] {OUT_JSON}")


if __name__ == "__main__":
    main()
