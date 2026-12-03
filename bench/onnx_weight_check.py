"""Root-cause check: are the INT8 weights actually correct?

If every quantization variant collapses to ~10% while fp32 ONNX matches the
baseline, either (a) the int8 numerics are genuinely too lossy, or (b) the
quantized file is corrupted (e.g. external-data offset mismatch), in which case
the model still runs but computes with garbage weights.

This script dequantizes the int8 MatMul weights and compares them with the fp32
weights: cosine similarity near 1 means the weights are fine and the problem is
numeric/graph semantics; near 0 means the artifact is corrupted.

  wsl -d vllm -- /opt/vllm/bin/python -m bench.onnx_weight_check
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FP32 = ROOT / "out" / "onnx" / "qwen2.5-0.5b" / "model.onnx"
OUT = ROOT / "results" / "tables" / "onnx_weight_check.json"

TARGETS = {
    "int8-pertensor": ROOT / "out" / "onnx" / "qwen2.5-0.5b-int8-pertensor" / "model.onnx",
    "attn-fp32": ROOT / "out" / "onnx" / "qwen2.5-0.5b-attn-fp32" / "model.onnx",
}


def load(path: Path):
    import onnx

    return onnx.load(str(path), load_external_data=True)


def main() -> None:
    import onnx
    from onnx import numpy_helper

    fp = load(FP32)
    fp_init = {i.name: numpy_helper.to_array(i) for i in fp.graph.initializer}
    print(f"[fp32] {len(fp_init)} initializers")

    out = {}
    for name, path in TARGETS.items():
        if not path.exists():
            print(f"[skip] {name}: missing")
            continue
        q = load(path)
        q_init = {}
        for i in q.graph.initializer:
            try:
                q_init[i.name] = numpy_helper.to_array(i)
            except Exception:
                continue
        # int8 weight initializers carry a matching scale tensor
        cosines, checked = [], 0
        for wname, w in q_init.items():
            if w.dtype != np.int8:
                continue
            scale_name = wname + "_scale"
            scale = q_init.get(scale_name)
            if scale is None or wname.replace("_quantized", "") not in fp_init:
                continue
            base = fp_init[wname.replace("_quantized", "")]
            if base.shape != w.shape:
                continue
            deq = w.astype(np.float32) * np.asarray(scale, dtype=np.float32).reshape(
                [-1] + [1] * (w.ndim - 1))
            a, b = deq.ravel(), base.astype(np.float32).ravel()
            n = min(a.size, b.size)
            a, b = a[:n], b[:n]
            denom = (np.linalg.norm(a) * np.linalg.norm(b)) or 1.0
            cosines.append(float(np.dot(a, b) / denom))
            checked += 1
            if checked >= 40:
                break
        row = {
            "checked_weights": checked,
            "mean_cosine": round(float(np.mean(cosines)), 5) if cosines else None,
            "min_cosine": round(float(np.min(cosines)), 5) if cosines else None,
            "n_int8_initializers": int(sum(1 for w in q_init.values() if w.dtype == np.int8)),
        }
        print(name, json.dumps(row, ensure_ascii=False))
        out[name] = row
        del q

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[write] {OUT}")


if __name__ == "__main__":
    main()
