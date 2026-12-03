"""Where does the ONNX INT8 model diverge? Logit-level diagnosis.

Faster and more decisive than a 60-item accuracy run: one prefill forward per
engine, then compare the next-token distributions.

  PyTorch fp16 (GPU)   <- reference
  ONNX fp32 (CPU)      <- isolates "export/pipeline" error
  ONNX int8 (CPU)      <- isolates "quantization" error

If ONNX-fp32 already disagrees with PyTorch, the export path is wrong and the int8
number means nothing. If fp32 matches and int8 does not, quantization is the cause
and we can try excluding specific nodes (e.g. lm_head).

  wsl -d vllm -- /opt/vllm/bin/python -m bench.onnx_diff
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
PROMPT = "计算 269 + 144 的值。只输出数字结果，不要单位，不要解释。"
OUT = ROOT / "results" / "tables" / "onnx_logit_diff.json"


def kl(p_logits: np.ndarray, q_logits: np.ndarray) -> float:
    p = torch.softmax(torch.tensor(p_logits, dtype=torch.float32), -1)
    q = torch.log_softmax(torch.tensor(q_logits, dtype=torch.float32), -1)
    return float((p * (torch.log(p + 1e-12) - q)).sum())


def main() -> None:
    from optimum.onnxruntime import ORTModelForCausalLM
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained("models/qwen2.5-0.5b-instruct")
    text = tok.apply_chat_template([{"role": "user", "content": PROMPT}],
                                   tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt").input_ids
    print(f"[input] {ids.shape[1]} tokens")

    pt = AutoModelForCausalLM.from_pretrained(
        "models/qwen2.5-0.5b-instruct", torch_dtype=torch.float16, trust_remote_code=True
    ).cuda().eval()
    with torch.no_grad():
        ref = pt(ids.cuda()).logits[0, -1].float().cpu().numpy()
    del pt
    torch.cuda.empty_cache()

    out = {"prompt_tokens": int(ids.shape[1])}
    for name, path in (("onnx_fp32", "out/onnx/qwen2.5-0.5b"),
                       ("onnx_int8", "out/onnx/qwen2.5-0.5b-int8")):
        m = ORTModelForCausalLM.from_pretrained(path, provider="CPUExecutionProvider")
        sess = m.model
        feeds = {"input_ids": ids.numpy().astype(np.int64),
                 "attention_mask": np.ones_like(ids.numpy(), dtype=np.int64)}
        names = [i.name for i in sess.get_inputs()]
        feeds = {k: v for k, v in feeds.items() if k in names}
        logits = sess.run(None, feeds)[0][0, -1].astype(np.float32)
        top1 = int(logits.argmax())
        ref_top1 = int(ref.argmax())
        cos = float(np.dot(logits, ref) / (np.linalg.norm(logits) * np.linalg.norm(ref) + 1e-9))
        out[name] = {
            "top1_token": tok.decode([top1]),
            "ref_top1_token": tok.decode([ref_top1]),
            "top1_match": top1 == ref_top1,
            "cosine_to_ref": round(cos, 5),
            "kl_ref_to_this": round(kl(ref, logits), 4),
            "logit_absmax": round(float(np.abs(logits).max()), 3),
            "ref_absmax": round(float(np.abs(ref).max()), 3),
        }
        print(name, json.dumps(out[name], ensure_ascii=False))
        del m

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[write] {OUT}")


if __name__ == "__main__":
    main()
