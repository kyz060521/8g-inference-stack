"""Minimal inference example for qwen25-0.5b-distill-v1.

Usage:
    python infer.py                          # load from this directory
    python infer.py --model <model-id>       # load from ModelScope / HF

Requirements: torch, transformers>=4.45  (no accelerate needed)
"""
from __future__ import annotations

import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_PROMPTS = [
    "从下面文本中提取订单号和金额，只输出 JSON：订单 A2024-7781 于 3 月 12 日下单，金额 1,280.50 元。",
    "把这句话改写成 JSON：杭州人口 870 万，面积 16850 平方公里。",
    "计算 269 + 144 的值。只输出数字结果。",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=".", help="local directory or model id")
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--prompt", default=None)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    # no device_map -> no accelerate dependency
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    ).eval()
    if torch.cuda.is_available():
        model = model.cuda()

    prompts = [args.prompt] if args.prompt else DEFAULT_PROMPTS
    for p in prompts:
        text = tok.apply_chat_template(
            [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True
        )
        ids = tok(text, return_tensors="pt").input_ids.to(model.device)
        with torch.no_grad():
            out = model.generate(
                ids,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
            )
        ans = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()
        print("=" * 60)
        print("Q:", p)
        print("A:", ans)


if __name__ == "__main__":
    main()
