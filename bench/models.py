"""Model registry: one place where every measured model's identity is declared.

Numbers here are facts about the artifacts on disk, not estimates:
  * layers / kv_heads / head_dim come from the GGUF metadata (verified by gguf/parse.py)
  * weights_gb is the on-disk byte size
Keeping them in code makes the KV-cache math in docs/03 auditable.
"""
from __future__ import annotations

from .config import ModelSpec

MODELS: dict[str, ModelSpec] = {
    "qwen25-7b-q4km": ModelSpec(
        id="qwen25-7b-q4km",
        hf_name="Qwen/Qwen2.5-7B-Instruct",
        quant="Q4_K_M",
        weights_gb=4.68,
        params_b=7.6,
        layers=28,
        kv_heads=4,
        head_dim=128,
        num_ctx=4096,
    ),
    "qwen25-15b-fp16": ModelSpec(
        id="qwen25-15b-fp16",
        hf_name="Qwen/Qwen2.5-1.5B-Instruct",
        quant="F16",
        weights_gb=3.56,
        params_b=1.5,
        layers=28,
        kv_heads=2,
        head_dim=128,
        num_ctx=4096,
    ),
    "qwen25-15b-q8": ModelSpec(
        id="qwen25-15b-q8",
        hf_name="Qwen/Qwen2.5-1.5B-Instruct",
        quant="Q8_0",
        weights_gb=1.79,
        params_b=1.5,
        layers=28,
        kv_heads=2,
        head_dim=128,
        num_ctx=4096,
    ),
    "qwen25-15b-q4km": ModelSpec(
        id="qwen25-15b-q4km",
        hf_name="Qwen/Qwen2.5-1.5B-Instruct",
        quant="Q4_K_M",
        weights_gb=0.99,
        params_b=1.5,
        layers=28,
        kv_heads=2,
        head_dim=128,
        num_ctx=4096,
    ),
}

# ollama tag that each registry id is served under
OLLAMA_TAGS: dict[str, str] = {k: k for k in MODELS}


def get(model_id: str) -> ModelSpec:
    if model_id not in MODELS:
        raise KeyError(f"unknown model {model_id!r}; known: {sorted(MODELS)}")
    return MODELS[model_id]
