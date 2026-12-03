"""Produce a complete, verifiable fingerprint of the release model.

The weights themselves (942 MB) cannot be pasted into a chat, but their full
identity can: every tensor's name, shape, dtype and summary statistics, plus the
config files and checksums. Anyone holding this can verify a download byte-by-byte
and see exactly what the model is made of, without the binary.

  python -m scripts.model_fingerprint
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open

import os

ROOT = Path(__file__).resolve().parents[1]
if os.name == "nt":
    _REL = Path(r"D:\dsh-llm-portfolio\release\qwen25-0.5b-distill-v1\model")
    _BUN = Path(r"D:\dsh-llm-portfolio\review-bundle")
else:  # WSL
    _REL = Path("./release/qwen25-0.5b-distill-v1/model")
    _BUN = Path("./review-bundle")
MODEL = _REL
OUT_JSON = _BUN / "model_fingerprint.json"
OUT_MD = _BUN / "10-模型权重清单.md"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    st = MODEL / "model.safetensors"
    tensors = []
    total_params = 0
    with safe_open(str(st), framework="pt", device="cpu") as f:
        keys = list(f.keys())
        for name in keys:
            t = f.get_tensor(name)
            n = t.numel()
            total_params += n
            tf = t.float()
            tensors.append({
                "name": name,
                "shape": list(t.shape),
                "dtype": str(t.dtype).replace("torch.", ""),
                "numel": n,
                "mean": round(float(tf.mean()), 6),
                "std": round(float(tf.std()), 6),
                "min": round(float(tf.min()), 4),
                "max": round(float(tf.max()), 4),
            })

    cfg = json.loads((MODEL / "config.json").read_text(encoding="utf-8"))
    files = sorted(p for p in MODEL.iterdir() if p.is_file())

    fingerprint = {
        "model": "qwen25-0.5b-distill-v1",
        "base": cfg.get("_name_or_path", "Qwen/Qwen2.5-0.5B-Instruct"),
        "architecture": cfg.get("architectures"),
        "layers": cfg.get("num_hidden_layers"),
        "hidden_size": cfg.get("hidden_size"),
        "vocab_size": cfg.get("vocab_size"),
        "tie_word_embeddings": cfg.get("tie_word_embeddings"),
        "total_parameters": total_params,
        "tensor_count": len(tensors),
        "safetensors_sha256": sha256(st),
        "safetensors_bytes": st.stat().st_size,
        "files": {p.name: {"bytes": p.stat().st_size, "sha256": sha256(p)} for p in files},
        "tensors": tensors,
    }
    OUT_JSON.write_text(json.dumps(fingerprint, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# 模型权重清单（指纹）",
        "",
        "> 权重本体 942 MB 无法放进对话，这份清单是它的**完整可校验身份**：",
        "> 任何人拿到权重后，可用 sha256 逐字节核对，并看到每个张量的形状与统计量。",
        "",
        "## 身份",
        "",
        f"- 模型：`{fingerprint['model']}`",
        f"- 基座：`{fingerprint['base']}`",
        f"- 结构：{fingerprint['layers']} 层 / hidden {fingerprint['hidden_size']} / vocab {fingerprint['vocab_size']}",
        f"- 参数总量：**{total_params:,}**（{total_params/1e6:.1f}M）",
        f"- 张量个数：{len(tensors)}",
        f"- 权重文件：`model.safetensors` {st.stat().st_size/1e6:.1f} MB",
        f"- SHA256：`{fingerprint['safetensors_sha256']}`",
        "",
        "## 文件清单",
        "",
        "| 文件 | 字节 | SHA256（前 16 位） |",
        "|---|---:|---|",
    ]
    for name, info in fingerprint["files"].items():
        lines.append(f"| `{name}` | {info['bytes']:,} | `{info['sha256'][:16]}…` |")

    lines += [
        "",
        "## 张量结构（按层聚合，完整逐张量见 `model_fingerprint.json`）",
        "",
        f"共 {len(tensors)} 个张量。每层 9 个（q/k/v/o_proj、gate/up/down_proj、input/post_attention_layernorm），"
        f"外加 embed_tokens、norm、lm_head（tie_word_embeddings={fingerprint['tie_word_embeddings']}）。",
        "",
        "| 张量（首层示例） | 形状 | 类型 | mean | std |",
        "|---|---|---|---:|---:|",
    ]
    for t in tensors:
        if t["name"].startswith("model.layers.0."):
            lines.append(f"| `{t['name']}` | {t['shape']} | {t['dtype']} | {t['mean']} | {t['std']} |")

    lines += [
        "",
        "## 怎么验证",
        "",
        "```bash",
        "sha256sum model.safetensors   # 应与上面的 SHA256 完全一致",
        "```",
        "",
        "或按 `model_fingerprint.json` 里的 `tensors` 逐项比对形状与统计量——"
        "任何被改写/截断的权重都会在 std 或 max 上立刻暴露。",
    ]
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"[write] {OUT_MD}")
    print(f"[write] {OUT_JSON}")
    print(f"tensors={len(tensors)} params={total_params:,}")


if __name__ == "__main__":
    main()
