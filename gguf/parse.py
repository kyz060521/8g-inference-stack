"""Minimal GGUF reader: header, metadata, tensor table.

Why this exists: the JD asks for a model-conversion path and for understanding
what a quantized artifact actually is. Reading the container directly (instead of
trusting a UI label) is the cheapest way to prove that, and it produces the facts
the report relies on (layer count, KV heads, per-tensor quantization mix).

  python -m gguf.parse models/qwen2.5-1.5b-instruct-q4_k_m.gguf
"""
from __future__ import annotations

import argparse
import struct
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

MAGIC = b"GGUF"

KV_TYPES = {
    0: ("B", 1), 1: ("b", 1), 2: ("H", 2), 3: ("h", 2), 4: ("I", 4), 5: ("i", 4),
    6: ("f", 4), 7: ("?", 1), 10: ("Q", 8), 11: ("q", 8), 12: ("d", 8),
}

GGML_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K",
    14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS",
    19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS",
    24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M",
    30: "BF16",
}

# bytes per element for the block-quantized formats that matter here
BYTES_PER_ELEM = {
    "F32": 4.0, "F16": 2.0, "BF16": 2.0, "Q8_0": 34 / 32, "Q6_K": 210 / 256,
    "Q5_K": 176 / 256, "Q4_K": 144 / 256, "Q4_0": 18 / 32, "Q5_0": 22 / 32,
}


@dataclass
class TensorInfo:
    name: str
    dims: tuple[int, ...]
    ggml_type: int
    offset: int

    @property
    def n_elements(self) -> int:
        n = 1
        for d in self.dims:
            n *= d
        return n

    @property
    def type_name(self) -> str:
        return GGML_TYPES.get(self.ggml_type, f"type{self.ggml_type}")


@dataclass
class GgufFile:
    version: int
    metadata: dict = field(default_factory=dict)
    tensors: list[TensorInfo] = field(default_factory=list)
    data_offset: int = 0
    file_size: int = 0


class Reader:
    def __init__(self, f):
        self.f = f

    def read(self, fmt: str, size: int):
        data = self.f.read(size)
        if len(data) != size:
            raise EOFError("truncated GGUF")
        return struct.unpack(fmt, data)[0]

    def string(self) -> str:
        n = self.read("<Q", 8)
        return self.f.read(n).decode("utf-8", errors="replace")

    def value(self, vtype: int):
        if vtype == 8:
            return self.string()
        if vtype == 9:
            item_type = self.read("<I", 4)
            n = self.read("<Q", 8)
            return [self.value(item_type) for _ in range(n)]
        fmt, size = KV_TYPES[vtype]
        return self.read("<" + fmt, size)


def load(path: Path, max_tensors: int = 100_000) -> GgufFile:
    out = GgufFile(version=0, file_size=path.stat().st_size)
    with path.open("rb") as f:
        r = Reader(f)
        if f.read(4) != MAGIC:
            raise ValueError("not a GGUF file")
        out.version = r.read("<I", 4)
        n_tensors = r.read("<Q", 8)
        n_kv = r.read("<Q", 8)
        for _ in range(n_kv):
            key = r.string()
            vtype = r.read("<I", 4)
            out.metadata[key] = r.value(vtype)
        for _ in range(min(n_tensors, max_tensors)):
            name = r.string()
            n_dims = r.read("<I", 4)
            dims = tuple(r.read("<Q", 8) for _ in range(n_dims))
            gtype = r.read("<I", 4)
            offset = r.read("<Q", 8)
            out.tensors.append(TensorInfo(name, dims, gtype, offset))
        out.data_offset = f.tell()
    return out


def summarize(g: GgufFile) -> dict:
    type_mix = Counter(t.type_name for t in g.tensors)
    bytes_est = 0.0
    for t in g.tensors:
        bpe = BYTES_PER_ELEM.get(t.type_name, 2.0)
        bytes_est += t.n_elements * bpe
    arch = g.metadata.get("general.architecture", "?")
    return {
        "file": "",
        "gguf_version": g.version,
        "architecture": arch,
        "name": g.metadata.get("general.name"),
        "quant_label": g.metadata.get("general.file_type"),
        "n_tensors": len(g.tensors),
        "tensor_type_mix": dict(type_mix),
        "weights_bytes_est": int(bytes_est),
        "file_bytes": g.file_size,
        "overhead_ratio": g.file_size / bytes_est if bytes_est else float("nan"),
        "kv": {
            k: g.metadata.get(k)
            for k in (
                f"{arch}.block_count",
                f"{arch}.attention.head_count",
                f"{arch}.attention.head_count_kv",
                f"{arch}.embedding_length",
                f"{arch}.context_length",
                f"{arch}.rope.freq_base",
            )
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    args = ap.parse_args()
    p = Path(args.path)
    g = load(p)
    s = summarize(g)
    s["file"] = p.name
    import json
    print(json.dumps(s, ensure_ascii=False, indent=2, default=str))
    print("\nfirst 8 tensors:")
    for t in g.tensors[:8]:
        print(f"  {t.name:<40} {t.type_name:<8} dims={t.dims}")


if __name__ == "__main__":
    main()
