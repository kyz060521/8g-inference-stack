"""Path & config handling for the benchmark harness.

All paths are resolved from the repository root so that every command can be
reproduced from any working directory.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = Path(os.environ.get("LLM_MODELS_DIR", ROOT / "models"))


def _default_ollama_store() -> Path:
    """Bench servers own their model store.

    The desktop app's store on D: is readable but not writable by us (Ollama
    deletes manifests-v2 at startup), so every experiment uses a store under the
    workspace: reproducible, isolated, and safe to wipe.
    """
    explicit = os.environ.get("BENCH_OLLAMA_MODELS")
    return Path(explicit) if explicit else ROOT / "ollama_models"


OLLAMA_MODELS_DIR = _default_ollama_store()
RESULTS_RAW = ROOT / "results" / "raw"
RESULTS_TABLES = ROOT / "results" / "tables"
LOGS_DIR = ROOT / "logs"

TOKENIZER_PATH = Path(
    os.environ.get("QWEN_TOKENIZER", MODELS_DIR / "tokenizer" / "tokenizer.json")
)

OLLAMA_BIN = Path(
    os.environ.get(
        "OLLAMA_BIN",
        str(Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe"),
    )
)

DEFAULT_BASE_URL = os.environ.get("LLM_BASE_URL", "http://127.0.0.1:11434")


def ensure_dirs() -> None:
    for d in (RESULTS_RAW, RESULTS_TABLES, LOGS_DIR, OLLAMA_MODELS_DIR):
        d.mkdir(parents=True, exist_ok=True)


@dataclass
class ModelSpec:
    """A concrete servable model instance."""

    id: str                     # e.g. qwen25-7b-q4km
    hf_name: str                # e.g. Qwen/Qwen2.5-7B-Instruct
    quant: str                  # F16 / Q8_0 / Q4_K_M
    weights_gb: float           # on-disk size of the weight file
    params_b: float
    layers: int
    kv_heads: int
    head_dim: int
    num_ctx: int = 4096

    @property
    def kv_bytes_per_token(self) -> int:
        """KV cache bytes per token for FP16 KV: 2 (K,V) * layers * kv_heads * head_dim * 2 bytes."""
        return 2 * self.layers * self.kv_heads * self.head_dim * 2

    @property
    def kv_kib_per_token(self) -> float:
        return self.kv_bytes_per_token / 1024

    def kv_gb(self, tokens: int, bytes_per_elem: int = 2) -> float:
        scale = bytes_per_elem / 2
        return self.kv_bytes_per_token * tokens * scale / 1e9


@dataclass
class BenchConfig:
    """One benchmark cell: model x input len x output len x concurrency."""

    name: str
    model: ModelSpec
    input_tokens: int
    output_tokens: int
    concurrency: int = 1
    n_requests: int = 10
    warmup: int = 2
    num_ctx: int = 4096
    base_url: str = DEFAULT_BASE_URL
    temperature: float = 0.0
    seed: int = 42
    repeat: int = 3
    tags: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["model"] = asdict(self.model)
        return d


@dataclass
class ServerProfile:
    """Environment knobs that must be set before `ollama serve` starts."""

    name: str
    port: int = 11500
    env: dict[str, str] = field(default_factory=dict)
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))
