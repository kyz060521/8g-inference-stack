"""Prompt construction with exact token counts (Qwen2 BPE).

Why not just repeat a sentence: the token count has to be reported as an input
specification ("输入规格"), and a 512-token claim must survive an audit. We use the
model's own tokenizer, then verify against the server-reported `prompt_eval_count`.

Two prompt modes:
  * unique(nonce)  -> every request has a different prefix, defeating Ollama's
                      automatic prompt cache. Required for honest TTFT baselines.
  * shared(prefix) -> identical long prefix + tiny unique tail, used to measure
                      prefix-cache / KV reuse gains (optimization O5).
"""
from __future__ import annotations

import random
import string
from dataclasses import dataclass
from pathlib import Path

CORPUS_ZH = """
推理服务的性能由三个环节共同决定：请求排队、上下文预填充与逐 token 解码。预填充阶段把整段
提示一次性送进注意力计算，矩阵乘的规模随序列长度线性增长，因此在长提示下它是一次性的高算力
开销；解码阶段则每生成一个 token 都要把全部权重从显存读进计算单元一次，算术强度极低，性能上
限由显存带宽决定。这就是为什么小批量解码的吞吐几乎等于带宽除以权重体积，也是为什么把多个请求
拼进同一批次能在几乎不增加读取次数的情况下提高总吞吐。KV 缓存让解码不必重算历史注意力，但它
随上下文长度线性膨胀，在显存受限的卡上直接决定了能并发多少条请求。页式注意力把 KV 缓存切成固定
大小的块，用块表做逻辑到物理的映射，从而消除连续分配带来的外部碎片，并支持按需增长与抢占换出。
连续批处理让调度器在每一步解码后重新组批，新请求可以立刻插入，短请求完成后立即释放槽位，避免
静态批处理里"等最慢的那条"造成的空转。量化的收益有两面：权重从十六位降到八位或四位，显存占用
与带宽需求同步下降，解码变快；代价是数值精度损失，需要在评测集上做配对比较，确认准确率下降在
可接受范围内，并定位掉点究竟发生在长上下文检索、数学推理还是格式遵循上。服务化层面还需要限流、
超时、重试、背压与可观测性，指标至少要覆盖首 token 时延、每 token 时延、排队深度、缓存命中率与
显存水位，否则线上出现长尾抖动时无法判断是容量不足还是调度不合理。
"""

CORPUS_CODE = """
def paged_attention_decode(kv_cache, block_table, seq_lens, block_size=16):
    batch = len(seq_lens)
    out = []
    for i in range(batch):
        blocks = block_table[i]
        logits = []
        for logical in range(seq_lens[i]):
            phys = blocks[logical // block_size]
            slot = logical % block_size
            k = kv_cache.k[phys][slot]
            v = kv_cache.v[phys][slot]
            logits.append(attention(q[i], k, v))
        out.append(softmax(logits))
    return out


class BlockManager:
    def __init__(self, num_blocks, block_size):
        self.free = list(range(num_blocks))
        self.block_size = block_size
        self.refcount = {}

    def allocate(self, n_tokens):
        need = (n_tokens + self.block_size - 1) // self.block_size
        if len(self.free) < need:
            raise OutOfMemory("preempt or swap required")
        return [self.free.pop() for _ in range(need)]
"""


def nonce(n: int = 8) -> str:
    alphabet = string.ascii_lowercase + string.digits
    return "".join(random.choices(alphabet, k=n))


@dataclass
class BuiltPrompt:
    text: str
    target_tokens: int
    local_tokens: int


class PromptBuilder:
    def __init__(self, tokenizer_path: Path):
        from tokenizers import Tokenizer  # local import: keeps --help usable without it

        self.tok = Tokenizer.from_file(str(tokenizer_path))
        self.corpus_ids = self.tok.encode(CORPUS_ZH).ids
        self.code_ids = self.tok.encode(CORPUS_CODE).ids

    def _ids_for(self, kind: str):
        return self.code_ids if kind == "code" else self.corpus_ids

    def _fit(self, prefix: str, target: int, kind: str = "zh") -> BuiltPrompt:
        """Append corpus text to `prefix` until the total token count hits target."""
        base = self.tok.encode(prefix).ids
        need = max(0, target - len(base))
        ids = self._ids_for(kind)
        # corpus is short; tile it
        body: list[int] = []
        while len(body) < need:
            body.extend(ids)
        body = body[:need]
        text = prefix + self.tok.decode(body)
        for _ in range(4):
            got = len(self.tok.encode(text).ids)
            if abs(got - target) <= max(2, int(target * 0.01)):
                break
            need = max(0, need + (target - got))
            body = (ids * (need // len(ids) + 2))[:need]
            text = prefix + self.tok.decode(body)
        return BuiltPrompt(text=text, target_tokens=target,
                           local_tokens=len(self.tok.encode(text).ids))

    def unique(self, target_tokens: int, kind: str = "zh") -> BuiltPrompt:
        """Unique prompt: random nonce first defeats prefix caching."""
        return self._fit(f"[req-{nonce(10)}] ", target_tokens, kind)

    def shared(self, prefix_tokens: int, target_tokens: int, kind: str = "zh") -> BuiltPrompt:
        """Long shared prefix (cacheable) + unique tail of ~16 tokens."""
        shared = self._fit("[sys] ", prefix_tokens, kind).text
        tail = f"\n[req-{nonce(10)}] 请基于上文继续。"
        return self._fit(shared + tail, max(target_tokens, prefix_tokens + 24), kind)

    def build(self, target_tokens: int, mode: str, kind: str = "zh", prefix_tokens: int = 0):
        if mode == "shared":
            return self.shared(prefix_tokens or target_tokens // 2, target_tokens, kind)
        return self.unique(target_tokens, kind)
