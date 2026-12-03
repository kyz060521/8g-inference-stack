"""A minimal but real paged-attention serving engine (block manager + scheduler).

What this is: our own implementation of the four things that make vLLM's scheduler
work, so the claim "I understand PagedAttention" can be checked against code
instead of prose:

  1. BlockManager   -- free/used physical blocks, allocate/free, fragmentation
  2. Sequence       -- prompt + generated tokens, block_table, computed length
  3. Scheduler      -- FCFS admission, continuous batching, preemption when blocks
                       run out (recompute strategy: drop KV, re-prefill later)
  4. Engine.step()  -- one iteration: schedule -> write new K/V into the paged
                       cache -> attention via block tables -> sample -> append

Design choices that are deliberately simple (and stated as such):
  * prefill is batched one sequence at a time; decode is batched across sequences
    (this is still continuous batching: new arrivals join between steps)
  * attention gathers the paged KV into a contiguous tensor per step. We *have* a
    Triton paged kernel (bench/triton_paged_attn.py) but it is per-sequence; using
    it here would complicate the first correct version, so the gather path is used
    and the Triton path is kept as a separate, measured artefact.
  * no prefix caching, no chunked prefill, no swap-to-CPU (only recompute).

  wsl -d vllm -- /opt/vllm/bin/python -m bench.miniengine --check
  wsl -d vllm -- /opt/vllm/bin/python -m bench.miniengine --bench --qps 8
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- block manager
class BlockManager:
    """Physical block allocator. One block holds `block_size` tokens of KV."""

    def __init__(self, num_blocks: int, block_size: int):
        self.block_size = block_size
        self.num_blocks = num_blocks
        self.free = list(range(num_blocks))
        self.used: set[int] = set()
        self.peak_used = 0

    def can_allocate(self, n: int) -> bool:
        return len(self.free) >= n

    def allocate(self, n: int) -> list[int]:
        if not self.can_allocate(n):
            raise RuntimeError(f"out of blocks: need {n}, free {len(self.free)}")
        blocks = [self.free.pop() for _ in range(n)]
        self.used.update(blocks)
        self.peak_used = max(self.peak_used, len(self.used))
        return blocks

    def free_blocks(self, blocks: list[int]) -> None:
        for b in blocks:
            if b in self.used:
                self.used.discard(b)
                self.free.append(b)

    @property
    def utilization(self) -> float:
        return len(self.used) / self.num_blocks


@dataclass
class Sequence:
    sid: int
    prompt_ids: list[int]
    max_new: int
    block_table: list[int] = field(default_factory=list)
    output_ids: list[int] = field(default_factory=list)
    computed: int = 0          # tokens whose KV is already in the cache
    finished: bool = False
    preemptions: int = 0

    @property
    def all_ids(self) -> list[int]:
        return self.prompt_ids + self.output_ids

    @property
    def length(self) -> int:
        return len(self.prompt_ids) + len(self.output_ids)


class Scheduler:
    """FCFS admission + continuous batching + recompute preemption."""

    def __init__(self, block_manager: BlockManager, max_num_seqs: int = 8,
                 max_batched_tokens: int = 2048):
        self.bm = block_manager
        self.max_num_seqs = max_num_seqs
        self.max_batched_tokens = max_batched_tokens
        self.waiting: list[Sequence] = []
        self.running: list[Sequence] = []
        self.retry: list[Sequence] = []      # preempted last step; re-queued next step
        self.preempted = 0

    def add(self, seq: Sequence) -> None:
        self.waiting.append(seq)

    def _blocks_needed(self, seq: Sequence, upto: int) -> int:
        return (upto + self.bm.block_size - 1) // self.bm.block_size

    def _ensure_blocks(self, seq: Sequence, upto: int) -> bool:
        need = self._blocks_needed(seq, upto)
        have = len(seq.block_table)
        if need <= have:
            return True
        if not self.bm.can_allocate(need - have):
            return False
        seq.block_table.extend(self.bm.allocate(need - have))
        return True

    def schedule(self):
        """Return (prefill, decode) lists. Preempts running seqs if blocks run out."""
        prefill, decode = [], []
        # a preempted sequence gets one step of grace, otherwise it is re-admitted
        # immediately, preempted again, and the scheduler livelocks
        if self.retry:
            self.waiting = self.retry + self.waiting
            self.retry = []

        # 1) admit waiting sequences while blocks and slots allow
        while self.waiting and len(self.running) < self.max_num_seqs:
            seq = self.waiting[0]
            need = self._blocks_needed(seq, seq.length)
            if not self.bm.can_allocate(need):
                if self.running:            # free something, then retry
                    self._preempt_one()
                    continue
                break                        # nothing to preempt: wait
            self.waiting.pop(0)
            self.running.append(seq)
            if not self._ensure_blocks(seq, seq.length):
                self.running.remove(seq)
                self.waiting.insert(0, seq)
                break
            prefill.append(seq)

        # 2) everyone already running decodes one token
        for seq in self.running:
            if seq in prefill:
                continue
            # need one more slot for the next token
            if not self._ensure_blocks(seq, seq.length + 1):
                self._preempt(seq)
                continue
            decode.append(seq)
        return prefill, decode

    def _preempt_one(self) -> None:
        if not self.running:
            return
        victim = self.running.pop()          # LIFO: cheapest to lose
        self._preempt(victim)

    def _preempt(self, seq: Sequence) -> None:
        self.bm.free_blocks(seq.block_table)
        seq.block_table = []
        seq.computed = 0
        seq.preemptions += 1
        self.preempted += 1
        if seq in self.running:
            self.running.remove(seq)
        self.retry.append(seq)               # re-admit on the next schedule() call

    def finish(self, seq: Sequence) -> None:
        seq.finished = True
        if seq in self.running:
            self.running.remove(seq)
        self.bm.free_blocks(seq.block_table)
        seq.block_table = []


# ---------------------------------------------------------------------- engine
class MiniEngine:
    def __init__(self, model_dir: str, num_blocks: int = 512, block_size: int = 16,
                 max_num_seqs: int = 8):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_dir, torch_dtype=torch.float16, trust_remote_code=True).cuda().eval()
        cfg = self.model.config
        self.n_layers = cfg.num_hidden_layers
        self.n_kv = cfg.num_key_value_heads
        self.n_heads = cfg.num_attention_heads
        self.head_dim = cfg.hidden_size // cfg.num_attention_heads
        self.block_size = block_size
        self.bm = BlockManager(num_blocks, block_size)
        self.sched = Scheduler(self.bm, max_num_seqs=max_num_seqs)
        # paged KV, one cache per layer: (n_layers, num_blocks, block_size, n_kv, head_dim)
        # (a single shared cache looked like it worked for prefill, but decode then
        #  read the last layer's K/V -- that is the classic paged-KV bug)
        self.k_cache = torch.zeros(self.n_layers, num_blocks, block_size, self.n_kv,
                                   self.head_dim, device="cuda", dtype=torch.float16)
        self.v_cache = torch.zeros_like(self.k_cache)
        self._next_sid = 0

    # -- helpers ---------------------------------------------------------
    def _slots(self, seq: Sequence, start: int, n: int) -> list[tuple[int, int]]:
        """Map token positions [start, start+n) to (block, offset) slots."""
        out = []
        for pos in range(start, start + n):
            blk_idx, off = divmod(pos, self.block_size)
            out.append((seq.block_table[blk_idx], off))
        return out

    @torch.no_grad()
    def _forward(self, seqs: list[Sequence], new_tokens: list[list[int]]) -> list[int]:
        """Run one prefill/decode pass for the given sequences. Returns next token ids."""
        outs = []
        for seq, toks in zip(seqs, new_tokens):
            start = seq.computed
            n = len(toks)
            ids = torch.tensor([toks], device="cuda")
            h = self.model.model.embed_tokens(ids)
            pos = torch.arange(start, start + n, device="cuda").unsqueeze(0)
            slots = self._slots(seq, start, n)
            blk = torch.tensor([b for b, _ in slots], device="cuda")
            off = torch.tensor([o for _, o in slots], device="cuda")

            for li, layer in enumerate(self.model.model.layers):
                residual = h
                h = layer.input_layernorm(h)
                q = layer.self_attn.q_proj(h).view(1, n, self.n_heads, self.head_dim).transpose(1, 2)
                k = layer.self_attn.k_proj(h).view(1, n, self.n_kv, self.head_dim).transpose(1, 2)
                v = layer.self_attn.v_proj(h).view(1, n, self.n_kv, self.head_dim).transpose(1, 2)
                cos, sin = self.model.model.rotary_emb(v, pos)
                q, k = apply_rotary_pos_emb(q, k, cos, sin)

                # append the new K/V into the paged cache
                self.k_cache[li, blk, off] = k[0].transpose(0, 1)
                self.v_cache[li, blk, off] = v[0].transpose(0, 1)

                ctx = start + n
                gblk, goff = [], []
                for pp in range(ctx):
                    b, o2 = divmod(pp, self.block_size)
                    gblk.append(seq.block_table[b])
                    goff.append(o2)
                gblk = torch.tensor(gblk, device="cuda")
                goff = torch.tensor(goff, device="cuda")
                K = self.k_cache[li, gblk, goff]        # (ctx, n_kv, D)
                V = self.v_cache[li, gblk, goff]

                group = self.n_heads // self.n_kv
                qf = q[0].float().view(self.n_kv, group, n, self.head_dim)
                Kf = K.float().permute(1, 0, 2)          # (n_kv, ctx, D)
                Vf = V.float().permute(1, 0, 2)
                logits = torch.einsum("hgnd,hcd->hgnc", qf, Kf) / (self.head_dim ** 0.5)
                qi = torch.arange(start, ctx, device="cuda").view(1, 1, n, 1)
                ki = torch.arange(ctx, device="cuda").view(1, 1, 1, ctx)
                logits = logits.masked_fill(ki > qi, float("-inf"))
                p = torch.softmax(logits, dim=-1)
                o = torch.einsum("hgnc,hcd->hgnd", p, Vf)      # (n_kv, group, n, D)
                # heads must be interleaved back in the original (head = kv*group + g) order
                o = o.permute(2, 0, 1, 3).reshape(1, n, self.n_heads * self.head_dim).to(h.dtype)
                h = residual + layer.self_attn.o_proj(o)

                residual = h
                h2 = layer.post_attention_layernorm(h)
                h2 = layer.mlp.down_proj(F.silu(layer.mlp.gate_proj(h2)) * layer.mlp.up_proj(h2))
                h = residual + h2

            h = self.model.model.norm(h)
            logits = self.model.lm_head(h)[0, -1].float()
            outs.append(int(torch.argmax(logits)))
            seq.computed = ctx
        return outs

    # -- public API ------------------------------------------------------
    def add_prompt(self, text: str, max_new: int = 32) -> Sequence:
        ids = self.tok(text, return_tensors="pt").input_ids[0].tolist()
        seq = Sequence(self._next_sid, ids, max_new)
        self._next_sid += 1
        self.sched.add(seq)
        return seq

    def step(self) -> int:
        """One scheduler iteration: admit/prefill new seqs, decode running ones."""
        prefill, decode = self.sched.schedule()
        done = 0
        for seq in prefill:
            if seq.finished or not seq.block_table:
                continue          # preempted during this same step
            nxt = self._forward([seq], [seq.all_ids])[0]     # caches the whole prompt
            seq.output_ids.append(nxt)
            if self._finished(seq, nxt):
                done += 1
        for seq in decode:
            if seq.finished or not seq.block_table:
                continue          # preempted during this same step
            nxt = self._forward([seq], [[seq.output_ids[-1]]])[0]  # cache last emitted token
            seq.output_ids.append(nxt)
            if self._finished(seq, nxt):
                done += 1
        return done

    def _finished(self, seq: "Sequence", nxt: int) -> bool:
        if len(seq.output_ids) >= seq.max_new or nxt == self.tok.eos_token_id:
            self.sched.finish(seq)
            return True
        return False

    def has_work(self) -> bool:
        return bool(self.sched.waiting or self.sched.running)

    def stats(self) -> dict:
        return {"peak_blocks": self.bm.peak_used, "util": round(self.bm.utilization, 3),
                "preempted": self.sched.preempted, "num_blocks": self.bm.num_blocks}


# ----------------------------------------------------------------------- cli
def check() -> None:
    """Correctness: greedy output must match HF generate for the same prompt."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_dir = str(ROOT / "models" / "qwen2.5-0.5b-instruct")
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    hf = AutoModelForCausalLM.from_pretrained(
        model_dir, torch_dtype=torch.float16, trust_remote_code=True).cuda().eval()

    prompt = "计算 269 + 144 的值。只输出数字结果。"
    text = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                   tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt").input_ids.cuda()
    with torch.no_grad():
        ref = hf.generate(ids, max_new_tokens=16, do_sample=False,
                          pad_token_id=tok.eos_token_id)
    ref_out = tok.decode(ref[0, ids.shape[1]:], skip_special_tokens=True)

    eng = MiniEngine(model_dir, num_blocks=64, block_size=16, max_num_seqs=1)
    seq = eng.add_prompt(text, max_new=16)
    t0 = time.time()
    while eng.has_work():
        eng.step()
    dt = time.time() - t0
    mine = tok.decode(seq.output_ids, skip_special_tokens=True)
    print(f"HF   : {ref_out!r}")
    print(f"mine : {mine!r}")
    print(f"match: {ref_out.strip() == mine.strip()}  ({dt:.2f}s, {eng.stats()})")


def bench(qps: int = 8, n: int = 24, num_blocks: int = 256) -> None:
    model_dir = str(ROOT / "models" / "qwen2.5-0.5b-instruct")
    eng = MiniEngine(model_dir, num_blocks=num_blocks, block_size=16, max_num_seqs=8)
    tok_id = eng.tok.eos_token_id
    arrivals = [i / qps for i in range(n)]
    start = time.time()
    issued = 0
    ttfts, done_t, tokens = [], [], 0
    steps = 0
    stall = 0
    while eng.has_work() or issued < n:
        steps += 1
        if steps > 4000:
            print("  [stop] step cap reached (possible block deadlock)")
            break
        now = time.time() - start
        while issued < n and arrivals[issued] <= now:
            eng.add_prompt(f"计算 {issued} + {issued} 的值。只输出数字结果。", max_new=16)
            issued += 1
        before = len(eng.sched.running)
        n_done = eng.step()
        if n_done:
            tokens += 16 * n_done
            done_t.append(time.time() - start)
            stall = 0
        elif len(eng.sched.running) == before and not eng.sched.running:
            stall += 1
            if stall > 50:
                print("  [stop] no runnable sequence and no free blocks (deadlock guard)")
                break
    elapsed = time.time() - start
    print(json.dumps({"qps_target": qps, "requests": n, "elapsed_s": round(elapsed, 2),
                      "throughput_tok_s": round(tokens / elapsed, 1),
                      "stats": eng.stats()}, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--qps", type=int, default=8)
    ap.add_argument("--blocks", type=int, default=256)
    args = ap.parse_args()
    if args.check:
        check()
    if args.bench:
        bench(args.qps, num_blocks=args.blocks)


if __name__ == "__main__":
    main()
