"""A hand-written paged decode-attention kernel in Triton (flash-decoding style).

Why: PagedAttention is the core of vLLM, and "I understand it" is much weaker
than "I implemented its gather + online softmax". This file implements decode
attention directly over a paged KV cache (block table -> physical blocks),
without materialising the contiguous K/V tensor the way the PyTorch baseline
must.

Structure (same two-pass idea vLLM uses for long-context decode):
  kernel 1  per (head, split): iterate a chunk of blocks, online-softmax into
            partial (m, l, acc)
  kernel 2  combine splits with a numerically stable merge

Correctness is checked against a PyTorch reference on real cache layouts, and
latency is measured at 1k / 4k / 16k context.

  wsl -d vllm -- /opt/vllm/bin/python -m bench.triton_paged_attn
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import torch
import triton
import triton.language as tl


@triton.jit
def _partial(q_ptr, k_ptr, v_ptr, bt_ptr, seq_len,
             acc_ptr, m_ptr, l_ptr,
             stride_blk, stride_n, stride_h,
             H: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr,
             BLOCK_N: tl.constexpr, SPLIT_BLOCKS: tl.constexpr, sm_scale):
    split = tl.program_id(0)
    h = tl.program_id(1)
    kvh = h // (H // HKV)

    offs_d = tl.arange(0, D)
    q = tl.load(q_ptr + h * D + offs_d).to(tl.float32)

    n_blocks = tl.cdiv(seq_len, BLOCK_N)
    start = split * SPLIT_BLOCKS
    end = tl.minimum(start + SPLIT_BLOCKS, n_blocks)

    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros([D], dtype=tl.float32)

    for j in range(start, end):
        blk = tl.load(bt_ptr + j)
        offs_n = tl.arange(0, BLOCK_N)
        idx = (blk * stride_blk + offs_n[:, None] * stride_n
               + kvh * stride_h + offs_d[None, :])
        k = tl.load(k_ptr + idx).to(tl.float32)

        qk = tl.sum(k * q[None, :], axis=1) * sm_scale
        tok = j * BLOCK_N + offs_n
        qk = tl.where(tok < seq_len, qk, -float("inf"))

        m_new = tl.maximum(m_i, tl.max(qk, 0))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(qk - m_new)

        l_i = l_i * alpha + tl.sum(p, 0)
        v = tl.load(v_ptr + idx).to(tl.float32)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m_i = m_new

    tl.store(acc_ptr + (split * H + h) * D + offs_d, acc)
    tl.store(m_ptr + split * H + h, m_i)
    tl.store(l_ptr + split * H + h, l_i)


@triton.jit
def _combine(acc_ptr, m_ptr, l_ptr, out_ptr,
             H: tl.constexpr, D: tl.constexpr, NS: tl.constexpr):
    h = tl.program_id(0)
    offs_d = tl.arange(0, D)
    offs_s = tl.arange(0, NS)

    m = tl.load(m_ptr + offs_s * H + h)
    l = tl.load(l_ptr + offs_s * H + h)
    acc = tl.load(acc_ptr + (offs_s[:, None] * H + h) * D + offs_d[None, :])

    mmax = tl.max(m, 0)
    w = tl.exp(m - mmax)
    denom = tl.sum(l * w, 0)
    num = tl.sum(acc * w[:, None], 0)
    tl.store(out_ptr + h * D + offs_d, num / denom)


def paged_decode_attn(q, k_cache, v_cache, block_table, seq_len,
                      block_size: int, num_splits: int, sm_scale: float) -> torch.Tensor:
    H, D = q.shape
    HKV = k_cache.shape[2]
    n_blocks = math.ceil(seq_len / block_size)
    split_blocks = max(1, math.ceil(n_blocks / num_splits))
    ns = math.ceil(n_blocks / split_blocks)

    acc = torch.empty((ns, H, D), device=q.device, dtype=torch.float32)
    m = torch.empty((ns, H), device=q.device, dtype=torch.float32)
    l = torch.empty((ns, H), device=q.device, dtype=torch.float32)
    out = torch.empty((H, D), device=q.device, dtype=q.dtype)

    _partial[(ns, H)](
        q, k_cache, v_cache, block_table, seq_len,
        acc, m, l,
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        H=H, HKV=HKV, D=D, BLOCK_N=block_size,
        SPLIT_BLOCKS=split_blocks, sm_scale=sm_scale,
    )
    _combine[(H,)](acc, m, l, out, H=H, D=D, NS=ns)
    return out


def reference(q, k_cache, v_cache, block_table, seq_len, block_size, sm_scale):
    """Materialise the contiguous KV the way a non-paged implementation has to."""
    H, D = q.shape
    HKV = k_cache.shape[2]
    n_blocks = math.ceil(seq_len / block_size)
    idx = block_table[:n_blocks].long()
    k = k_cache.index_select(0, idx).reshape(-1, HKV, D)[:seq_len]
    v = v_cache.index_select(0, idx).reshape(-1, HKV, D)[:seq_len]
    rep = H // HKV
    k = k.repeat_interleave(rep, dim=1).float()
    v = v.repeat_interleave(rep, dim=1).float()
    scores = torch.einsum("hd,nhd->hn", q.float(), k) * sm_scale
    p = torch.softmax(scores, dim=-1)
    return torch.einsum("hn,nhd->hd", p, v)


def time_us(fn, warmup=10, iters=50) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters * 1000.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/tables/triton_paged_attn.csv")
    args = ap.parse_args()

    torch.manual_seed(0)
    device = "cuda"
    H, HKV, D, BLOCK = 12, 2, 128, 16
    sm_scale = 1.0 / math.sqrt(D)

    rows = []
    print(f"{'ctx':>7}{'max|diff|':>12}{'kern µs':>10}{'torch µs':>10}{'speedup':>9}")
    for ctx in (1024, 4096, 16384):
        n_blocks = ctx // BLOCK
        q = torch.randn(H, D, device=device, dtype=torch.float16)
        k_cache = torch.randn(n_blocks, BLOCK, HKV, D, device=device, dtype=torch.float16)
        v_cache = torch.randn(n_blocks, BLOCK, HKV, D, device=device, dtype=torch.float16)
        block_table = torch.randperm(n_blocks, device=device).to(torch.int32)

        num_splits = min(64, max(4, n_blocks // 8))
        out = paged_decode_attn(q, k_cache, v_cache, block_table, ctx, BLOCK, num_splits, sm_scale)
        ref = reference(q, k_cache, v_cache, block_table, ctx, BLOCK, sm_scale)
        diff = (out.float() - ref).abs().max().item()

        t_kernel = time_us(lambda: paged_decode_attn(
            q, k_cache, v_cache, block_table, ctx, BLOCK, num_splits, sm_scale))
        t_ref = time_us(lambda: reference(q, k_cache, v_cache, block_table, ctx, BLOCK, sm_scale))
        print(f"{ctx:>7}{diff:>12.4f}{t_kernel:>10.1f}{t_ref:>10.1f}{t_ref / t_kernel:>8.2f}x")
        rows.append({
            "context": ctx, "num_splits": num_splits,
            "max_abs_diff": round(diff, 5),
            "triton_us": round(t_kernel, 2),
            "torch_us": round(t_ref, 2),
            "speedup": round(t_ref / t_kernel, 3),
            "triton_gbps_effective": round(
                (2 * ctx * HKV * D * 2) / (t_kernel * 1e-6) / 1e9, 1),
        })

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)
    (out_path.parent / "triton_paged_attn_meta.json").write_text(
        json.dumps({"H": H, "HKV": HKV, "D": D, "block": BLOCK,
                    "gpu": torch.cuda.get_device_name(0),
                    "triton": triton.__version__}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print(f"\n[write] {out_path}")


if __name__ == "__main__":
    main()
