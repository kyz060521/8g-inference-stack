"""Head-to-head: our Triton paged-decode kernel vs vLLM's paged_attention_v2.

Why this file exists: the 13.2 numbers (6.4-7.7x) compared against a *naive*
PyTorch baseline that materialises the contiguous KV tensor and calls SDPA. That
is a fair "before/after" but it is not a fair "is my kernel good" test -- the real
competitor is vLLM's own paged_attention_v2.

This script builds the exact same paged inputs, checks all three produce the same
output, and times:
    naive torch (materialise + SDPA)   -- the old baseline
    triton (ours, flash-decoding)      -- our kernel
    vLLM paged_attention_v2            -- the real competitor

  wsl -d vllm -- /opt/vllm/bin/python -m bench.triton_vs_vllm
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "tables" / "triton_vs_vllm.json"


def build(seq_len: int, H: int = 32, KV: int = 4, D: int = 128,
          block_size: int = 16, n_blocks_extra: int = 8):
    torch.manual_seed(0)
    nb = (seq_len + block_size - 1) // block_size
    n_blocks = nb + n_blocks_extra
    q = torch.randn(H, D, device="cuda", dtype=torch.float16) * 0.1
    # logical KV: (n_blocks*BS, KV, D), block_table maps logical -> physical blocks
    k_log = torch.randn(n_blocks * block_size, KV, D, device="cuda", dtype=torch.float16) * 0.1
    v_log = torch.randn(n_blocks * block_size, KV, D, device="cuda", dtype=torch.float16) * 0.1
    # our kernel's layout: (n_blocks, block_size, KV, D)
    k_tri = k_log.view(n_blocks, block_size, KV, D)
    v_tri = v_log.view(n_blocks, block_size, KV, D)
    ids = torch.randperm(n_blocks, device="cuda")[:nb].to(torch.int32)
    block_table = torch.zeros(1, nb, device="cuda", dtype=torch.int32)
    block_table[0, :nb] = ids
    seq_lens = torch.tensor([seq_len], device="cuda", dtype=torch.int32)
    # vLLM layout: key (nb, KV, D//8, BS, 8), value (nb, KV, D, BS)
    x = 8
    k_vllm = k_tri.permute(0, 2, 3, 1).reshape(n_blocks, KV, D, block_size)
    k_vllm = k_vllm.view(n_blocks, KV, D // x, x, block_size).permute(0, 1, 2, 4, 3).contiguous()
    v_vllm = v_tri.permute(0, 2, 3, 1).contiguous()
    return (q, k_tri, v_tri, block_table, seq_lens, block_size,
            k_vllm, v_vllm, nb, n_blocks)


def naive_torch(q, k_cache, v_cache, block_table, seq_len, block_size, scale):
    # materialise the contiguous KV for this sequence
    nb = (seq_len + block_size - 1) // block_size
    blocks = block_table[0, :nb].long()
    k = k_cache[blocks].reshape(-1, k_cache.shape[2], k_cache.shape[3])[:seq_len]  # (S, KV, D)
    v = v_cache[blocks].reshape(-1, v_cache.shape[2], v_cache.shape[3])[:seq_len]
    kv_heads = k.shape[1]
    g = q.shape[0] // kv_heads
    qf = q.float().view(kv_heads, g, -1)                     # (KV, G, D)
    kf = k.float().permute(1, 0, 2)                          # (KV, S, D)
    vf = v.float().permute(1, 0, 2)
    logits = torch.einsum("hgd,h sd->hgs", qf, kf) * scale   # (KV, G, S)
    p = torch.softmax(logits, dim=-1)
    out = torch.einsum("hgs,hsd->hgd", p, vf)
    return out.reshape(q.shape[0], q.shape[1]).to(q.dtype)


def main() -> None:
    import sys
    sys.path.insert(0, str(ROOT))
    import vllm  # noqa: F401  registers torch.ops._C.paged_attention_v2
    from bench.triton_paged_attn import paged_decode_attn, time_us

    H, KV, D, BS = 32, 4, 128, 16
    scale = 1.0 / (D ** 0.5)
    rows = []
    for seq_len in (1024, 4096, 16384):
        q, kc, vc, bt, sl, bs, k_vllm, v_vllm, nb, n_blocks = build(
            seq_len, H=H, KV=KV, D=D, block_size=BS)
        ref = naive_torch(q, kc, vc, bt, seq_len, bs, scale)
        tri = paged_decode_attn(q, kc, vc, bt, seq_len, block_size=bs,
                               num_splits=max(1, seq_len // 512), sm_scale=scale)
        torch.cuda.synchronize()
        err_tri = float((ref.float() - tri.float()).abs().max())

        # vLLM paged_attention_v2
        max_blocks = bt.shape[1]
        q_vllm = q.unsqueeze(0)                # (1, H, D)
        out = torch.empty_like(q_vllm)
        exp_sums = torch.empty(H, max_blocks, dtype=torch.float32, device="cuda")
        max_logits = torch.empty_like(exp_sums)
        tmp_out = torch.empty(H, max_blocks, D, dtype=torch.float16, device="cuda")
        bt_pad = bt

        def run_vllm():
            torch.ops._C.paged_attention_v2(
                out, exp_sums, max_logits, tmp_out, q_vllm, k_vllm, v_vllm, KV, scale,
                bt_pad, sl, bs, max_blocks, None, "auto", 1.0, 1.0,
                0,   # tp_rank
                0, 0, 1, 0)  # blocksparse off

        run_vllm()
        torch.cuda.synchronize()
        err_vllm = float((ref.float() - out[0].float()).abs().max())

        t_naive = time_us(lambda: naive_torch(q, kc, vc, bt, seq_len, bs, scale))
        t_tri = time_us(lambda: paged_decode_attn(q, kc, vc, bt, seq_len, block_size=bs,
                                                  num_splits=max(1, seq_len // 512),
                                                  sm_scale=scale))
        t_vllm = time_us(run_vllm)
        rows.append({"seq_len": seq_len, "naive_us": round(t_naive, 1),
                     "triton_us": round(t_tri, 1), "vllm_us": round(t_vllm, 1),
                     "speedup_vs_naive": round(t_naive / t_tri, 2),
                     "vs_vllm_ratio": round(t_vllm / t_tri, 2),
                     "max_err_triton": err_tri, "max_err_vllm": err_vllm})
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)

    OUT.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[write] {OUT}")


if __name__ == "__main__":
    main()
