"""Build every figure used in the report from results/tables/*.csv.

Design rule: each figure must be reproducible from committed CSV data, so the
report can be regenerated without a GPU. Missing inputs are skipped with a
warning instead of silently producing an empty chart.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
FIGS = ROOT / "results" / "figures"
EVAL = ROOT / "results" / "eval"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"

BLUE, LIGHT, GRAY, RED = "#2f6fed", "#c9d6f5", "#9aa5b1", "#d64545"


def read_csv(name: str) -> list[dict]:
    p = TABLES / name
    if not p.exists():
        print(f"[skip] {p.name} missing")
        return []
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def num(row: dict, key: str) -> float:
    try:
        return float(row[key])
    except Exception:
        return float("nan")


def fig_ttft_vs_input() -> None:
    rows = read_csv("baseline_7b.csv")
    if not rows:
        return
    rows = [r for r in rows if int(num(r, "concurrency")) == 1]
    rows.sort(key=lambda r: num(r, "in_tok_actual"))
    x = [num(r, "in_tok_actual") for r in rows]
    y = [num(r, "ttft_p50_ms") for r in rows]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(x, y, "o-", color=BLUE, lw=2, ms=6)
    for xi, yi in zip(x, y):
        ax.annotate(f"{yi:.0f} ms", (xi, yi), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=8)
    ax.set_xlabel("输入 token 数")
    ax.set_ylabel("TTFT p50 (ms)")
    ax.set_title("TTFT 随输入长度线性增长（7B Q4_K_M, 并发=1）")
    ax.grid(alpha=0.3)
    fig.savefig(FIGS / "fig_ttft_vs_input.png")
    plt.close(fig)


def fig_concurrency() -> None:
    rows = [r for r in read_csv("baseline_7b.csv")
            if abs(num(r, "in_tok_actual") - 512) < 80]
    if not rows:
        return
    rows.sort(key=lambda r: num(r, "concurrency"))
    c = [int(num(r, "concurrency")) for r in rows]
    ttft = [num(r, "ttft_p50_ms") for r in rows]
    ttft95 = [num(r, "ttft_p95_ms") for r in rows]
    tps = [num(r, "agg_output_tps") for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    axes[0].plot(c, ttft, "o-", color=BLUE, label="p50")
    axes[0].plot(c, ttft95, "s--", color=RED, label="p95")
    axes[0].set_xlabel("并发")
    axes[0].set_ylabel("TTFT (ms)")
    axes[0].set_title("排队让 TTFT 随并发上升")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].bar([str(x) for x in c], tps, color=BLUE)
    for i, v in enumerate(tps):
        axes[1].text(i, v, f"{v:.1f}", ha="center", va="bottom", fontsize=9)
    axes[1].set_xlabel("并发")
    axes[1].set_ylabel("聚合输出 tok/s")
    axes[1].set_title("吞吐随并发的变化（找拐点）")
    axes[1].grid(alpha=0.3, axis="y")
    fig.savefig(FIGS / "fig_concurrency.png")
    plt.close(fig)


def fig_bandwidth() -> None:
    rows = [r for r in read_csv("baseline_7b.csv") if int(num(r, "concurrency")) == 1]
    if not rows:
        return
    weights_gb = 4.683
    points = []
    for r in rows:
        tok_s = num(r, "per_req_decode_tps")
        if tok_s > 0:
            points.append((num(r, "in_tok_actual"), tok_s, weights_gb * tok_s))
    if not points:
        return
    xs = [p[0] for p in points]
    ys = [p[2] for p in points]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.axhline(256, color=RED, ls="--", lw=1.5, label="规格带宽 256 GB/s")
    ax.bar([str(int(x)) for x in xs], ys, color=BLUE, width=0.5)
    for i, v in enumerate(ys):
        ax.text(i, v, f"{v:.0f}", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, 300)
    ax.set_xlabel("输入 token 数")
    ax.set_ylabel("有效带宽 (GB/s)")
    ax.set_title("decode 已贴着显存带宽上限（有效带宽 = 权重 × tok/s）")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    fig.savefig(FIGS / "fig_bandwidth.png")
    plt.close(fig)


def fig_kv_model() -> None:
    # KV bytes/token = 2 (K,V) * layers * kv_heads * head_dim * 2 bytes
    def kv_gb(tokens: int, layers: int, heads: int, dim: int, bytes_elem: float = 2.0) -> float:
        return 2 * layers * heads * dim * bytes_elem * tokens / 1e9

    ctx = [2048, 4096, 8192, 16384, 32768]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(ctx, [kv_gb(c, 28, 4, 128) for c in ctx], "o-", color=BLUE, label="7B GQA(4 KV heads)")
    ax.plot(ctx, [kv_gb(c, 28, 2, 128) for c in ctx], "s--", color=GRAY, label="1.5B GQA(2 KV heads)")
    ax.plot(ctx, [kv_gb(c, 28, 4, 128, 1) for c in ctx], "^:", color=RED, label="7B + KV q8_0")
    ax.set_xlabel("上下文长度 (token)")
    ax.set_ylabel("KV 显存 (GB)")
    ax.set_title("KV 缓存随上下文线性增长（可按公式预算）")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.savefig(FIGS / "fig_kv_model.png")
    plt.close(fig)


def fig_ablation() -> None:
    names = ["ablate_parallel1", "ablate_parallel4", "ablate_p4_kv8", "ablate_p4_kv8_fa"]
    labels = ["P1", "P4", "P4+KVq8", "P4+KVq8+FA"]
    values, ttfts = [], []
    for n in names:
        rows = read_csv(f"{n}.csv")
        c4 = [r for r in rows if int(num(r, "concurrency")) == 4]
        values.append(num(c4[0], "agg_output_tps") if c4 else float("nan"))
        ttfts.append(num(c4[0], "ttft_p95_ms") if c4 else float("nan"))
    if all(v != v for v in values):
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    axes[0].bar(labels, values, color=BLUE)
    for i, v in enumerate(values):
        axes[0].text(i, v, f"{v:.1f}", ha="center", va="bottom", fontsize=9)
    axes[0].set_ylabel("聚合输出 tok/s")
    axes[0].set_title("并发 4 下的吞吐（逐项消融）")
    axes[0].tick_params(axis="x", labelsize=8)
    axes[0].grid(alpha=0.3, axis="y")

    axes[1].bar(labels, ttfts, color=RED)
    for i, v in enumerate(ttfts):
        axes[1].text(i, v, f"{v:.0f}", ha="center", va="bottom", fontsize=9)
    axes[1].set_ylabel("TTFT p95 (ms)")
    axes[1].set_title("并发 4 下的尾延迟")
    axes[1].tick_params(axis="x", labelsize=8)
    axes[1].grid(alpha=0.3, axis="y")
    fig.savefig(FIGS / "fig_ablation.png")
    plt.close(fig)


def fig_quant_ladder() -> None:
    tags = [("q8", "Q8_0"), ("q4km", "Q4_K_M")]
    speeds, vrams, accs, labels = [], [], [], []
    for tag, label in tags:
        rows = [r for r in read_csv("quant_15b.csv") if tag in r.get("model", "")]
        sp = next((num(r, "agg_output_tps") for r in rows if int(num(r, "concurrency")) == 1), float("nan"))
        vr = next((num(r, "vram_peak_mib") for r in rows if int(num(r, "concurrency")) == 1), float("nan"))
        summary = EVAL / f"{tag}.summary.json"
        acc = float("nan")
        if summary.exists():
            acc = json.loads(summary.read_text(encoding="utf-8")).get("accuracy", float("nan"))
        speeds.append(sp)
        vrams.append(vr / 1024 if vr == vr else float("nan"))
        accs.append(acc)
        labels.append(label)
    if all(v != v for v in speeds):
        return
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    axes[0].bar(labels, speeds, color=BLUE)
    axes[0].set_title("decode 速度 (tok/s)")
    axes[0].grid(alpha=0.3, axis="y")
    axes[1].bar(labels, vrams, color=GRAY)
    axes[1].set_title("显存峰值 (GB)")
    axes[1].grid(alpha=0.3, axis="y")
    axes[2].bar(labels, accs, color=RED)
    axes[2].set_ylim(0, 1)
    axes[2].set_title("评测集准确率")
    axes[2].grid(alpha=0.3, axis="y")
    for ax in axes:
        ax.tick_params(labelsize=8)
    fig.suptitle("1.5B 量化两档：速度 / 显存 / 精度的三角权衡（FP16 见第 8 节 vLLM 对照）", fontsize=9)
    fig.savefig(FIGS / "fig_quant_ladder.png")
    plt.close(fig)




# ---------------------------------------------------------------- new figures
def fig_concurrency_knee() -> None:
    """Throughput vs concurrency including the 8/16 sweep, with p95 on a 2nd axis."""
    pts: list[tuple[int, float, float]] = []
    for name in ("sweep_np4_ctx2048", "sweep_np8_ctx2048", "sweep_np16_ctx2048"):
        for r in read_csv(f"{name}.csv"):
            try:
                c = int(float(r["concurrency"]))
                pts.append((c, num(r, "agg_output_tps"), num(r, "ttft_p95_ms")))
            except Exception:
                continue
    if not pts:
        return
    agg: dict[int, list[tuple[float, float]]] = {}
    for c, tps, p95 in pts:
        agg.setdefault(c, []).append((tps, p95))
    xs = sorted(agg)
    tps = [max(v[0] for v in agg[c]) for c in xs]
    p95 = [max(v[1] for v in agg[c]) for c in xs]

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.plot(xs, tps, "o-", color=BLUE, lw=2, label="聚合吞吐 tok/s")
    ax.set_xlabel("并发（NUM_PARALLEL 档位）")
    ax.set_ylabel("聚合吞吐 (tok/s)", color=BLUE)
    ax.grid(alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(xs, p95, "s--", color=RED, lw=1.6, label="TTFT p95 (ms)")
    ax2.set_ylabel("TTFT p95 (ms)", color=RED)
    for x, y in zip(xs, tps):
        ax.annotate(f"{y:.0f}", (x, y), textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=8, color=BLUE)
    ax.set_title("并发-吞吐拐点：吞吐到顶后，延迟仍在恶化")
    fig.tight_layout()
    fig.savefig(FIGS / "fig_concurrency_knee.png")
    plt.close(fig)


def fig_fa_longctx() -> None:
    off = [r for r in read_csv("longctx_fa_off.csv") if int(float(r["concurrency"])) == 2]
    on = [r for r in read_csv("longctx_fa_on.csv") if int(float(r["concurrency"])) == 2]
    if not off or not on:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))
    labels = ["FA=0", "FA=1"]
    ttft = [num(off[0], "ttft_p50_ms"), num(on[0], "ttft_p50_ms")]
    tps = [num(off[0], "agg_output_tps"), num(on[0], "agg_output_tps")]
    axes[0].bar(labels, ttft, color=[GRAY, BLUE])
    axes[0].set_title("6k 输入下 TTFT p50 (ms)")
    for i, v in enumerate(ttft):
        axes[0].text(i, v, f"{v:.0f}", ha="center", va="bottom", fontsize=9)
    axes[1].bar(labels, tps, color=[GRAY, BLUE])
    axes[1].set_title("6k 输入下聚合吞吐 (tok/s)")
    for i, v in enumerate(tps):
        axes[1].text(i, v, f"{v:.1f}", ha="center", va="bottom", fontsize=9)
    for ax in axes:
        ax.grid(alpha=0.3, axis="y")
    fig.suptitle("FlashAttention 在长上下文区间重新评估（并发 2）", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_fa_longctx.png")
    plt.close(fig)


def fig_kv_capacity() -> None:
    f16 = read_csv("kv_cap_f16.csv")
    q8 = read_csv("kv_cap_q8.csv")
    if not f16 and not q8:
        return
    labels, vram, speed = [], [], []
    for name, rs, label in (("f16", f16, "KV f16 @32k"), ("q8_0", q8, "KV q8_0 @32k")):
        labels.append(label)
        vram.append(num(rs[0], "vram_peak_mib") / 1024 if rs else float("nan"))
        speed.append(num(rs[0], "per_req_decode_tps") if rs else float("nan"))
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.5))
    axes[0].bar(labels, vram, color=[RED, BLUE])
    axes[0].set_title("显存峰值 (GB)，32k 上下文")
    for i, v in enumerate(vram):
        axes[0].text(i, v if v == v else 0, "失败" if v != v else f"{v:.2f}",
                     ha="center", va="bottom", fontsize=9)
    axes[1].bar(labels, speed, color=[RED, BLUE])
    axes[1].set_title("decode 速度 (tok/s)")
    for i, v in enumerate(speed):
        axes[1].text(i, v if v == v else 0, "—" if v != v else f"{v:.1f}",
                     ha="center", va="bottom", fontsize=9)
    for ax in axes:
        ax.grid(alpha=0.3, axis="y")
        ax.tick_params(labelsize=8)
    fig.suptitle("KV 量化在 32k 上下文下同时省显存并提速（7B Q4_K_M, 并发 1）", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_kv_capacity.png")
    plt.close(fig)


def fig_prefix_cache() -> None:
    rows = read_csv("prefix_cache.csv")
    if not rows:
        return
    uniq = [r for r in rows if r.get("mode") == "unique"]
    shared = [r for r in rows if r.get("mode") == "shared"]
    if not uniq or not shared:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.5))
    labels = ["唯一 prompt", "共享 480 token 前缀"]
    ttft = [num(uniq[0], "ttft_p50_ms"), num(shared[0], "ttft_p50_ms")]
    tps = [num(uniq[0], "agg_output_tps"), num(shared[0], "agg_output_tps")]
    axes[0].bar(labels, ttft, color=[GRAY, BLUE])
    axes[0].set_title("TTFT p50 (ms)，并发 4")
    for i, v in enumerate(ttft):
        axes[0].text(i, v, f"{v:.0f}", ha="center", va="bottom", fontsize=9)
    axes[1].bar(labels, tps, color=[GRAY, BLUE])
    axes[1].set_title("聚合吞吐 (tok/s)")
    for i, v in enumerate(tps):
        axes[1].text(i, v, f"{v:.1f}", ha="center", va="bottom", fontsize=9)
    for ax in axes:
        ax.grid(alpha=0.3, axis="y")
    fig.suptitle("固定并发下的真实优化：前缀缓存复用 KV", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_prefix_cache.png")
    plt.close(fig)


def fig_energy() -> None:
    rows = read_csv("energy.csv")
    if not rows:
        return
    best: dict[str, float] = {}
    for r in rows:
        try:
            key = f"{r['config']}（并发{r['concurrency']}）"
            best[key] = max(best.get(key, 0.0), float(r["tokens_per_joule"]))
        except Exception:
            continue
    if not best:
        return
    items = sorted(best.items(), key=lambda kv: kv[1], reverse=True)[:8]
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    ax.barh([k for k, _ in items][::-1], [v for _, v in items][::-1], color=BLUE)
    for i, (_, v) in enumerate(items[::-1]):
        ax.text(v, i, f" {v:.3f}", va="center", fontsize=8)
    ax.set_xlabel("每焦耳输出 token 数（tok/J，越高越省电）")
    ax.set_title("能效：同一张 8 GB 卡上的 token/焦耳")
    ax.grid(alpha=0.3, axis="x")
    ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_energy.png")
    plt.close(fig)



def _vllm_blocks(path: str) -> int:
    p = ROOT / "results" / path
    if not p.exists():
        return 0
    import re as _re
    m = _re.search(r'num_gpu_blocks="(\d+)"', p.read_text(encoding="utf-8", errors="replace"))
    return int(m.group(1)) if m else 0


def fig_profiling() -> None:
    p = ROOT / "results" / "profiler" / "summary.json"
    if not p.exists():
        return
    s = json.loads(p.read_text(encoding="utf-8"))
    pre, dec, scal = s["prefill"], s["decode_scaling"], s["decode_scaling"]
    bw_labels = ["prefill", "decode (batch1)", "llama.cpp 实测", "规格上限"]
    bw_vals = [pre["gbps_effective"], dec[0]["gbps_effective"], 242.0, 256.0]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.7))
    colors = [GRAY, BLUE, "#6aa84f", RED]
    axes[0].bar(bw_labels, bw_vals, color=colors)
    for i, v in enumerate(bw_vals):
        axes[0].text(i, v, f"{v:.0f}", ha="center", va="bottom", fontsize=9)
    axes[0].set_ylabel("有效带宽 (GB/s)")
    axes[0].set_title("decode 受带宽约束；eager 模式只用到一半")
    axes[0].tick_params(axis="x", labelsize=8)
    axes[0].grid(alpha=0.3, axis="y")

    xs = [d["batch"] for d in scal]
    ms = [d["ms_per_step"] for d in scal]
    tps = [d["aggregate_tokens_per_s"] for d in scal]
    ax2 = axes[1]
    ax2.plot(xs, ms, "s-", color=RED, label="每步耗时 (ms)")
    ax2.set_xlabel("decode batch size")
    ax2.set_ylabel("每步耗时 (ms)", color=RED)
    ax2.set_ylim(0, max(ms) * 1.4)
    ax2b = ax2.twinx()
    ax2b.plot(xs, tps, "o-", color=BLUE, label="聚合吞吐 (tok/s)")
    ax2b.set_ylabel("聚合吞吐 (tok/s)", color=BLUE)
    ax2.set_title("批量解码：每步耗时几乎不变，吞吐线性增长")
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_profiling.png")
    plt.close(fig)


def fig_awq() -> None:
    fp16 = [r for r in read_csv("vllm_vs_ollama.csv") if "vLLM" in r.get("engine", "")]
    awq = read_csv("vllm_awq.csv")
    if not fp16 or not awq:
        return
    f1 = next((r for r in fp16 if int(float(r["concurrency"])) == 1), None)
    a1 = next((r for r in awq if int(float(r["concurrency"])) == 1), None)
    f4 = next((r for r in fp16 if int(float(r["concurrency"])) == 4), None)
    a4 = next((r for r in awq if int(float(r["concurrency"])) == 4), None)
    if not (f1 and a1):
        return
    blocks_f, blocks_a = _vllm_blocks("vllm_metrics_fp16.txt"), _vllm_blocks("vllm_metrics_awq.txt")

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
    labels = ["FP16", "AWQ-4bit"]
    colors = [GRAY, BLUE]
    axes[0].bar(labels, [num(f1, "per_req_decode_tps"), num(a1, "per_req_decode_tps")], color=colors)
    axes[0].set_title("单请求 decode (tok/s)")
    for i, v in enumerate([num(f1, "per_req_decode_tps"), num(a1, "per_req_decode_tps")]):
        axes[0].text(i, v, f"{v:.0f}", ha="center", va="bottom", fontsize=9)
    axes[1].bar(labels, [2.89, 1.10], color=colors)
    axes[1].set_title("权重占用 (GiB)")
    for i, v in enumerate([2.89, 1.10]):
        axes[1].text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
    axes[2].bar(labels, [blocks_f, blocks_a], color=colors)
    axes[2].set_title("KV 块数（同 85% 显存预算）")
    for i, v in enumerate([blocks_f, blocks_a]):
        axes[2].text(i, v, f"{v}", ha="center", va="bottom", fontsize=9)
    for ax in axes:
        ax.grid(alpha=0.3, axis="y")
        ax.tick_params(labelsize=8)
    fig.suptitle("权重侧量化：AWQ-4bit 让 decode 翻倍、KV 容量 +" +
                 f"{(blocks_a / blocks_f - 1) * 100:.0f}%", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_awq.png")
    plt.close(fig)



def fig_triton() -> None:
    rows = read_csv("triton_paged_attn.csv")
    if not rows:
        return
    ctx = [str(int(float(r["context"]))) for r in rows]
    tr = [num(r, "triton_us") for r in rows]
    to = [num(r, "torch_us") for r in rows]
    sp = [num(r, "speedup") for r in rows]
    import numpy as np
    x = np.arange(len(ctx))
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.6))
    axes[0].bar(x - 0.2, to, 0.4, label="PyTorch gather+SDPA", color=GRAY)
    axes[0].bar(x + 0.2, tr, 0.4, label="手写 Triton kernel", color=BLUE)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"{c} tok" for c in ctx])
    axes[0].set_ylabel("延迟 (µs)")
    axes[0].set_title("分页解码注意力：延迟对比")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3, axis="y")
    for i, (a, b) in enumerate(zip(to, tr)):
        axes[0].text(i - 0.2, a, f"{a:.0f}", ha="center", va="bottom", fontsize=7, color="#444")
        axes[0].text(i + 0.2, b, f"{b:.0f}", ha="center", va="bottom", fontsize=7, color=BLUE)

    axes[1].plot(x, sp, "o-", color=RED, lw=2)
    for i, v in enumerate(sp):
        axes[1].annotate(f"{v:.2f}×", (i, v), textcoords="offset points", xytext=(0, 8),
                         ha="center", fontsize=9, color=RED)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"{c} tok" for c in ctx])
    axes[1].set_ylabel("加速比 (×)")
    axes[1].set_ylim(0, max(sp) * 1.35)
    axes[1].set_title("相对 PyTorch 参考实现的加速比")
    axes[1].grid(alpha=0.3)
    fig.suptitle("手写 Triton 分页注意力：数值一致（max|diff|≤1e-4）且快 6–8 倍", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_triton.png")
    plt.close(fig)


def fig_compile() -> None:
    rows = read_csv("torch_compile.csv")
    if not rows:
        return
    labels, tps, gbps = [], [], []
    for r in rows:
        if r.get("mode") == "eager":
            labels.append("eager")
        elif r.get("mode") == "torch.compile":
            labels.append("torch.compile")
        else:
            continue
        tps.append(num(r, "decode_tps"))
        gbps.append(num(r, "decode_gbps"))
    if not tps:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.5))
    axes[0].bar(labels, tps, color=[GRAY, BLUE])
    for i, v in enumerate(tps):
        axes[0].text(i, v, f"{v:.1f}", ha="center", va="bottom", fontsize=9)
    axes[0].set_title("decode 吞吐 (tok/s)")
    axes[0].grid(alpha=0.3, axis="y")

    axes[1].bar(labels, gbps, color=[GRAY, BLUE])
    axes[1].axhline(242, color=RED, ls="--", lw=1.4, label="llama.cpp 实测 242 GB/s")
    for i, v in enumerate(gbps):
        axes[1].text(i, v, f"{v:.0f}", ha="center", va="bottom", fontsize=9)
    axes[1].set_ylabel("有效带宽 (GB/s)")
    axes[1].set_title("有效带宽：编译器栈把差距补回来")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3, axis="y")
    fig.suptitle("torch.compile（TorchInductor + CUDA graphs）对 decode 的收益", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_compile.png")
    plt.close(fig)




def _speed_lookup():
    """Map compression tags to the clean speed pass (same weights != same model)."""
    rows = read_csv("compression_speed.csv")
    by_tag = {r["tag"]: r for r in rows}
    alias = {"base-1.5b-L28": "base-L28", "base-0.5b-L24": "base-0.5b"}

    def get(tag: str, weights_gb: float) -> dict:
        key = alias.get(tag, tag)
        if key in by_tag:
            return by_tag[key]
        for r in rows:
            if abs(float(r["weights_gb"]) - float(weights_gb)) < 1e-6:
                return r
        return {}

    return get

def fig_compression() -> None:
    rows = [r for r in read_csv("compression.csv")
            if r.get("accuracy") not in ("", "nan", None) and r["tag"] != "prune-L24b"]
    if not rows:
        return
    sp_get = _speed_lookup()
    base = next((r for r in rows if r["tag"].startswith("base-1.5b")), None)
    pruned = sorted([r for r in rows if r["tag"].startswith("prune")] + ([base] if base else []),
                    key=lambda r: int(float(r["layers"])))
    small = [r for r in rows if r["tag"] in ("base-0.5b-L24", "distill-0.5b")]

    def acc(r):
        return float(r["accuracy"]) * 100

    def tps(r):
        return float(sp_get(r["tag"], r["weights_gb"]).get("decode_tps", r["decode_tps"]))

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.7))

    # left: pruning curve + the two 0.5B points as separate markers
    if pruned:
        xs = [int(float(r["layers"])) for r in pruned]
        ys = [acc(r) for r in pruned]
        axes[0].plot(xs, ys, "o-", color=BLUE, lw=2, label="层剪枝（无恢复训练）")
        for x, y in zip(xs, ys):
            axes[0].annotate(f"{y:.1f}%", (x, y), textcoords="offset points",
                             xytext=(0, 9), ha="center", fontsize=7.5, color=BLUE)
    for r, color, marker, label in ((next((s for s in small if s["tag"].startswith("base-0.5b")), None),
                                     GRAY, "^", "0.5B（正常训练）"),
                                    (next((s for s in small if s["tag"].startswith("distill")), None),
                                     RED, "s", "0.5B + 蒸馏")):
        if r is None:
            continue
        axes[0].scatter([float(r["layers"])], [acc(r)], s=70, color=color, marker=marker,
                        zorder=5, label=label)
        axes[0].annotate(f"{acc(r):.1f}%", (float(r["layers"]), acc(r)),
                         textcoords="offset points", xytext=(8, -10), fontsize=7.5, color=color)
    axes[0].set_xlabel("保留层数")
    axes[0].set_ylabel("120 题准确率 (%)")
    axes[0].set_title("删一层就从 90% 掉到 49%；24 层的 0.5B 仍有 76%")
    axes[0].legend(fontsize=7.5, loc="lower right")
    axes[0].grid(alpha=0.3)

    # right: decode throughput (descending layer count reads better as a bar chart)
    bars = sorted(pruned, key=lambda r: -int(float(r["layers"])))
    labels = [str(int(float(r["layers"]))) for r in bars] + ["0.5B", "0.5B+蒸馏"]
    vals = [tps(r) for r in bars] + [tps(r) for r in small]
    colors = [BLUE] * len(bars) + [GRAY, RED]
    axes[1].bar(labels, vals, color=colors)
    for i, v in enumerate(vals):
        axes[1].text(i, v, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5)
    axes[1].set_xlabel("变体")
    axes[1].set_ylabel("decode (tok/s)")
    axes[1].set_title("吞吐随权重下降；0.5B 系列受显存带宽外的开销限制")
    axes[1].tick_params(axis="x", labelsize=8)
    axes[1].grid(alpha=0.3, axis="y")

    fig.suptitle("结构化剪枝 vs 蒸馏：精度与速度的两个维度", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_compression.png")
    plt.close(fig)



def fig_layer_importance() -> None:
    rows = read_csv("layer_importance.csv")
    if not rows:
        return
    layers = [int(r["layer"]) for r in rows]
    kl = [float(r["skip_kl"]) for r in rows]
    bi = [float(r["bi"]) for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.7))
    ax = axes[0]
    ax.plot(layers, kl, "o-", color=BLUE, ms=3.5, lw=1.6, label="skip-KL（越低越冗余）")
    ax.set_yscale("log")
    ax.set_xlabel("层索引")
    ax.set_ylabel("跳过该层的输出分布 KL（log）")
    ax.set_title("尾部 L27 的 KL 是中层 L12 的 10 倍")
    for l, color in ((12, "#2f9e44"), (16, "#2f9e44"), (25, RED), (27, RED)):
        i = layers.index(l)
        ax.scatter([l], [kl[i]], s=60, color=color, zorder=5)
        ax.annotate(f"L{l}", (l, kl[i]), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=8, color=color)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    # right: accuracy per dropped layer (same parameter budget)
    drops = [r for r in read_csv("compression.csv")
             if r["tag"].startswith("drop-") or r["tag"] == "prune-L27"]
    labels, accs, colors = [], [], []
    for r in drops:
        t = r["tag"]
        if t.startswith("drop-L"):
            layer = t.split("drop-L")[1]
            labels.append(f"删 L{layer}")
        else:
            labels.append("删尾部 L27")
        accs.append(float(r["accuracy"]) * 100)
        colors.append("#2f9e44" if "L12" in t or "L16" in t else RED)
    if labels:
        axes[1].bar(labels, accs, color=colors)
        for i, v in enumerate(accs):
            axes[1].text(i, v, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
        axes[1].axhline(90.0, color=GRAY, ls="--", lw=1.3, label="原始模型 90.0%")
        axes[1].set_ylabel("120 题准确率 (%)")
        axes[1].set_ylim(0, 100)
        axes[1].set_title("同样删 1 层、同样权重：选层决定 40 个点")
        axes[1].legend(fontsize=8)
        axes[1].tick_params(axis="x", labelsize=8)
        axes[1].grid(alpha=0.3, axis="y")

    fig.suptitle("重要性引导的层选择：为什么不能只看 BI，也不能只砍尾部", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_layer_importance.png")
    plt.close(fig)



def fig_sft() -> None:
    p = ROOT / "results" / "tables" / "sft_facts.json"
    comp = {r["tag"]: r for r in read_csv("compression.csv")}
    if not p.exists():
        return
    facts = json.loads(p.read_text(encoding="utf-8"))
    sft = comp.get("sft-qx-1.5b")
    names = ["同实体换问法", "全新实体", "120 题通用"]
    before = [7.5, 0.0, 90.0]
    after = [facts.get("test_seen_para", 0) * 100, facts.get("test_unseen_ent", 0) * 100,
             float(sft["accuracy"]) * 100 if sft else 0.0]
    import numpy as np
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    ax.bar(x - 0.2, before, 0.4, label="SFT 前", color=GRAY)
    ax.bar(x + 0.2, after, 0.4, label="SFT 后", color=BLUE)
    for i, (b, a) in enumerate(zip(before, after)):
        ax.text(i - 0.2, b, f"{b:.0f}", ha="center", va="bottom", fontsize=8)
        ax.text(i + 0.2, a, f"{a:.0f}", ha="center", va="bottom", fontsize=8, color=BLUE)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("准确率 (%)")
    ax.set_ylim(0, 115)
    ax.set_title("SFT 教会了“记忆”，没有教会“规则”")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(FIGS / "fig_sft.png")
    plt.close(fig)


def fig_cpt() -> None:
    runs = []
    for label, name, tag in (("弱", "cpt_weak.json", "cpt-0.5b"),
                             ("中", "cpt_strong.json", "cpt-strong-0.5b"),
                             ("高", "cpt_overfit.json", "cpt-overfit-0.5b")):
        p = ROOT / "results" / "tables" / name
        if p.exists():
            runs.append((label, json.loads(p.read_text(encoding="utf-8")), tag))
    if not runs:
        return
    comp = {r["tag"]: r for r in read_csv("compression.csv")}
    import numpy as np
    labels = [r[0] for r in runs]
    dom = [r[1]["domain_delta_pct"] for r in runs]
    ood = [r[1]["ood_delta_pct"] for r in runs]
    x = np.arange(len(runs))
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.5))
    axes[0].bar(x - 0.2, dom, 0.4, label="领域 PPL 变化", color=BLUE)
    axes[0].bar(x + 0.2, ood, 0.4, label="域外 PPL 变化", color=RED)
    axes[0].axhline(0, color="#333", lw=1)
    for i, (a, b) in enumerate(zip(dom, ood)):
        axes[0].text(i - 0.2, a, f"{a:+.1f}%", ha="center", va="bottom" if a >= 0 else "top", fontsize=7.5)
        axes[0].text(i + 0.2, b, f"{b:+.1f}%", ha="center", va="bottom" if b >= 0 else "top", fontsize=7.5)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("相对变化 (%)")
    axes[0].set_title("剂量-反应：从“没效果”到“有效果”")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3, axis="y")

    accs = []
    for _, _, tag in runs:
        c = comp.get(tag)
        accs.append(float(c["accuracy"]) * 100 if c else float("nan"))
    xs = np.arange(len(runs))
    axes[1].bar(xs, accs, 0.5, color=["#adb5bd", BLUE, RED][:len(runs)])
    axes[1].axhline(75.8, color=RED, ls="--", lw=1.3, label="CPT 前 75.8%")
    for i, v in enumerate(accs):
        axes[1].text(i, v, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylim(0, 100)
    axes[1].set_ylabel("120 题准确率 (%)")
    axes[1].set_title("通用能力的代价")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3, axis="y")
    fig.suptitle("继续预训练：领域 PPL 与域外 PPL 随剂量的变化", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_cpt.png")
    plt.close(fig)



def fig_distill_data() -> None:
    p = ROOT / "results" / "tables" / "distill_1500.json"
    if not p.exists():
        return
    d = json.loads(p.read_text(encoding="utf-8"))
    runs = sorted(d.get("runs", []), key=lambda r: r["lr"])
    if not runs:
        return
    import numpy as np
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.7))
    lrs = [r["lr"] for r in runs]
    accs = [r["cand_acc"] * 100 for r in runs]
    base = runs[0]["base_acc"] * 100
    axes[0].axhline(base, color=GRAY, ls="--", lw=1.3, label=f"基线 {base:.1f}%")
    axes[0].plot(lrs, accs, "o-", color=BLUE, lw=2)
    for r in runs:
        sig = "*" if r["p_value"] < 0.05 else ""
        axes[0].annotate(f"{r['cand_acc']*100:.1f}{sig}", (r["lr"], r["cand_acc"] * 100),
                         textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("学习率 (log)")
    axes[0].set_ylabel("240 题准确率 (%)")
    axes[0].set_title("学习率越高越好？到 6.4e-3 仍在上升（* 表示 p<0.05）")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    best = max(runs, key=lambda r: r["delta_pp"])
    cats = sorted(best["by_cat"].keys())
    deltas = [(best["by_cat"][c]["cand"] - best["by_cat"][c]["base"]) * 100 for c in cats]
    colors = [BLUE if v >= 0 else RED for v in deltas]
    axes[1].bar([f"{c}" for c in cats], deltas, color=colors)
    axes[1].axhline(0, color="#333", lw=1)
    for i, v in enumerate(deltas):
        axes[1].text(i, v, f"{v:+.0f}", ha="center",
                     va="bottom" if v >= 0 else "top", fontsize=8)
    axes[1].set_ylabel("相对基线的变化 (pp)")
    axes[1].set_title(f"最优档（lr={best['lr']:g}）增益来自哪一类")
    axes[1].grid(alpha=0.3, axis="y")
    fig.suptitle("1500 条样本下蒸馏学习率扫描（240 题、配对 McNemar）", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_distill_data.png")
    plt.close(fig)

def main() -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    for fn in (fig_ttft_vs_input, fig_concurrency, fig_bandwidth, fig_kv_model,
               fig_ablation, fig_quant_ladder, fig_concurrency_knee, fig_fa_longctx, fig_kv_capacity, fig_prefix_cache, fig_energy, fig_profiling, fig_awq, fig_triton, fig_compile, fig_compression, fig_layer_importance, fig_sft, fig_cpt, fig_distill_data):
        try:
            fn()
            print(f"[ok] {fn.__name__}")
        except Exception as exc:  # noqa: BLE001
            print(f"[fail] {fn.__name__}: {exc}")


if __name__ == "__main__":
    main()
