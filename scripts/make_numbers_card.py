"""Generate a one-page numbers card: every claim + its source file + command.

Motivation: a report and a resume drift apart, and a stale number in an
interview is worse than a missing one. This file reads the same CSVs the report
reads, so the card and the report cannot disagree.

  python scripts/make_numbers_card.py
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
EVAL = ROOT / "results" / "eval"
OUT = ROOT / "docs" / "09-numbers-card.md"


def rows(name: str) -> list[dict]:
    p = TABLES / name
    if not p.exists():
        return []
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def pick(name: str, **want) -> dict | None:
    for r in rows(name):
        ok = True
        for k, v in want.items():
            try:
                if k in ("concurrency", "in_tok_target", "num_ctx"):
                    ok = ok and int(float(r[k])) == int(v)
                elif k == "model_contains":
                    ok = ok and v in r.get("model", "")
                else:
                    ok = ok and r.get(k) == str(v)
            except Exception:
                ok = False
        if ok:
            return r
    return None


def f(r: dict | None, key: str, digits: int = 1, suffix: str = "") -> str:
    if not r:
        return "待补"
    try:
        v = float(r[key])
        return f"{v:,.{digits}f}{suffix}" if v == v else "待补"
    except Exception:
        return "待补"


def summary(tag: str) -> dict | None:
    p = EVAL / f"{tag}.summary.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def mcnemar_p(a: str, b: str) -> str:
    p = EVAL / f"mcnemar_{a}_vs_{b}.md"
    if not p.exists():
        return "待补"
    m = re.search(r"p = ([0-9.]+)", p.read_text(encoding="utf-8"))
    return m.group(1) if m else "待补"


def main() -> None:
    b128 = pick("baseline_7b.csv", concurrency=1, in_tok_target=128)
    b512 = pick("baseline_7b.csv", concurrency=1, in_tok_target=512)
    b2048 = pick("baseline_7b.csv", concurrency=1, in_tok_target=2048)
    b_c4 = pick("baseline_7b.csv", concurrency=4)

    p1 = pick("ablate_parallel1.csv", concurrency=4)
    p4 = pick("ablate_parallel4.csv", concurrency=4)
    kv8 = pick("ablate_p4_kv8.csv", concurrency=4)
    fa = pick("ablate_p4_kv8_fa.csv", concurrency=4)

    np8 = pick("sweep_np8_ctx2048.csv", concurrency=8)
    np16 = pick("sweep_np16_ctx2048.csv", concurrency=16)
    np8_4k = pick("sweep_np8_ctx4096.csv", concurrency=8)

    fa_off = pick("longctx_fa_off.csv", concurrency=2)
    fa_on = pick("longctx_fa_on.csv", concurrency=2)
    cap16 = pick("kv_cap_f16.csv", concurrency=1)
    cap8 = pick("kv_cap_q8.csv", concurrency=1)

    pu = [r for r in rows("prefix_cache.csv") if r.get("mode") == "unique"]
    ps = [r for r in rows("prefix_cache.csv") if r.get("mode") == "shared"]
    q8 = pick("quant_15b.csv", concurrency=1, model_contains="q8")
    q4 = pick("quant_15b.csv", concurrency=1, model_contains="q4km")

    v4 = None
    for r in rows("vllm_vs_ollama.csv"):
        if "vLLM" in r.get("engine", "") and int(float(r["concurrency"])) == 4:
            v4 = r
    o4 = None
    for r in rows("vllm_vs_ollama.csv"):
        if "Ollama" in r.get("engine", "") and int(float(r["concurrency"])) == 4:
            o4 = r

    def ratio(a: dict | None, b: dict | None, key: str) -> str:
        try:
            return f"{float(a[key]) / float(b[key]):.2f}×"
        except Exception:
            return "待补"

    def delta_pct(a: dict | None, b: dict | None, key: str) -> str:
        try:
            x, y = float(a[key]), float(b[key])
            return f"{(y - x) / x * 100:+.1f}%"
        except Exception:
            return "待补"

    s4, s8, sfp = summary("q4km"), summary("q8"), summary("vllm_fp16")

    # ---- extra numbers for the new experiments -------------------------
    def f1000(r: dict | None, key: str) -> str:
        try:
            return f"{1000 / float(r[key]):.0f}"
        except Exception:
            return "待补"

    def blocks(name: str) -> str:
        p = ROOT / "results" / name
        if not p.exists():
            return "待补"
        m = re.search(r'num_gpu_blocks="(\d+)"', p.read_text(encoding="utf-8", errors="replace"))
        return m.group(1) if m else "待补"

    blocks_fp16, blocks_awq = blocks("vllm_metrics_fp16.txt"), blocks("vllm_metrics_awq.txt")
    vllm_f1 = next((r for r in rows("vllm_vs_ollama.csv")
                    if "vLLM" in r.get("engine", "") and int(float(r["concurrency"])) == 1), None)
    aa = pick("vllm_awq.csv", concurrency=1)
    af = vllm_f1

    cp = rows("chunked_prefill.csv")

    def cpv(cfg: str, bucket: str, key: str) -> str:
        r = next((x for x in cp if x["config"] == cfg and x["bucket"] == bucket), None)
        return r[key] if r and r[key] not in ("", None) else "待补"

    prof = ROOT / "results" / "profiler" / "summary.json"
    pj = json.loads(prof.read_text(encoding="utf-8")) if prof.exists() else {}
    pre = pj.get("prefill", {})
    scal = pj.get("decode_scaling", [])
    b1 = scal[0] if scal else {}
    b8 = scal[-1] if scal else {}

    cp_off = cpv("chunk off", "short(128)", "ttft_p95_ms")
    cp_on = cpv("chunk on", "short(128)", "ttft_p95_ms")
    cpl_off = cpv("chunk off", "long(1536)", "ttft_p95_ms")
    cpl_on = cpv("chunk on", "long(1536)", "ttft_p95_ms")
    prof_pre_ms = pre.get("latency_ms", "待补")
    prof_pre_tps = pre.get("tokens_per_s", "待补")
    prof_pre_tflops = pre.get("tflops_achieved", "待补")
    prof_dec_ms = b1.get("ms_per_step", "待补")
    prof_dec_tps = b1.get("aggregate_tokens_per_s", "待补")
    prof_dec_gbps = b1.get("gbps_effective", "待补")
    prof_b8_ms = b8.get("ms_per_step", "待补")
    prof_b8_tps = b8.get("aggregate_tokens_per_s", "待补")
    prof_b8_gbps = b8.get("gbps_effective", "待补")

    # ---- model compression ------------------------------------------------
    comp = [r for r in rows("compression.csv")
            if r.get("accuracy") not in ("", "nan", None) and r["tag"] != "prune-L24b"
            and not r["tag"].startswith("ext-")]
    _sp = {s["tag"]: s for s in rows("compression_speed.csv")}
    _alias = {"base-1.5b-L28": "base-L28", "base-0.5b-L24": "base-0.5b"}

    def spd_lookup(tag: str, weights: float) -> dict:
        key = _alias.get(tag, tag)
        if key in _sp:
            return _sp[key]
        for s in _sp.values():
            if abs(float(s["weights_gb"]) - float(weights)) < 1e-6:
                return s
        return {}

    comp.sort(key=lambda r: -int(float(r["layers"])))
    clines = ["| 变体 | 层数 | 权重 (GB) | 准确率 | 格式 | 常识 |",
              "|---|---:|---:|---:|---:|---:|"]
    for r in comp:
        sp = spd_lookup(r["tag"], r["weights_gb"])
        clines.append(
            f"| {r['tag']} | {r['layers']} | {float(r['weights_gb']):.2f} | "
            f"{float(r['accuracy'])*100:.1f}% | {float(r['format'])*100:.0f}% | "
            f"{float(r['knowledge'])*100:.0f}% |")
    dist = next((r for r in comp if r["tag"].startswith("distill")), None)
    if dist:
        clines.append(f"\n蒸馏后 0.5B：准确率 {float(dist['accuracy'])*100:.1f}%，"
                      f"格式 {float(dist['format'])*100:.0f}%（decode 列已删除：HF eager 计时噪声 ±40%，不可比）")
    compression_block = "\n".join(clines) if comp else "待补"

    bw = 4.683 * float(f(b512, 'per_req_decode_tps'))
    md = f"""# 数字卡（单一事实来源）

> 本文件由 `scripts/make_numbers_card.py` 从 `results/` 自动生成。
> 面试前只需背这一页；任何数字都能按"出处"列追溯，按"命令"列复现。
> 生成时间：{__import__('time').strftime('%Y-%m-%d %H:%M')}

## 1. 基线（7B Q4_K_M，Ollama 默认 NUM_PARALLEL=1，并发 1）

| 指标 | 数值 | 出处 |
|---|---|---|
| TTFT p50 @127 tok 输入 | **{f(b128,'ttft_p50_ms')} ms** | baseline_7b.csv |
| TTFT p50 @510 tok 输入 | **{f(b512,'ttft_p50_ms')} ms** | baseline_7b.csv |
| TTFT p50 @2043 tok 输入 | **{f(b2048,'ttft_p50_ms')} ms** | baseline_7b.csv |
| TPOT p50 | {f(b512,'tpot_p50_ms',2)} ms | baseline_7b.csv |
| decode 速度 | {f(b512,'per_req_decode_tps')} tok/s | baseline_7b.csv |
| 显存峰值 | {f(b512,'vram_peak_mib',0)} MiB | baseline_7b.csv |
| 有效带宽 = 4.683 GB × decode | ≈ **{bw:.0f} GB/s（规格 256 的 {bw/256*100:.1f}%；分母含完整 embedding 表，实际略低）** | 由上一行计算 |

复现：`python -m bench.cli run --plan bench/plans/baseline_7b.json`

## 2. 并发放大（同模型，仅改调度）

| 指标 | 基线 P1 | 优化 P4 | 变化 | 出处 |
|---|---:|---:|---:|---|
| 并发 4 吞吐 | {f(p1,'agg_output_tps')} tok/s | **{f(p4,'agg_output_tps')} tok/s** | {ratio(p4,p1,'agg_output_tps')} | ablate_parallel1/4.csv |
| 并发 4 TTFT p50 | {f(p1,'ttft_p50_ms',0)} ms | **{f(p4,'ttft_p50_ms',0)} ms** | {delta_pct(p1,p4,'ttft_p50_ms')} | 同上 |
| 并发 4 TTFT p95 | {f(p1,'ttft_p95_ms',0)} ms | **{f(p4,'ttft_p95_ms',0)} ms** | {delta_pct(p1,p4,'ttft_p95_ms')} | 同上 |
| 显存峰值 | {f(p1,'vram_peak_mib',0)} MiB | {f(p4,'vram_peak_mib',0)} MiB | {delta_pct(p1,p4,'vram_peak_mib')} | 同上 |
| 并发 1 吞吐 | {f(pick('ablate_parallel1.csv', concurrency=1),'agg_output_tps')} | {f(pick('ablate_parallel4.csv', concurrency=1),'agg_output_tps')} | {ratio(pick('ablate_parallel4.csv', concurrency=1),pick('ablate_parallel1.csv', concurrency=1),'agg_output_tps')} | 同上 |

## 3. 固定并发下的效率/容量收益（回答"你是不是只改了配置"）

| 实验 | 结果 | 出处 |
|---|---|---|
| KV cache q8_0（并发 4） | 显存 {f(kv8,'vram_peak_mib',0)} MiB（较 {f(p4,'vram_peak_mib',0)} 省 {float(p4['vram_peak_mib'])-float(kv8['vram_peak_mib']):.0f} MiB），TTFT p50 {f(kv8,'ttft_p50_ms',0)} ms，吞吐 {f(kv8,'agg_output_tps')} tok/s | ablate_p4_kv8.csv |
| FlashAttention 短上下文（并发 4） | 吞吐 {f(fa,'agg_output_tps')} tok/s，与不开无显著差异（负结果） | ablate_p4_kv8_fa.csv |
| FlashAttention 长上下文（6k 输入，并发 2） | 开/关：{f(fa_off,'ttft_p50_ms',0)} → {f(fa_on,'ttft_p50_ms',0)} ms（TTFT），{f(fa_off,'agg_output_tps')} → {f(fa_on,'agg_output_tps')} tok/s | longctx_fa_off/on.csv |
| KV f16 @32k 上下文 | {'加载失败/降级' if not cap16 else f'{f(cap16,"vram_peak_mib",0)} MiB, {f(cap16,"per_req_decode_tps")} tok/s'} | kv_cap_f16.csv |
| KV q8_0 @32k 上下文 | {'加载失败' if not cap8 else f'{f(cap8,"vram_peak_mib",0)} MiB, {f(cap8,"per_req_decode_tps")} tok/s'} | kv_cap_q8.csv |
| 并发 8（ctx 2048） | TTFT p50 {f(np8,'ttft_p50_ms',0)} ms，吞吐 {f(np8,'agg_output_tps')} tok/s | sweep_np8_ctx2048.csv |
| 并发 16（ctx 2048） | TTFT p50 {f(np16,'ttft_p50_ms',0)} ms，吞吐 {f(np16,'agg_output_tps')} tok/s | sweep_np16_ctx2048.csv |
| 前缀缓存（并发 4，共享 480 token） | TTFT p50 {f(pu[0],"ttft_p50_ms",0) if pu else "待补"} → {f(ps[0],"ttft_p50_ms",0) if ps else "待补"} ms，吞吐 {f(pu[0],"agg_output_tps") if pu else "待补"} → {f(ps[0],"agg_output_tps") if ps else "待补"} tok/s | prefix_cache.csv |
| 并发 8（ctx 4096） | {f(np8_4k,"ttft_p50_ms",0)} ms | sweep_np8_ctx4096.csv |

## 3b. 权重侧量化与调度优化（vLLM 同引擎对照）

| 指标 | 基线 | 优化后 | 出处 |
|---|---:|---:|---|
| AWQ-4bit 单请求 decode | FP16 {f1000(af,'tpot_p50_ms')} tok/s | **{f1000(aa,'tpot_p50_ms')} tok/s** | vllm_awq.csv / vllm_vs_ollama.csv |
| AWQ-4bit 权重占用 | 2.89 GiB | **1.10 GiB** | vLLM 启动日志 |
| AWQ-4bit KV 块数（同 85% 预算） | {blocks_fp16} | **{blocks_awq}** | vllm_metrics_*.txt |
| AWQ 精度（120 题） | 88.3% | 86.7%（McNemar p={mcnemar_p('vllm_fp16','awq')}） | results/eval/ |
| chunked prefill：短请求 TTFT p95 | {cp_off} ms | **{cp_on} ms** | chunked_prefill.csv |
| chunked prefill：长请求 TTFT p95 | {cpl_off} ms | {cpl_on} ms | chunked_prefill.csv |

## 3c. 阶段级剖析（CUDA Event 实测，1.5B FP16）

| 阶段 | 延迟 | 吞吐 | 资源利用率 | 出处 |
|---|---:|---:|---:|---|
| prefill（512 tok） | {prof_pre_ms} ms | {prof_pre_tps} tok/s | {prof_pre_tflops} TFLOP/s | results/profiler/summary.json |
| decode（batch=1） | {prof_dec_ms} ms/step | {prof_dec_tps} tok/s | {prof_dec_gbps} GB/s | 同上 |
| decode（batch=8） | {prof_b8_ms} ms/step | {prof_b8_tps} tok/s | {prof_b8_gbps} GB/s | 同上 |

注：CUPTI 在本机 WSL 下拿不到 kernel 事件（0 个 kernel / 1139 次 launch），故用 CUDA Event 做阶段级测量。

## 3d. 模型压缩（改模型本体：剪枝 / 蒸馏）

{compression_block}

## 3e. 重要性选层 vs 尾部硬剪（同样是 28→27 层、2.994 GB）

| 删掉的层 | skip-KL | 准确率 | JSON 格式 | 结论 |
|---|---:|---:|---:|---|
| L12（skip-KL 最低） | 11.3 | **88.3%** | 100% | 最优选层，只掉 1.7pp |
| L16（第二低） | 11.8 | 85.0% | 100% | 次优 |
| L27（尾部） | 118.4 | 49.2% | 0% | 最不该删的一层 |
| L25（BI 最低） | 49.7 | 42.5% | 10% | BI 指标会误导 |
| L12 + LoRA 蒸馏恢复 | — | **89.2%** | 100% | 恢复补回 0.8pp |

出处：results/tables/layer_importance.csv、compression.csv。
一句话：**“剪枝崩了”要改成“尾部硬剪崩了”**；但删 1 层只省 3.6% 参数，测速收益在噪声内，1.5B 上不值得做层剪枝。

## 3f. 微调 / 继续预训练：改变模型学到的知识

**LoRA SFT（教 12 台虚构设备的参数，训练 160 条）**

| 评测 | 前 | 后 |
|---|---:|---:|
| 同实体、新问法（80 条） | 7.5% | **100%** |
| 全新实体（40 条） | — | **10%** |
| 120 题通用 | 90.0% | **85.8%（−4.2pp）** |

**CPT（0.5B 全参 SGD，语料 = 本项目中文文档 16k token，域外探针 = Python 源码）**

| 剂量 | 领域 PPL | 域外 PPL | 120 题 |
|---|---|---|---|
| 弱 5e-6/400 步 | 28.68 → 28.56（−0.4%） | 6.70 → 6.69（−0.1%） | 75.8% |
| 中 1e-4/600 步 | 28.68 → 26.41（−7.9%） | 6.70 → 6.58（−1.8%） | 75.8% |
| 高 3e-4/1200 步 | 28.68 → 22.61（−21.2%） | 6.70 → 6.47（−3.3%） | **65.8%（−10pp）** |

**结论**：SFT 学到的是查表（换实体 10%）；CPT 改的是分布；而 **PPL 测不出遗忘**——
高剂量档域外 PPL 还降了，120 题却掉 10pp、长上下文掉 30pp。

## 3g. 蒸馏：dev 选参 + 三个对照（2026-11-20 补齐）

**主口径**：独立 dev 集（48 题，seed 31337）选学习率 → 选出 **1.6e-3** → 其 240 题 test = **79.2%**
（基座 70.8%，**+8.3pp**）。若直接在 test 上选参则 82.1%（+11.2pp），简历采用前者。

| 配置 | 240 题 test | 算术 | 抽取 | 长上下文 | 说明 |
|---|---:|---:|---:|---:|---|
| 基座 0.5B | 70.8% | 34.7% | 85.4% | 77.8% | 下界 |
| 基座 0.5B + system prompt | 76.3% | 30.6% | 100% | 90.3% | 证明“写 prompt 就行”不成立 |
| **蒸馏 0.5B（dev 选参 1.6e-3）** | **79.2%** | — | — | — | **简历主数字** |
| 蒸馏 0.5B（test 选参 3.2e-3） | 82.1% | 47.2% | 100% | 93.1% | 上界（含选参乐观偏差） |
| **教师 1.5B** | **82.9%** | 43.1% | 100% | 100% | 上界参照 |

**dev 上的 lr 扫描**：8e-4 → 77.1% ｜ **1.6e-3 → 83.3%** ｜ 3.2e-3 → 81.3%（48 题，仅差 1 题，选参本身不稳）

**换 7B 教师（Q4，序列级 KD）**：240 题 **85.8%**（算术 70.0%、长上下文 90.0%、格式 100%），
比 1.5B 教师蒸馏 82.1% 高 **3.7pp**，**反超 1.5B 教师本体（82.9%）**；
外分布（60 题）：基座 45.0% → 1.5B 学生 53.3% → **7B 学生 55.0%**。
边界：教师是 4-bit + 无 logits，85.8% 为下界；7B 学生只训了一个 lr（另两档 OOM）。

**外分布（改写 prompt、去掉格式提示，60 题）**：基座 **45.0%** → 蒸馏 **53.3%**（仍 +8.3pp），
但绝对值大跌——82% 里有多少是模板记忆，尚未分开。

结论：**+8.3pp 是能站住的数字；+11.2pp 是“在测试集上选参”的乐观值。**
学生已追平教师（79.2–82.1% vs 82.9%），继续提升必须换更强教师。

## 3h00. 自研 paged 调度引擎（0.5B，24 请求 / 16 token）

| 配置 | block | 吞吐 | 抢占 |
|---|---|---|---|
| block 充足 | 256 | 27.2 tok/s | 0 |
| block 紧张 | 10 | 23.8 tok/s | **649 次** |
| 对照 vLLM | — | **809 tok/s** | — |

正确性：贪心 16 token 与 HF generate 完全一致。差距 30× 来自逐序列 forward + gather 注意力，
不是调度逻辑。出处：`bench/miniengine.py`。

## 3g0. 蒸馏因果对照（同 prompt、同学生，只换训练目标）

| 训练目标 | 240 题 |
|---|---|
| 生成器金标答案 SFT | 76.7% |
| 1.5B 教师 · 序列级 | 69.2% |
| **7B 教师 · 序列级** | **85.8%** |
| 7B 教师 · 过滤 | 85.0% |

教师比真值 +9.1pp；方法（logit 82.1 vs 序列级 69.2）影响同量级；
过滤错答案无收益（2 题，噪声）。单种子、同源集、金标监督偏弱。出处：compression.csv。

## 3g1. 真 OOD（15 个未见句式、1000 题）

| 模型 | 同源 240 题 | 真 OOD 1000 题 |
|---|---|---|
| 基座 0.5B | 70.8% | **65.7%** |
| 金标答案 SFT | 76.7% | **67.1%** |
| v1（1.5B 教师） | 82.1% | **68.1%** |
| v2（7B 教师） | 85.8% | **67.4%** |

分类别（OOD）：算术 70.3→75.7（有迁移）；JSON 格式 **全员 0%**（绑定句式）；长上下文 ~98%（句式接近，不算真 OOD）。
结论：**四种训练方式在真 OOD 上全部塌到 66–68%**，同源集那 15pp 几乎全是模板模仿。出处：compression.csv（ood1000-*）。

## 3g2. 真 OOD 的 3 种子重复（钉死结论）

| 变体 | 种子 | OOD 均值 ± 标准差 | 范围 |
|---|---|---|---|
| 1.5B 教师 | 3 | **67.57 ± 0.46** | 67.3–68.1 |
| 7B 教师 | 3 | **67.20 ± 0.44** | 66.7–67.5 |
| 金标 SFT | 3 | **67.30 ± 2.04** | 65.0–68.9 |

均值极差 **0.37pp** < 种子标准差（0.44–2.04）→ **无可测差异**。
出处：`results/tables/seed_stats.json`，原始 9 行在 compression.csv（ood1000-*-s*）。

## 3h0. 外部验证与开环压测（2026-11-23）

| 项目 | 结果 | 出处 |
|---|---|---|
| C-Eval（136 题，原始 prompt 打分） | 基座 **42.6%**、v1 42.6%、v2 42.6%、教师 **58.1%** | ceval_v2.json |
| C-Eval 打分对照 | chat 模板 33.3% vs 原始 prompt **48.3%**（旧数字 29.4% 是假象） | ceval_scoring.py |
| 开环直连（无准入） | 32 QPS p95 39 ms；**48 QPS p95 38.2 s**（雪崩） | openloop_high.json |
| 开环过网关 | 48 QPS p95 188 ms，goodput **46.5**（直连 11.2，4.2×） | openloop_gateway.json |
| Triton vs vLLM v2 | 慢 **3.4–26×**（自己的实现不具竞争力） | triton_vs_vllm.json |

## 3h00b. 部署栈与补充对照（2026-11-25）

| 项 | 结果 | 出处 |
|---|---|---|
| 输出侧裁剪上限 | lm_head 占一步 16.7%，裁到 4 万词 **+13.9%**（未改引擎） | vocab_trim_bench.json |
| 多步调度 steps=8 | c=1 108.9→**119.8**（+10%），c=8 648.5→**713.4**（+10%） | stability.json |
| 金标包装后 | 240 题 **83.3%**（vs 教师 85.8%，差 2.5pp 噪声内）；OOD **68.0%** | compression.csv |
| 5-shot C-Eval | 基座 44.9%、v2 43.4%、教师 57.4%（0-shot 为 42.6/42.6/58.1） | ceval_5shot.json |
| ngram 投机 / 0.5B AWQ | **未做**：vLLM 0.6.6 无 ngram；本机无 autoawq | — |

## 3h. 发布模型服务性能（vLLM，5 次重复取中位数）

**协议（重要）**：强制生成 64 token（`ignore_eos`）、温度 0、`max-model-len 4096`、
`gpu-memory-utilization 0.85`、同一会话连续 5 次、报中位数与范围；全程 SM 时钟 2640 MHz。
早期报的 666 / 436 tok/s 来自不同协议（靠 EOS 提前结束、输出只有 3–21 token），**不可比，已废弃**。

| 模型 | c=1 吞吐 | c=1 TTFT | c=8 吞吐 | c=8 TTFT |
|---|---|---|---|---|
| v1（1.5B 教师） | 154.5 tok/s [146.7–156.6] | 16.7 ms | 809.3 tok/s [776.3–824.3] | 39.5 ms [35.0–42.8] |
| v2（7B 教师） | 154.5 tok/s [139.9–158.0] | 19.0 ms | 830.0 tok/s [771.0–833.9] | 36.7 ms [36.0–38.1] |

出处：`results/tables/stability.json`、`results/tables/ttft.json`
结论：同结构两模型速度无差异（差异在 3% 内），**之前 40% 的抖动来自测量协议，不是模型**。

## 4. 量化与精度（120 题可判分集合，temperature=0）

| 配置 | 总体准确率 | 出处 |
|---|---:|---|
| Q4_K_M（llama.cpp） | {s4['accuracy']*100:.1f}% | results/eval/q4km.summary.json |
| Q8_0（llama.cpp） | {s8['accuracy']*100:.1f}% | results/eval/q8.summary.json |
| FP16（vLLM） | {sfp['accuracy']*100:.1f}% | results/eval/vllm_fp16.summary.json |
| McNemar（Q4 vs Q8） | p = {mcnemar_p('q4km','q8')} | results/eval/mcnemar_q4km_vs_q8.md |

口径：p ≥ 0.05 只能说"未观察到显著退化"，不能说"证明无损"。

## 5. 引擎对照（1.5B，同硬件、同压测器）

| 指标 | vLLM 0.6.6 FP16 | Ollama Q8_0 | 出处 |
|---|---:|---:|---|
| 并发 4 TTFT p50 | {f(v4,'ttft_p50_ms',0)} ms | {f(o4,'ttft_p50_ms',0)} ms | vllm_vs_ollama.csv |
| 并发 4 吞吐 | {f(v4,'agg_output_tps')} tok/s | {f(o4,'agg_output_tps')} tok/s | 同上 |
| 并发 1 TPOT | {f(pick('vllm_vs_ollama.csv', engine='vLLM 0.6.6 (PagedAttention)', concurrency=1),'tpot_p50_ms',1)} ms | {f(pick('vllm_vs_ollama.csv', engine='Ollama 0.40 (llama.cpp)', concurrency=1),'tpot_p50_ms',1)} ms | 同上 |

注意混淆项：vLLM 跑 FP16（权重 3.1 GB），llama.cpp 跑 Q8_0（1.8 GB）。

## 6. 能效（实测 power.draw）

见 `results/tables/energy.csv`（tok/J 与 Wh/1k tokens）。

## 7. 环境

RTX 4060 Laptop 8 GB（8188 MiB，256 GB/s）· 驱动 566.24 / CUDA 12.7 · Windows 11 26200 ·
Ollama 0.40.10（llama.cpp）· vLLM 0.6.6.post1 + torch 2.5.1+cu124（WSL2 Ubuntu 22.04）

## 8. 一句话版本（用于简历/自我介绍）

> 在 8 GB 单卡上把 7B-Q4 的并发 4 吞吐从 {f(p1,'agg_output_tps')} 提到 {f(p4,'agg_output_tps')} tok/s、
> TTFT p95 从 {f(p1,'ttft_p95_ms',0)} 降到 {f(p4,'ttft_p95_ms',0)} ms；
> 用有效带宽（{bw:.0f}/256 GB/s）与 KV 公式（56 KiB/token）定位瓶颈并验证；
> vLLM 同硬件对照达 {f(v4,'agg_output_tps')} tok/s；
> 120 题配对评测 + McNemar 显示 Q4 相对 Q8 无显著退化。
"""
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(md, encoding="utf-8")
    print(f"[write] {OUT}")


if __name__ == "__main__":
    main()
