# 8G 推理栈 · 单卡 8 GB 上的 LLM 推理服务：基线、瓶颈与可复现优化

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![CI](https://github.com/kyz060521/8g-inference-stack/actions/workflows/ci.yml/badge.svg)](https://github.com/kyz060521/8g-inference-stack/actions/workflows/ci.yml)
[![GitHub stars](https://img.shields.io/github/stars/kyz060521/8g-inference-stack?style=social)](https://github.com/kyz060521/8g-inference-stack)

在 RTX 4060 Laptop（8 GB）上把 Qwen2.5 跑起来、量化到 4-bit、调并发与 KV cache，
用配对评测证明精度不掉点。**所有数字都标注来源，代码与报告可复现。**

- 仓库：https://github.com/kyz060521/8g-inference-stack
- 模型权重（不含在本仓库）：https://modelscope.cn/models/kyz210506/qwen25-0.5b-distill-v1

```bash
git clone git@github.com:kyz060521/8g-inference-stack.git
cd 8g-inference-stack && pip install -r requirements.txt
```

---

## 交付物

**`release/qwen25-0.5b-distill-v1`** —— 一个可直接部署的模型包（0.94 GB）：

- 权重 + tokenizer
- 模型卡（方法 / 指标 / 限制）
- 一条 `vllm serve` 命令
- 实测数字：240 题 **82.1%**（基座 70.8%，p<0.001）；8 并发 **809 tok/s**（强制 64 token，5 次中位数）

其余内容是支撑它的证据链（34 页报告、50 份结果表、21 份逐题数据）。

---

## 项目概述

> 一个可复现、可回归的推理部署案例：在 RTX 4060 Laptop（8 GB）上，用 Ollama/llama.cpp 与
> vLLM 双引擎测量 Qwen2.5 的 TTFT / TPOT / 吞吐 / 显存，定位瓶颈，做可复现优化，
> 并用 120 题配对评测证明精度不掉点。

所有数字标注来源：`实测`（本机）、`仿真`、`待补`（需 Linux + 多卡复跑）。
不写估计值，不用"约"掩盖未测量的结果。

---

## 结果速览（实测，7B Q4_K_M，OLLAMA_NUM_PARALLEL=1 默认配置）

| 输入 token | 并发 | TTFT p50 | TPOT p50 | 聚合吞吐 | 显存峰值 |
|---:|---:|---:|---:|---:|---:|
| 127 | 1 | **90 ms** | 19.1 ms | 50.7 tok/s | 4.6 GB |
| 510 | 1 | **244 ms** | 19.3 ms | 47.2 tok/s | 4.6 GB |
| 2043 | 1 | **869 ms** | 19.7 ms | 37.9 tok/s | 4.6 GB |
| 510 | 2 | 2,861 ms | 19.2 ms | 48.1 tok/s | 4.6 GB |
| 510 | 4 | **8,206 ms** | 19.3 ms | 47.9 tok/s | 4.6 GB |

**一句话结论**：并发从 1 提到 4，吞吐几乎不变（47 → 48 tok/s），TTFT 却涨了 33 倍。
说明请求在**排队**而不是在**并行**——单槽位串行是这台机器上最贵的瓶颈，
优化靶点因此不是 decode（已贴带宽墙），而是并发与显存腾挪。

### 优化前后（实测，同一份数据源）

| 配置 | 并发 1 吞吐 | 并发 4 TTFT p50 / p95 | 并发 4 吞吐 | 显存 |
|---|---:|---:|---:|---:|
| 基线 `NUM_PARALLEL=1` | 50.5 tok/s | 8,311 / 8,462 ms | 47.1 tok/s | 4,655 MiB |
| `NUM_PARALLEL=4` | 51.0 tok/s | **623 / 897 ms** | **131.8 tok/s** | 5,331 MiB |
| ＋KV cache `q8_0` | 50.5 tok/s | **464 / 873 ms** | 130.6 tok/s | **4,911 MiB** |
| ＋FlashAttention | 50.6 tok/s | 464 / 883 ms | 130.3 tok/s | 4,911 MiB |

- 吞吐 **×2.8**，TTFT p95 **↓ 9.4×**，代价是每个槽位各占一份 KV（+676 MiB）；
- KV 量化把这部分显存赚回来 420 MiB，顺便再降 TTFT；
- FlashAttention 在 512 token 输入上**无收益**（见下），在 6k 输入上 **+53% 吞吐**。

### 并发拐点：实用上限在 8，不在 16

| 槽位 | 吞吐 tok/s | TPOT p50 | TTFT p50 |
|---:|---:|---:|---:|
| 4 | 131.8 | 19.3 ms | 623 ms |
| 8 | **164.8** | 43.4 ms | 549 ms |
| 16 | 180.8 | 77.4 ms | 629 ms |

4→8：吞吐 ×1.25，延迟 ×2.25；8→16：吞吐只再 ×1.10，延迟又 ×1.78。
**并发翻倍买到的吞吐越来越贵**，这张卡的实用上限在 8 附近——这条曲线就是线上设 `max_concurrency` 的依据。

### 固定并发下的真实收益（回应"你是不是只改了配置"）

| 优化 | 并发不变时的效果 | 为什么算优化而不是调参 |
|---|---|---|
| 前缀缓存（共享 480 token system prompt） | TTFT p50 **523 → 129 ms（−75%）**，吞吐 +14% | KV 命中，只 prefill 末尾几十个 token |
| KV q8_0 @ 32k 上下文 | 显存 −682 MiB，decode **24.1 → 36.8 tok/s（+53%）** | 长上下文时 attention 已是瓶颈，KV 字节减半直接提速 |
| FlashAttention @ 6k 输入 | TTFT **−40%**，吞吐 **+53%** | 同一开关在 512 token 输入下毫无效果——**区间选错结论就错** |

### 精度：不只是报个准确率

| 配置 | 准确率 | 说明 |
|---|---:|---|
| Q4_K_M | 90.0% | 基准 |
| Q8_0 | 89.2% | 配对 McNemar **p = 1.00**（仅 1 题不一致） |
| vLLM FP16 | 88.3% | 不同引擎，仅供参考 |

口径：p ≥ 0.05 只能说"未观察到显著退化"，不能说"证明无损"——报告里就是这么写的。

### 能效（实测 power.draw）

`tok/J` 最高的是 vLLM FP16 并发 4（3.10 tok/J，0.09 Wh/1000 tokens）；
7B 基线并发 4 只有 0.50 tok/J。并发把能效提高了 2.4 倍——更快也更省电。

### 与 vLLM 的真机对照（同硬件、同压测器、1.5B）

| 引擎 | 量化 | 并发 4 TTFT p50 | 并发 4 吞吐 |
|---|---|---:|---:|
| vLLM 0.6.6（PagedAttention + 连续批处理） | FP16 | **170 ms** | **219 tok/s** |
| Ollama 0.40（llama.cpp，单槽位） | Q8_0 | 2,989 ms | 114 tok/s |

FP16 权重比 Q8_0 大一倍还能快 1.9 倍——差距来自调度机制，不是硬件。

### 权重侧量化：同一引擎下 FP16 vs AWQ-4bit

| 指标 | FP16 | AWQ-4bit | 变化 |
|---|---:|---:|---|
| 单请求 decode | 70 tok/s | **141 tok/s** | ×2.0 |
| 权重占用 | 2.89 GiB | **1.10 GiB** | −62% |
| KV 块数（同 85% 显存预算） | 8,121 | **12,537** | +54% |
| 120 题准确率 | 88.3% | 86.7% | −1.7pp，McNemar **p=0.62**（不显著） |

### chunked prefill：长短混合负载下砍掉短请求的尾延迟

并发 6，2/3 短请求 + 1/3 长请求：短请求 TTFT p95 **282.6 → 140.2 ms（−50%）**，
长请求 TTFT p95 304 → 262 ms。不开时一个长 prefill 会堵住整批 decode。

### 阶段级剖析：把“算力受限/带宽受限”从推断变测量

| 阶段 | 延迟 | 吞吐 | 资源 |
|---|---:|---:|---:|
| prefill（512 tok） | 62.8 ms | 8,148 tok/s | **25.2 TFLOP/s**（算力受限） |
| decode（batch=1） | 25.9 ms/step | 38.6 tok/s | **119 GB/s**（eager 只用一半带宽） |
| decode（batch=8） | 26.4 ms/step | **302.8 tok/s** | 每步耗时几乎不变 → 批处理近乎免费 |

CUPTI 在本机 WSL 下拿不到 kernel 事件（0 kernel / 1139 次 launch），
所以用 CUDA Event 做阶段级测量；这个限制写进了报告，没有拿 CPU 数字冒充 kernel 时间。

### 加分项：算子、编译器栈、服务化实跑

| 项 | 结果 |
|---|---|
| **手写 Triton 分页注意力** | flash-decoding 两段式（block table gather + 在线 softmax + 分片合并），数值误差 ≤1e-4；1k/4k/16k 上下文比 PyTorch 参考快 **6.4× / 6.7× / 7.7×** |
| **torch.compile（TorchInductor + CUDA graphs）** | decode **30.6 → 72.4 tok/s**，有效带宽 **95 → 224 GB/s**，把 eager 相对 llama.cpp 的缺口基本补平；prefill 仅 +10%（本来就算力受限） |
| **服务化实跑** | 网关 + Prometheus（2 s 抓取，target up）+ Grafana（看板已 provisioned）；三阶段压测 20 突发 → **8 接受 / 12 个 429**；压测还抓出“流式响应提前释放并发许可”的 bug 并修复 |
| **开源贡献** | vLLM docs 补丁已生成（WSL2 `Too large swap space`），见 `patches/`，待本人账号推送 |

## 模型压缩：剪枝与蒸馏（唯一改动模型本体的实验）

前面所有实验都不改模型结构/权重；这一组改。

### 结构化剪枝：直接删尾部层，不做恢复训练

| 变体 | 层数 | 权重 | 准确率 | JSON 格式 | 常识选择 | decode |
|---|---:|---:|---:|---:|---:|---:|
| 1.5B 基线 | 28 | 3.09 GB | **90.0%** | 100% | 95% | 33.8 tok/s |
| 删 1 层 | 27 | 2.99 GB | 49.2% | **0%** | 95% | 35.4 tok/s |
| 删 2 层 | 26 | 2.90 GB | 15.8% | 0% | 95% | 30.1 tok/s |
| 删 4 层 | 24 | 2.71 GB | 40.0% | 0% | 95% | 37.9 tok/s |
| 删 8 层 | 20 | 2.34 GB | 6.7% | 0% | 40% | 57.8 tok/s |
| 删 12 层 | 16 | 1.96 GB | 3.3% | 0% | 20% | **68.2 tok/s** |
| 0.5B（正常训练，24 层） | 24 | 0.99 GB | **75.8%** | 100% | 75% | 46.3 tok/s |

三个结论：

1. **只删一层就崩**：28→27 层，格式遵循 100% → 0%，模型开始复读；
2. **不同能力对深度敏感度差一个数量级**：常识选择题到删 4 层都还是 95%，格式和算术立刻归零；
3. **24 层不是 24 层**：正常训练的 0.5B（24 层）拿 75.8%，被硬删到 24 层的 1.36B 只剩 40%——**剪枝的收益来自“剪 + 恢复训练”，不是剪本身**。

### 关键修正：不是“剪枝崩了”，是“尾部硬剪崩了”

给 28 层逐层打分（BI / skip-dloss / skip-KL，校准集 4×256 token，forward hook 直接跳过该层）：

| 删掉的层 | BI | skip-KL | 准确率 | JSON 格式 |
|---|---:|---:|---:|---:|
| L12（skip-KL 最低） | 0.060 | 11.3 | **88.3%** | 100% |
| L16（第二低） | 0.048 | 11.8 | 85.0% | 100% |
| L27（尾部） | 0.578 | **118.4** | 49.2% | 0% |
| L25（BI 最低） | 0.026 | 49.7 | 42.5% | 10% |

- **尾部 L27 是全模型最不该删的一层**（skip-KL 是中层的 10 倍），你原来的“砍尾部”恰好选了最差的那个；
- **BI 会误导**：它把 L25 排成最冗余，删了却只剩 42.5%——隐状态变化小 ≠ 输出分布不变；
- 同样 28→27 层、同样 2.994 GB，**选层决定 40 个点**（49.2% → 88.3%）；
- 加上 LoRA(r=8) + 蒸馏恢复 300 步：**88.3% → 89.2%**，与原模型差 0.8pp（在噪声内）。

但也要说清代价：删 1 层只省 **3.6%** 参数，干净测速下 27 层变体都在 39–44 tok/s，与 28 层的 40.1 tok/s 无法区分——**在 1.5B + 8G 上，层剪枝的性价比不成立**，真正的收益还是在量化与调度。

### 蒸馏：1.5B 教师 → 0.5B 学生

两段式：教师先对 300 条同分布合成样本做贪心生成并缓存 top-64 logits，学生用
`(1-α)·CE + α·T²·KL` 训练（T=2，α=0.7，fp32 训练 + 无动量 SGD，2 epoch，单卡约 5 分钟）。
数据与评测集同分布但不同种子（seed=424242），不构成泄漏。

| 模型 | 层数 | 权重 | 准确率 | 格式 | decode |
|---|---:|---:|---:|---:|---:|
| 0.5B 基线 | 24 | 0.99 GB | 75.8% | 100% | 40.6 tok/s |
| 蒸馏后 | 24 | 0.99 GB | **78.3%** | 100% | 46.8 tok/s |

**+2.5pp 落在 n=120 的噪声区间（95% CI ≈ ±5pp）内，不能宣称“蒸馏有效”**；
能宣称的是：流水线打通、可复现、损失从 24.2 降到 21.7。要真正跨代需要 10⁴ 量级样本。

> 踩坑记录（都写进了报告）：
> ① 第一版用 fp16 训练，第 25 步 loss 变 NaN（fp16 主权重溢出）→ 改 fp32 训练、保存转 fp16；
> ② fp32 + AdamW 的优化器状态要 4 GB，8 GB 卡在 backward 直接 `CUDA error` → 改无动量 SGD。

## 微调与继续预训练：让模型“学到”什么

前面所有手段都没给模型加新知识。这一组做两件真改知识的事，并回答“学会了”到底指什么。

### LoRA SFT：教一组虚构设备参数

12 台虚构设备 × 5 个属性；训练用前 8 台 × 4 种问法（160 条），测试按**实体**和**问法**双重切分：

| 评测 | SFT 前 | SFT 后 |
|---|---:|---:|
| 同实体、没见过的新问法（80 条） | 7.5% | **100%** |
| 训练中从未出现的 4 台设备（40 条） | — | **10%** |
| 120 题通用评测 | 90.0% | **85.8%**（遗忘 −4.2pp） |

结论：**SFT 建的是查表，不是规则**。同实体换问法 100%，换实体 10%（≈乱猜）。
说“微调让模型学会了新知识”会被一句“换个型号还会吗”问倒；正确说法是
“能可靠记住给定事实，不具备外推能力”。代价是 4.2pp 灾难性遗忘。

### 继续预训练：改变分布，不注入事实

语料是本项目自己的中文技术文档（512 token 块，9:1 划分），域外探针用项目 Python 源码。
0.5B 全参数、无动量 SGD，三档剂量：

| 剂量 | 领域 PPL | 域外 PPL | 120 题 |
|---|---|---|---|
| 弱（5e-6, 400 步） | 28.68 → 28.56（−0.4%） | 6.70 → 6.69（−0.1%） | 75.8% |
| 中（1e-4, 600 步） | 28.68 → 26.41（−7.9%） | 6.70 → 6.58（−1.8%） | 75.8% |
| 高（3e-4, 1200 步） | 28.68 → 22.61（**−21.2%**） | 6.70 → 6.47（−3.3%） | **65.8%（−10pp）** |

**最重要的发现是反直觉的**：三档剂量下域外 PPL 全都在降，高剂量档 120 题却掉了 10pp
（长上下文 83% → 53%）。也就是说——

> **PPL 测不出遗忘，任务准确率才能。**

这条结论比“CPT 会遗忘”更有用：如果只盯 loss/PPL，你会以为一切正常。

## 模型转换链路：PyTorch → ONNX → INT8（含一次完整的坏结果追查）

导出用 `optimum-cli export onnx --task text-generation-with-past`（含 KV 缓存），
再 `quantize_dynamic(QInt8)`，用 ONNX Runtime CPU 跑。

| 形态 | 体积 | TTFT | decode | 60 题准确率 |
|---|---:|---:|---:|---:|
| PyTorch FP16（GPU） | 0.99 GB | — | 46.8 tok/s | 71.7% |
| ONNX FP32（CPU） | 2.54 GB | 34.7 ms | 16.1 tok/s | **73.3%** |
| ONNX INT8（CPU） | 0.65 GB | 16.1 ms | 43.5 tok/s | **11.7%** |

**INT8 直接崩了 60 个点**，而且输出仍然通顺（能写 JSON、能说人话，就是答错）。追查了六个假设：

| 变体 | 体积 | 准确率 |
|---|---:|---:|
| FP32 不量化 | 2.54 GB | 73.3% |
| 默认 per-tensor | 0.65 GB | 11.7% |
| per-channel | 0.65 GB | 10.0% |
| per-channel + 排除 lm_head | 1.06 GB | 10.0% |
| 只量 MLP（排除 attention） | 0.78 GB | 10.0% |
| 排除 embedding Gather | 1.06 GB | 8.3% |

**全部无效** → 问题不在“量化哪个权重”，而在**动态量化会在运行时量化激活**。
LLM 的激活有极端离群通道（LLM.int8() 的核心发现），per-tensor int8 会把信号抹平。
所以“排除某个矩阵”根本不对症。

工程结论：需要 int8 就用 **AWQ/GPTQ 这类 weight-only**（激活保持 FP16）——本项目里 vLLM+AWQ
实测 86.7% vs FP16 88.3%（无统计差异）、decode 70→141 tok/s。**不要**对 LLM 默认开 `quantize_dynamic`。

## 能力恢复：replay + 缩小可训练范围

三条链路都留了伤，统一用 replay（混入通用数据，**不与评测集同分布**）去修：

| 链路 | 损伤 | 手段 | 恢复到 | 恢复率 |
|---|---|---|---|---:|
| 剪枝（删 L12） | −1.7pp | LoRA + 蒸馏 300 步 | −0.8pp（噪声内） | ~53% |
| SFT（160 条事实） | −4.2pp 通用 | replay + r16→r8 + lr 2e-4→1e-4 | **−1.7pp**，事实 95% | **60%** |
| CPT（1200 步领域） | −10pp / 长上下文 −30pp | replay 39% | −1.6pp / −3.3pp | **84% / 89%** |

**三个负结果比正结果更有信息量：**

1. **replay 比例不是旋钮**：1:1 → 2:1，通用能力一点没涨（86.7% → 86.7%）。
2. **4 epoch 的“90.0%”是假象**：事实召回只有 20%，那不是恢复，是根本没学会。
3. **多 adapter 不是精度方案，是隔离方案**：5 个 r=8 adapter + 关键词路由，
   事实召回反而更低（120 题口径 61.7% vs 单 adapter 65.8%），
   但无关键词命中时直接走基座，通用流量完全不受影响；代价是误路由时更脆（75.8% vs 基座 91.7%）。

**真正起作用的只有 rank 16→8 + lr 2e-4→1e-4**：遗忘从 −4.2pp 压到 −1.7pp，事实只掉 5 个点。

一句话：**replay 买得回分布（CPT），买不回容量（SFT）；容量要靠缩小可训练范围来省。**

支持这些结论的计算：

支持这些结论的计算：

```
有效带宽 = 4.683 GB(权重) × 51.7 tok/s = 242 GB/s  ≈  256 GB/s 规格的 94.5%
KV/token = 2 × 28层 × 4 KV头 × 128维 × 2B = 56 KiB   → 32k 上下文 = 1.79 GB
```

KV 公式已用实测校验：`num_ctx` 2048→4096 时显存 +114 MiB，公式预测 +112 MiB。

---

## 目录结构

```
bench/            压测器（闭环并发、逐 chunk 时间戳、nvidia-smi 5Hz 采样）
  cli.py          env / kv / models / run 四个子命令
  serverctl.py    隔离的 Ollama 实例（每个实验档位一个端口与模型仓库）
  runner.py       单格测量与聚合
  regress.py      CI 回归门禁（吞吐/尾延迟/显存/精度）
  plans/          实验矩阵（基线、消融、上下文扫描、vLLM）
eval/             120 题可判分中文评测集 + 判分器 + 配对比较
serve/            OpenAI 兼容网关（流式、并发准入、背压、Prometheus 指标）
deploy/           docker-compose + Prometheus 告警 + Grafana 看板 + K8s 清单
sim/              连续批处理 / 分页 KV 的离散事件仿真（vLLM 机制的可执行模型）
gguf/             GGUF 文件解析（架构、张量表、量化类型）
report/           从 CSV 自动生成 DOCX 报告与全部图表
docs/             协议、JD 对齐、答辩 Q&A
results/          原始 jsonl + 聚合 csv + 图表 + 评测结果
```

## 快速开始

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt

python -m bench.cli env                       # 环境快照
python -m bench.cli kv                        # KV 显存预算表
python -m bench.cli models                    # 本地 GGUF -> 独立模型仓库
python -m bench.cli run --plan bench/plans/baseline_7b.json
python -m bench.cli run --plan bench/plans/ablate_parallel4.json
python -m eval.build_dataset
python -m eval.run_eval --tag q4km --model qwen25-15b-q4km
python -m report.figures && python -m report.build_report
```

vLLM 侧（WSL2 Ubuntu 22.04 + CUDA 12.4）：

```bash
wsl -d vllm -- bash scripts/vllm_serve.sh            # 起服务
python -m bench.backends.vllm_runner --plan bench/plans/vllm_15b.json
```

## 实验设计

| 实验 | 变量 | 固定项 | 回答的问题 |
|---|---|---|---|
| 基线 | 输入 128/512/2048 × 并发 1/2/4 | 7B Q4_K_M、ctx 4096 | 现状有多快、瓶颈在哪一层 |
| 消融 | NUM_PARALLEL / KV dtype / flash attention | 同上 | 哪一项改动带来真实收益 |
| 量化 | 1.5B F16 / Q8_0 / Q4_K_M | 同输入规格 | 显存-速度-精度三角怎么取舍 |
| 长上下文 | num_ctx 2k→32k | 7B | KV 预算公式是否可用来做容量规划 |
| 引擎对照 | Ollama vs vLLM | 同模型同并发 | PagedAttention 与连续批处理值多少 |

## 证据链（面试可直接指）

| 你想证明的 | 打开这个文件 |
|---|---|
| 协议先冻结、可复现 | `docs/01-protocol.md` |
| 并发下吞吐不变、延迟爆炸 | `results/tables/baseline_7b.csv` |
| 有效带宽贴着规格上限 | `results/figures/fig_bandwidth.png` |
| 优化前后对比 | `results/tables/ablate_*.csv` |
| 精度不掉点 | `results/eval/*.summary.json` |
| 调度机制理解（非口号） | `sim/scheduler_sim.py` + `results/figures/sim_batching.png` |
| 生产可用性 | `serve/app.py` + `deploy/` |
| 完整叙述 | `report/report.docx` |

## 两个容易忽略但很重要的点

1. **压测必须规避 prompt 缓存**。Ollama 会复用相同前缀的 KV，命中后 TTFT 低到不真实。
   我们给每个请求注入随机 nonce；代价是服务端为每个唯一 prompt 保留一份 KV（2k token ≈ 120 MiB），
   所以每格之间要重载模型清缓存，否则服务端会被缓存拖慢（踩过，见报告附录 B）。
2. **吞并与延迟必须同时报**。开并行槽位后单请求 decode 会变慢（多序列分摊带宽），
   只报吞吐上升是误导；只报延迟下降也掩盖了容量收益。

## 局限

- 单卡 8 GB：无法验证 7B FP16、AWQ/GPTQ 与多机多卡。
- Ollama 不是生产引擎，其并发结论不能直接外推到 vLLM 集群。
- 自建 120 题评测集覆盖面有限，不能替代 C-Eval/MMLU。

## 简历话术（可直接用）

> 在 RTX 4060 8G 上完成 Qwen2.5 推理服务性能案例：搭建闭环压测（TTFT/TPOT/吞吐/显存）
> 并冻结实验协议；用有效带宽计算（242/256 GB/s）与 TTFT 分解定位瓶颈为单槽位串行排队；
> 把并发槽位 1→4 后，并发 4 的 TTFT p95 从 8.46 s 降到 0.90 s（9.4×），
> 吞吐从 47.1 升到 131.8 tok/s（2.8×）；KV cache 量化 q8_0 再省 420 MiB 显存；
> 120 题可判分评测显示 Q4_K_M 与 FP16 无显著精度差异（90.0% vs 88.3%，在 ±4pp 噪声内）；
> 另在 WSL2 中用 vLLM 0.6.6 真机对照，同并发吞吐 219 tok/s、TTFT 170 ms；
> 配套 FastAPI 网关（实测 429 背压）、Prometheus 指标、Grafana 看板、K8s 清单与 CI 回归门禁。

---

## 许可与引用

本仓库代码与文档采用 **Apache License 2.0**（见 `LICENSE`）。
发布的两个 0.5B 蒸馏模型衍生自 Qwen2.5-0.5B-Instruct（Apache-2.0），
同样以 Apache-2.0 发布；第三方组件的归属见 `NOTICE`。

**模型权重不在本仓库内**（体积原因），请从 ModelScope 获取：

| 模型 | 说明 | 链接 |
|---|---|---|
| `qwen25-0.5b-distill-v1` | 1.5B 教师 · logit KD · 同源 240 题 82.1% | https://modelscope.cn/models/kyz210506/qwen25-0.5b-distill-v1 |
| `qwen25-0.5b-distill-v2-7b` | 7B 教师 · 序列级 KD · 同源 240 题 85.8% | https://modelscope.cn/models/kyz210506/qwen25-0.5b-distill-v2-7b |

下载后可用 `SHA256SUMS.txt` 校验：

```bash
sha256sum -c SHA256SUMS.txt
```

## 数据说明

- `eval/dataset/eval_cn*.jsonl`、`eval_dev_48.jsonl`、`eval_ood_*.jsonl`：
  本项目自建，随仓库分发（Apache-2.0）。
- **C-Eval 不随仓库分发**（研究用途许可）。需要时运行：

  ```bash
  pip install datasets
  HF_ENDPOINT=https://hf-mirror.com python -m scripts.fetch_ceval
  ```

  引用见 `NOTICE`。

## 安全

部署前请阅读 `SECURITY.md`，其中列了已知限制（单卡环境、任务特化、
无安全对齐、Grafana 默认口令）。