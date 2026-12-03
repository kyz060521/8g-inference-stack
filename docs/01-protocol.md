# 实验协议 v1.0（冻结）

> 本文件在第一次测量前冻结。任何后续变更必须新增一节「变更记录」，并注明受影响的实验结果。
> 目的：让报告里的每个数字都能被第三方按同一协议复现，而不是"跑过一次"。

## 1. 目标

建立 LLM 推理服务在本机的性能基线，回答三个问题：

1. 单卡 8GB 上，7B / 1.5B 模型的 TTFT、TPOT、吞吐、显存各自是多少（按输入规格与并发分层）；
2. 瓶颈到底在 prefill、decode、调度还是显存容量；
3. 哪一项修改能带来可复现、可回归、且精度不掉点的收益。

## 2. 硬件与环境（实测采集，2026-11-17）

| 项 | 值 | 采集命令 |
|---|---|---|
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU | `nvidia-smi` |
| 显存 | 8188 MiB（8 GB GDDR6，128-bit，标称带宽 256 GB/s） | `nvidia-smi` |
| 功耗墙 | 78 W（默认档，未超频） | `nvidia-smi -q -d POWER` |
| 驱动 / CUDA | 566.24 / 12.7 | `nvidia-smi` |
| 显示模式 | WDDM（非 TCC，存在显示合成开销） | `nvidia-smi` |
| CPU / 内存 | 待补（见 `results/env.json`，由 `bench/env_probe.py` 采集） | — |
| OS | Windows（WSL 不可用，故不采用 vLLM 原生 Linux 路径） | — |
| Python | 3.12.14（工程内 `.venv`） | `python -V` |
| 推理栈 | Ollama 0.40.10（llama.cpp 后端） | `ollama --version` |

> 说明：RTX 4060 Laptop 的 256 GB/s 为官方规格值，非实测。本报告用"实测有效带宽 =
> 权重字节数 × decode tok/s"与之对比，作为带宽瓶颈的判据（见 `docs/03-bottleneck.md`）。

## 3. 模型清单

| 代号 | 来源 | 量化 | 权重体积 | 结构 | 用途 |
|---|---|---|---|---|---|
| `qwen25-7b-q4km` | Qwen2.5-7B-Instruct | Q4_K_M (GGUF file_type=15) | 4.68 GB | 28 层 / 28 头 / **4 KV 头** (GQA 7:1) / hidden 3584 / ctx 32768 | 主实验：并发与调度 |
| `qwen25-15b-fp16` | Qwen2.5-1.5B-Instruct | F16 | 3.56 GB | 28 层 / 12 头 / 2 KV 头 / hidden 1536 | 量化对照：精度上界 |
| `qwen25-15b-q8` | 同上 | Q8_0 | 1.79 GB | 同上 | 量化对照：INT8 档 |
| `qwen25-15b-q4km` | 同上 | Q4_K_M | 0.99 GB | 同上 | 量化对照：4bit 档 |

选择理由：8 GB 显存装不下 7B 的 FP16（≈15 GB），因此把「量化三档」放到 1.5B 上做完整对照，
7B 固定 Q4_K_M 做并发/调度实验。量化对照的结论（精度-显存-速度三角）可直接迁移到 7B。

## 4. 输入规格

| 维度 | 取值 | 说明 |
|---|---|---|
| 输入 token（prompt） | 128 / 512 / 2048 | 用模型自带 tokenizer（Qwen2 BPE）构造；服务端 `prompt_eval_count` 回读校验，偏差 >5% 则该条作废重跑 |
| 输出 token | 128（主）+ 512（长输出抽测） | 用 `num_predict` 限制，服务端 `eval_count` 回读 |
| 上下文窗口 `num_ctx` | 4096（主）/ 2048 / 8192 / 32768（显存扫描） | KV 显存随此线性增长 |
| 内容类型 | 中文技术问答（主）/ 代码（抽测） | 避免英文 token 效率差异干扰 |
| 采样参数 | `temperature=0`, `top_p=1`, `seed=42` | 贪心解码，保证可回归 |

## 5. 指标定义

| 指标 | 定义 | 采集点 |
|---|---|---|
| **TTFT** | 请求发出 → 收到第一个非空 content chunk | 客户端 `time.perf_counter()` |
| **TPOT**（≈ITL） | 首 token 之后，相邻 chunk 到达间隔的均值 | 客户端逐 chunk 时间戳 |
| **E2E** | 请求发出 → `done=true` | 客户端 |
| **单请求 decode 速度** | `eval_count / eval_duration` | 服务端返回字段，排除网络与排队 |
| **客户端 decode 速度** | `eval_count / (t_last - t_first)` | 客户端，含 tokenize/调度开销 |
| **聚合吞吐** | `Σ eval_count / 整个压测窗口`（tok/s）与 `请求数/窗口`（req/s） | 压测器 |
| **显存峰值** | 压测窗口内 `nvidia-smi memory.used` 最大值 | 5 Hz 采样线程 |
| **分位** | P50 / P95 / P99（样本 ≥ 20 才出 P99） | 统计模块 |

TTFT 与 TPOT 同时记录服务端 timing（`prompt_eval_duration` / `eval_duration`），用于把
"排队时间"与"真实计算时间"拆开——这是后面定位瓶颈的关键。

## 6. 负载模型

- **闭环（closed-loop）**：固定并发 C，每个 worker 完成一个请求立刻发下一个，持续固定请求数。
- 并发档位：C ∈ {1, 2, 4}；单档请求数：C=1 → 10，C=2 → 12，C=4 → 16；每档预热 2 个请求后开始计时。
- Prompt 唯一性：每个请求在开头注入 32 bit 随机 nonce，**主动规避 Ollama 的 prompt prefix cache**，
  否则 TTFT 会被缓存压到不真实。前缀缓存实验单独设计（见 `docs/04-optimization.md` O5）。
- 每个配置重复 3 次，取中位数；报告同时给离散度（min/max）。

## 7. 采集链路

1. 客户端：`httpx.AsyncClient.stream()` 逐行读 NDJSON，记录每 chunk 到达时间；
2. 服务端：Ollama 在 `done=true` 的响应里返回 `load_duration / prompt_eval_duration / eval_duration`；
3. GPU：独立线程 5 Hz 轮询 `nvidia-smi --query-gpu=memory.used,utilization.gpu,temperature.gpu,power.draw`；
4. 环境：`bench/env_probe.py` 落盘 `results/env.json`（GPU/驱动/CPU/内存/版本）。

三路数据以 `run_id` 关联，原始记录写 `results/raw/*.jsonl`，聚合表写 `results/tables/*.csv`。

## 8. 有效性规则

- 所有测量在模型**常驻显存**后进行（预热 2 次），`load_duration` 单独统计，不计入 TTFT 基线；
- 单条 TTFT > 3×中位数视为异常，剔除并记录条数，剔除率 >10% 该配置重跑；
- 压测期间关闭其他 GPU 负载；后台残留负载用 `nvidia-smi` 基线采样记录（本次基线 <5% util）；
- 温度 > 80 °C 或功耗墙触发降频时，在结果里标注 `thermal_throttled=true`；
- 所有结果附带 `env.json` 的 hash，环境变了结果不可混用。

## 9. 变更记录

| 版本 | 日期 | 变更 | 影响 |
|---|---|---|---|
| v1.0 | 2026-11-17 | 首次冻结 | — |
| v1.1 | 2026-11-17 | 输入 token 改为「目标值 − 实测模板开销（29 token）」再构造；每格之间卸载/重载模型清空 prompt cache；聚合键加入 `num_ctx` | 基线 v1.0 数据作废，全部按 v1.1 重测；数字以 `results/tables/*.csv` 为准 |

### 变更原因（必须记录，否则不可复现）

1. **模板开销**：首轮按 128 token 构造，服务端回读 156 token，超出 5% 容忍度。
   改为先测量 chat 模板固定开销（发一条单 token 消息，`prompt_eval_count - 1 = 29`），
   再从目标值里扣掉，实测回读 127 ± 1。
2. **prompt cache 膨胀**：Ollama 0.40 为每个不同 prompt 保留一份 KV（2k token ≈ 120 MiB）。
   唯一 prompt 压测时缓存持续增长，服务端出现抖动（单请求 40 s 级）。
   修正：每格测量前 `keep_alive=0` 卸载再重载，重载时间不计入计时窗口。
3. **聚合键缺 `num_ctx`**：上下文扫描的 5 个档位被合并成一行，属统计错误。
   修正后 5 档独立成行，KV 公式与实测对齐（预测 +112 MiB / 实测 +114 MiB）。
