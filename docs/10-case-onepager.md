# 案例卡（一页版 · 可脱敏外发）

**8G 推理栈 —— 单卡 8 GB 上的大模型推理基线、瓶颈定位与可复现优化**

## 技术环境

| 项 | 值 |
|---|---|
| 硬件 | RTX 4060 Laptop，8 GB 显存，78 W 功耗墙，256 GB/s 标称带宽 |
| 驱动 / CUDA | 566.24 / CUDA 12.7 |
| 推理框架 | Ollama 0.40.10（llama.cpp 后端）、vLLM 0.6.6.post1、ONNX Runtime 1.23 |
| 模型 | Qwen2.5-1.5B-Instruct、Qwen2.5-0.5B-Instruct；另用 7B-Q4_K_M 做基线对照 |
| 输入规格 | 短请求 127 token / 中 510 token / 长 2043 token；输出 128 token |
| 并发条件 | 并发 1 / 2 / 4 / 8 / 16；另做 6 并发长短混合（2/3 短 + 1/3 长） |
| 环境隔离 | WSL2 Ubuntu 22.04，venv 独立，`--swap-space 1` 规避低内存启动失败 |

## 问题定位（三层）

| 层 | 发现 | 证据 |
|---|---|---|
| 请求级 | 单请求 decode 52.1 tok/s，已打满带宽 | 有效带宽 4.683 GB × 52.1 = **244 GB/s**，为标称的 95% |
| 资源级 | decode 是带宽受限，不是算力受限 | 阶段剖析：decode 119 GB/s，prefill 25.2 TFLOP/s |
| 容量级 | 并发 4 时吞吐几乎不涨（47.1 vs 47.2 tok/s），TTFT 从 244 ms 涨到 **8,311 ms** | 请求被串行排队而不是批处理 |

**结论**：瓶颈不在单请求延迟，而在**并发调度与 KV 显存**——这决定了后续三项优化的方向。

## 我做了什么

1. **并行槽位与 KV 量化**：`NUM_PARALLEL=4` + KV cache q8_0
2. **chunked prefill**：长短混合负载下把长 prefill 切块，与 decode 交替执行
3. **网关准入控制**：FastAPI 网关 + 信号量 + 有界队列 + 429 背压（压测中发现并修复“流式响应提前释放许可”的 bug）
4. **回归门禁**：`bench/regress.py` 用同一指标口径比较版本，任一指标越界返回非零退出码

## 量化结果

| 指标 | 优化前 | 优化后 | 变化 |
|---|---:|---:|---|
| 并发 4 聚合吞吐 | 47.1 tok/s | **131.8 tok/s** | **2.80×** |
| 并发 4 TTFT p50 | 8,311 ms | **623 ms** | **−92.5%** |
| 并发 4 TTFT p95 | — | 897 ms | — |
| 显存峰值 | 4,655 MiB | 5,331 MiB | +14.5%（换位需要，可回退） |
| 短请求 TTFT p95（混合负载） | 282.6 ms | **140.2 ms** | −50% |
| 精度（120 题配对） | — | 无显著下降 | McNemar p>0.05 |

进一步的并发拐点测试：并发 4 / 8 / 16 的聚合吞吐为 **132 / 165 / 181 tok/s**，TPOT 25.7 / 43.4 / 77.4 ms——
**实际可用并发上限约 8**，再往上只是排队。

## 复现

```bash
python -m bench.cli run --plan bench/plans/ablate_parallel4.json   # 并行槽位
python -m bench.cli run --plan bench/plans/chunked_prefill.json    # chunked prefill
python -m bench.regress --baseline results/tables/baseline.csv --candidate results/tables/opt.csv
```

全部实验计划（23 个）在 `bench/plans/`，指标定义在报告附录 A，失败与回退记录在附录 B。

## 脱敏说明

- 所有数字为本机实测，未使用估计值；未测量的项在完整报告中标注“待补”
- 模型为公开权重（Qwen2.5 系列），不涉及任何私有数据或业务流量
- 可对外提供的材料：本案例卡 + 完整报告+ 复现脚本 + 原始结果 CSV

---

*完整版见 `report/report.docx`（完整报告），数字出处见 `docs/09-numbers-card.md`。*
