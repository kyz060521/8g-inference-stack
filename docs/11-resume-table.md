# 简历六栏表

按 JD 要求「简历里尽量说明：部署过哪些开源大模型、用过哪些推理框架、用过哪些 GPU 型号、
是否有多机多卡经验、做过哪些性能优化、是否有生产上线运维经验」整理，可直接粘贴或改写。

## 主项目：8G 推理栈

| 维度 | 内容 |
|---|---|
| **硬件** | RTX 4060 Laptop（8 GB / 78 W / 256 GB/s）；单卡，**无多机多卡经验**（如实标注） |
| **框架与版本** | Ollama 0.40.10（llama.cpp）、vLLM 0.6.6.post1、ONNX Runtime 1.23、PyTorch 2.5.1+cu124、Triton |
| **模型与规格** | Qwen2.5-1.5B/0.5B-Instruct（fp16 / AWQ-4bit / GGUF Q4_K_M）；7B-Q4_K_M 作对照 |
| **我改了什么** | ① 并行槽位 1→4 + KV q8_0；② chunked prefill；③ FastAPI 网关准入控制 + 429 背压；④ 回归门禁脚本；⑤ Triton 分页注意力算子；⑥ 层剪枝 + LoRA 蒸馏恢复；⑦ ONNX 导出与 INT8 排查 |
| **前后数字** | 并发 4：吞吐 47.9 → **131.8 tok/s**（2.80×），TTFT p50 8,311 → **623 ms**（−92.5%）；短请求 p95 282.6 → **140.2 ms**；精度无显著下降（McNemar p>0.05） |
| **回归验证** | `bench/regress.py` 同口径对比，VRAM 越界即 fail；120 题贪心解码 + 配对检验；23 个实验计划可复跑 |

## 副项目 1：蒸馏 + 发布一个 0.5B 模型

| 维度 | 内容 |
|---|---|
| **硬件** | 同上单卡 |
| **框架** | PyTorch + Transformers 自写蒸馏/训练循环，vLLM 部署 |
| **模型** | 教师 Qwen2.5-1.5B → 学生 Qwen2.5-0.5B（24 层 / 494M / fp16 / 942 MiB（≈0.99 GB）） |
| **我改了什么** | 自建 logit 蒸馏（top-64 + CE，T=2，α=0.7）；扫 8 档学习率找到 3.2e-3；写出可交付模型包（模型卡 + serve.sh + 校验和） |
| **前后数字** | 240 题 **70.8% → 82.1%（+11.2pp，p<0.001）**；vLLM 8 并发 **809 tok/s**，TTFT 39.5 ms |
| **回归验证** | 240 题配对 McNemar；`bench/compare_distill.py` 可复算 |

## 副项目 2：剪枝与能力恢复

| 维度 | 内容 |
|---|---|
| **硬件** | 同上 |
| **框架** | PyTorch + Transformers，手写 LoRA（无 peft 依赖） |
| **模型** | Qwen2.5-1.5B，28 层 → 27 层 |
| **我改了什么** | 逐层重要性打分（BI / skip-KL / skip-dloss，forward hook 实现）；按重要性选层替代尾部硬剪；LoRA + 蒸馏恢复 |
| **前后数字** | 尾部硬剪 90.0% → 49.2%；**选层后 88.3%**；恢复后 **89.2%**（与原模型差 0.8pp，噪声内） |
| **回归验证** | 120 题配对；`bench/importance.py` 可复算打分 |

## 副项目 3：服务化与可观测

| 维度 | 内容 |
|---|---|
| **硬件** | 同上 + Docker |
| **框架** | FastAPI、prometheus-client、Prometheus 2.55、Grafana 11.3 |
| **模型** | 0.5B（网关后端） |
| **我改了什么** | OpenAI 兼容网关、asyncio 信号量准入、有界队列、429；Prometheus 2s 抓取 + Grafana 看板 provisioning；K8s 清单 |
| **前后数字** | 稳态 c=1 TTFT p95 **44 ms**；饱和 c=4 997 ms；20 突发 → **8 接受 / 12 个 429** |
| **回归验证** | `serve/slo_load.py` 三段式压测可复跑；压测中发现并修复流式许可泄漏 bug |

## 技能关键词（可直接用于简历技能栏）

`vLLM` `llama.cpp/Ollama` `ONNX Runtime` `PyTorch` `Triton` `KV Cache` `PagedAttention`
`Continuous Batching` `Chunked Prefill` `Prefix Caching` `AWQ/GPTQ` `LoRA` `知识蒸馏`
`层剪枝` `TTFT/TPOT 压测` `Prometheus/Grafana` `FastAPI` `Docker` `K8s 清单`

## 如实标注的三条（面试会被追问）

1. **无多机多卡经验**——所有实验单卡完成，分布式部分只有原理说明
2. **无 7×24 生产运维经验**——服务化是压测级验证，不是线上流量
3. **无国产加速芯片经验**——无对应硬件

> 说明：以上每个数字都可在 `results/tables/` 与报告对应表格中查到出处；
> 未测量的项一律标注“待补”，不使用估计值。
