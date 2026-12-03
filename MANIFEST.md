## 0. 交付物（release）

`D:\dsh-llm-portfolio\release\qwen25-0.5b-distill-v1`（0.94 GB）

一个可直接部署的模型包，不只是实验记录：

| 文件 | 内容 |
|---|---|
| `model/` | 权重 + tokenizer（0.94 GB，fp16） |
| `MODEL_CARD.md` | 方法、指标、适用/不适用、已知限制 |
| `README.md` | 三条命令起服务并调用 |
| `bench.json` | 质量与服务性能（机器可读） |
| `serve.sh` | 与基准完全一致的 vLLM 启动命令 |
| `eval/` | 240 题评测集与复测说明 |
| `SHA256SUMS.txt` | 10 个权重文件校验和 |

实测：240 题 82.1%（基座 70.8%，p<0.001）；vLLM 8 并发 **666 tok/s**，TTFT 77.7 ms。

# 作品集产物清单（MANIFEST）

本目录是项目工作区的完整镜像（包含代码、数据、报告与发布模型）。
C 盘的 `models`、`out`、`ollama_models` 三个目录已改为指向本目录的 NTFS 联接（junction），
所以旧路径仍然可用，但不再占用 C 盘空间。

## 1. 交付文档

- `report/8G推理栈.pdf`、`docs/09-numbers-card.docx`：PDF 与手机版数字卡


| 路径 | 内容 |
|---|---|
| `docs/10-case-onepager.md` | **一页案例卡（可脱敏外发）**：环境 / 定位 / 贡献 / 量化结果 |
| `docs/11-resume-table.md` | **简历六栏表**：硬件/框架/模型/改了什么/前后数字/回归验证 |
| `docs/12-blog.md` | 技术文章草稿（已在文内标注真实文献出处） |

| 路径 | 内容 |
|---|---|
| `report/report.docx` | 主报告，32 页 / 31 表 / 23 图 |
| `report/build_report.py` | 报告生成器（数据驱动，105 KB），`python -m report.build_report` |
| `report/figures.py` | 23 张图（matplotlib），`python -m report.figures` |
| `docs/00-jd-mapping.md` | JD 逐条映射（含 P0/P1 覆盖情况） |
| `docs/01-protocol.md` | 评测协议 v1.1（含变更记录） |
| `docs/08-defense-qa.md` | 面试防守问答 |
| `docs/09-numbers-card.md` | 数字卡：所有可引用数字的出处 |
| `patches/0001-docs-wsl-swap-space.patch` | vLLM 文档 PR 补丁（WSL2 swap-space 报错） |
| `patches/PR_DESCRIPTION.md` | PR 正文与复现步骤 |

## 2. 代码

| 目录 | 内容 |
|---|---|
| `bench/` | 38 个模块：压测（runner/stats/client）、vLLM 后端、量化评测、剪枝/蒸馏/微调/CPT、Triton 算子、ONNX 链路、独立测速 |
| `bench/plans/` | 23 个实验计划 JSON（可直接复跑） |
| `serve/` | FastAPI OpenAI 兼容网关 + SLO 压测脚本 |
| `deploy/` | docker-compose（Prometheus + Grafana）、K8s 清单、Grafana provisioning |
| `eval/` | 评测集生成、判分（judge.py）、McNemar 显著性检验 |
| `sim/` `cpp/` `gguf/` | 调度器仿真、分页 KV 块管理器 C++ 实现、GGUF 解析 |
| `scripts/` | 数字卡生成等辅助脚本 |

## 3. 结果

| 目录 | 内容 |
|---|---|
| `results/tables/` | 50 个 CSV/JSON：性能、量化、剪枝、蒸馏、微调、CPT、ONNX、能效 |
| `results/eval/` | 21 个逐题结果（用于配对检验） |
| `results/figures/` | 23 张 PNG |
| `logs/` | 87 个运行日志（含失败与修复过程） |

## 4. 模型与导出产物（体积主要来源）

| 路径 | 大小 | 说明 |
|---|---:|---|
| `models/qwen2.5-1.5b-instruct` | 2.89 GB | 主实验基线 |
| `models/qwen2.5-0.5b-instruct` | 0.93 GB | 学生模型 |
| `models/qwen2.5-1.5b-instruct-awq` | 1.51 GB | AWQ 4bit 权重 |
| `models/pruned/` | 20.51 GB | 7 个剪枝变体（L16/L20/L24/L26/L27/drop12/drop16/drop25） |
| `models/distilled-*/` | 8.5 GB | 9 个蒸馏学生（300/1500 样本、8 档学习率） |
| `models/cpt/` | 2.81 GB | 3 档 CPT 剂量 |
| `models/recovered/` | 2.80 GB | 剪枝后 LoRA 恢复 |
| `models/sft/` | 2.89 GB | 虚构设备参数 SFT |
| `out/onnx/` | 7.48 GB | 8 个 ONNX 导出（fp32 + 7 个 int8 变体） |
| `ollama_models/` | 7.17 GB | Ollama 本地模型库（GGUF blob） |
| `_upstream/vllm` | 0.03 GB | vLLM 浅克隆（生成补丁用，1602 文件） |

## 5. 复现入口

```bash
python -m report.figures && python -m report.build_report   # 重建报告
python -m eval.build_dataset                                  # 120 题评测集
python -m bench.compression_eval --model <dir> --tag <tag>    # 统一评测
python -m bench.importance --model models/qwen2.5-1.5b-instruct  # 层重要性
python -m bench.onnx_bench --model out/onnx/qwen2.5-0.5b --int8 out/onnx/qwen2.5-0.5b-int8
```

## 6. 位置说明

- **主副本（全部产物）**：`D:\dsh-llm-portfolio`（9886 文件 / 74.59 GB）
- **工作副本**：项目根目录（环境变量 `DSH_ROOT`）
  - 只保留代码 / 报告 / 结果 / 文档，约 0.4 GB
  - `models`、`out`、`ollama_models` 为 NTFS junction（目录联接），指向 `D:\dsh-llm-portfolio\*`
  - 因此往 `models/` 写新模型，物理上落在 D 盘
- 运行环境用 C 盘的 `.venv`；D 盘那份 `.venv` 是拷贝，绝对路径已失效，不要用
