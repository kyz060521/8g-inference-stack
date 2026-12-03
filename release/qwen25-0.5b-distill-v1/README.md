# qwen25-0.5b-distill-v1

用 1.5B 教师蒸馏出的 0.5B 指令模型。942 MiB（≈0.99 GB），8 GB 单卡可服务，8 并发 809 tok/s。

## 一键起服务

```bash
vllm serve ./model \
  --served-model-name qwen25-0.5b-distill-v1 \
  --max-model-len 4096 --gpu-memory-utilization 0.80 --swap-space 1
```

`--swap-space 1` 是 WSL2 低内存环境的必需项，否则启动报 `Too large swap space`。

## 调一次

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen25-0.5b-distill-v1",
       "messages":[{"role":"user","content":"把这句话改短：页式注意力通过块表把逻辑地址映射到物理块，从而消除显存碎片。"}],
       "max_tokens":64,"temperature":0}'
```

## 实测性能（RTX 4060 Laptop 8 GB / vLLM 0.6.6）

| 并发 | TTFT p50 | TPOT p50 | 聚合输出 |
|---:
> **版本说明**：本仓库对应 **v1（1.5B 教师）**。项目主推的是 **v2（7B 教师，240 题 85.8%）**，
> 见同系列的 qwen25-0.5b-distill-v2-7b。两者差别（教师、蒸馏方式、精度、速度）见 v2 模型卡。
|---:|---:|---:|
| 1 | 21.4 ms | 9.14 ms | 154.5 tok/s |
| 8 | 39.5 ms | 8.67 ms | 809 tok/s |

质量：240 题中文评测 **82.1%**，同尺寸基座 70.8%（+11.2pp，p<0.001）。

详见 [MODEL_CARD.md](MODEL_CARD.md)。

## 目录

```
model/              权重与 tokenizer（942 MiB（≈0.99 GB））
MODEL_CARD.md       模型卡：方法、指标、限制
bench.json          服务性能与质量数字（机器可读）
serve.sh            起服务的完整命令
eval/               240 题评测集与复测说明
SHA256SUMS.txt      权重校验和
```
