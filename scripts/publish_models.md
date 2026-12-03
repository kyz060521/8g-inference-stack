# 发布模型到 ModelScope

> 这个脚本记录的是**已执行过的上传步骤**，token 不写进文件。
> 首次发布或更新模型时手动运行。

## 0. 前置

```bash
pip install modelscope --isolated -i https://mirrors.aliyun.com/pypi/simple/
modelscope login --token <你的 token>      # https://modelscope.cn/my/myaccesstoken
```

## 1. 上传目录结构（已准备好）

```
upload/qwen25-0.5b-distill-v1/          15 文件 / 0.94 GB
upload/qwen25-0.5b-distill-v2-7b/       15 文件 / 0.94 GB
```

每个目录里包含：`model.safetensors`、`config.json`、tokenizer 全套、
`README.md`（带 YAML 头）、`MODEL_CARD.md`、`bench.json`、`infer.py`、
`SHA256SUMS.txt`、`LICENSE`。

## 2. 上传

```bash
modelscope upload kyz210506/qwen25-0.5b-distill-v1 \
    "E:/8G推理栈-作品全集/upload/qwen25-0.5b-distill-v1"

modelscope upload kyz210506/qwen25-0.5b-distill-v2-7b \
    "E:/8G推理栈-作品全集/upload/qwen25-0.5b-distill-v2-7b"
```

旧版 CLI 的参数形式：

```bash
modelscope upload --model-id kyz210506/qwen25-0.5b-distill-v2-7b \
    --file "E:/8G推理栈-作品全集/upload/qwen25-0.5b-distill-v2-7b"
```

## 3. 上传后检查

1. 仓库页面文件数应为 **15**，`model.safetensors` 显示约 **942 MB**
2. 打开「Notebook 快速开发」，跑一次加载验证：

```python
from modelscope import AutoModelForCausalLM, AutoTokenizer
mid = "kyz210506/qwen25-0.5b-distill-v2-7b"
tok = AutoTokenizer.from_pretrained(mid)
m = AutoModelForCausalLM.from_pretrained(mid, torch_dtype="float16", device_map="auto")
msgs = [{"role": "user", "content": "计算 269 + 144 的值。只输出数字结果。"}]
ids = tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True),
          return_tensors="pt").input_ids.cuda()
out = m.generate(ids, max_new_tokens=32, do_sample=False)
print(tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True))
```

预期输出：`413`

## 4. 失败时

| 现象 | 原因 | 处理 |
|---|---|---|
| `ProxyError` | 系统代理指向失效端口 | `--isolated` + `--proxy ""` |
| 文件列表出现红色 LFS 标记 | 大文件只传了指针 | 删除该文件重传，或用 CLI |
| 仓库页空白 | README 未上传 | 重传 `README.md` |

## 5. 版本对应

| 仓库 | 教师 | 同源 240 题 | 真 OOD |
|---|---|---:|---:|
| v1 | 1.5B（logit KD） | 82.1% | 68.1% |
| v2 | 7B Q4（序列级 KD） | 85.8% | 67.4% |

模型卡里都写明了「同源 / 未见句式」两个数字，不要只引用前者。
