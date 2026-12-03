"""Build a deterministic, automatically-gradable Chinese eval set.

Why generated instead of borrowed: every item must have a machine-checkable
answer, so a 1-point accuracy change is a real signal rather than annotator
noise. Seeds are fixed; rebuilding reproduces the identical file byte for byte.

Categories (120 items)
  arith     30  multi-step arithmetic, exact answer
  extract   20  information extraction from a short passage
  longctx   30  needle-in-haystack at ~1.5k tokens (exercises KV cache growth)
  format    20  JSON schema compliance (exercises structured output)
  knowledge 20  hand-written factual multiple choice with known answers
"""
from __future__ import annotations

import json
import random
from pathlib import Path

OUT = Path(__file__).parent / "dataset" / "eval_cn.jsonl"

KNOWLEDGE = [
    ("HTTP 状态码 429 表示什么？", {"A": "请求成功", "B": "请求过多被限流", "C": "服务器内部错误", "D": "资源不存在"}, "B"),
    ("在 Transformer 中，KV Cache 的主要作用是？", {"A": "减少显存占用", "B": "避免重复计算历史 token 的注意力", "C": "加速权重加载", "D": "做梯度反传"}, "B"),
    ("PagedAttention 解决的核心问题是？", {"A": "KV Cache 的显存碎片与共享", "B": "降低权重精度", "C": "提升 tokenizer 速度", "D": "减少网络延迟"}, "A"),
    ("bfloat16 相比 float16 的主要优势是？", {"A": "表示范围更大、不易溢出", "B": "精度更高", "C": "体积更小", "D": "计算更快"}, "A"),
    ("连续批处理（continuous batching）的关键收益是？", {"A": "降低单请求延迟", "B": "提高 GPU 利用率与总吞吐", "C": "减少显存", "D": "提升精度"}, "B"),
    ("GQA（Grouped Query Attention）减少的是？", {"A": "注意力头数总量", "B": "KV 头数，从而缩小 KV Cache", "C": "词表大小", "D": "层数"}, "B"),
    ("TTFT 指的是？", {"A": "首 token 延迟", "B": "每 token 延迟", "C": "总吞吐", "D": "显存峰值"}, "A"),
    ("INT8 权重量化通常带来的主要代价是？", {"A": "显存变大", "B": "精度损失", "C": "推理变慢", "D": "上下文变短"}, "B"),
    ("prefill 阶段通常受什么限制？", {"A": "显存带宽", "B": "算力（矩阵乘）", "C": "磁盘 IO", "D": "网络"}, "B"),
    ("decode 阶段（batch=1）通常受什么限制？", {"A": "显存带宽", "B": "算力", "C": "PCIe", "D": "CPU"}, "A"),
    ("ONNX Runtime 的主要定位是？", {"A": "训练框架", "B": "跨平台推理运行时", "C": "数据标注工具", "D": "分布式调度器"}, "B"),
    ("vLLM 中 block table 的作用是？", {"A": "记录逻辑块到物理块的映射", "B": "存权重", "C": "存词表", "D": "记录梯度"}, "A"),
    ("chunked prefill 的主要目的是？", {"A": "把长 prefill 切块，与 decode 交错以降低抖动", "B": "减少模型层数", "C": "压缩权重", "D": "提高精度"}, "A"),
    ("在 8GB 显存的显卡上部署 7B 模型，通常必须？", {"A": "使用 FP32", "B": "使用 4bit 量化", "C": "开启多机多卡", "D": "关闭注意力"}, "B"),
    ("prefix caching 命中的前提是？", {"A": "请求前缀完全相同", "B": "输出长度相同", "C": "温度相同", "D": "模型相同即可"}, "A"),
    ("TensorRT 属于？", {"A": "训练框架", "B": "推理优化与部署引擎", "C": "数据管道", "D": "监控系统"}, "B"),
    ("SLO 中的 P95 延迟含义是？", {"A": "95% 的请求延迟不超过该值", "B": "平均延迟", "C": "最大延迟", "D": "95% 的吞吐"}, "A"),
    ("量化校准（calibration）的作用是？", {"A": "确定激活值的缩放系数", "B": "训练模型", "C": "压缩词表", "D": "生成数据"}, "A"),
    ("MoE 模型的推理特点是？", {"A": "每 token 只激活部分专家，显存占用大但计算量小", "B": "全部专家都参与计算", "C": "不能量化", "D": "不需要 KV Cache"}, "A"),
    ("Prometheus 抓取指标的方式通常是？", {"A": "服务主动推送到中心", "B": "中心周期性拉取 /metrics", "C": "写日志后离线解析", "D": "通过数据库查询"}, "B"),
]

NEEDLE_TEMPLATE = "【重要】编号 {code} 的设备序列号为 {sn}，请勿外传。"
HAY = (
    "在推理服务的部署实践中，容量规划需要同时考虑显存占用、并发请求数与上下文长度三个维度。"
    "显存占用由权重体积与 KV 缓存共同决定，其中权重体积随量化位宽线性下降，而 KV 缓存随并发序列总长度线性增长。"
    "当显存接近上限时，调度器会触发抢占或换出，表现为长尾延迟陡增。"
    "因此生产环境通常保留百分之十到二十的显存余量，并为不同优先级的请求设置独立的资源池。"
)


def gen_arith(rng: random.Random, n: int) -> list[dict]:
    items = []
    for i in range(n):
        kind = i % 3
        if kind == 0:
            a, b = rng.randint(120, 980), rng.randint(120, 980)
            text = f"计算 {a} + {b} 的值。"
            ans = str(a + b)
        elif kind == 1:
            price, disc = rng.randint(150, 900), rng.choice([0.8, 0.75, 0.9])
            text = f"一件商品原价 {price} 元，打 {int(disc*100)} 折出售，售价是多少元？"
            ans = str(round(price * disc, 2)).rstrip("0").rstrip(".") if round(price * disc, 2) != int(price * disc) else str(int(price * disc))
        else:
            total, used = rng.randint(200, 900), rng.randint(50, 150)
            text = f"仓库原有 {total} 箱货物，运走 {used} 箱后又入库 {used * 2} 箱，现在有多少箱？"
            ans = str(total - used + used * 2)
        items.append({
            "id": f"arith-{i:03d}",
            "cat": "arith",
            "prompt": f"{text}只输出数字结果，不要单位，不要解释。",
            "answer": ans,
            "judge": "exact",
        })
    return items


def gen_extract(rng: random.Random, n: int) -> list[dict]:
    names = ["张伟", "李娜", "王强", "刘洋", "陈静", "赵磊"]
    cities = ["杭州", "成都", "南京", "武汉", "西安", "合肥"]
    items = []
    for i in range(n):
        name, city = rng.choice(names), rng.choice(cities)
        amount = rng.randint(1000, 9999)
        passage = (
            f"{name}于本月向{city}分公司提交了报销申请，金额为 {amount} 元，"
            f"附件包含 3 张发票与 1 份行程单。审批流程预计需要 5 个工作日。"
        )
        ask = rng.choice(["报销金额", "提交城市"])
        ans = str(amount) if ask == "报销金额" else city
        items.append({
            "id": f"extract-{i:03d}",
            "cat": "extract",
            "prompt": f"阅读材料：{passage}\n\n问题：{name}的{ask}是什么？只输出答案本身。",
            "answer": ans,
            "judge": "exact",
        })
    return items


def gen_longctx(rng: random.Random, n: int) -> list[dict]:
    items = []
    for i in range(n):
        code = f"K{rng.randint(100, 999)}"
        sn = f"SN-{rng.randint(10000, 99999)}"
        needle = NEEDLE_TEMPLATE.format(code=code, sn=sn)
        reps = 22 + (i % 8)
        hay = HAY * reps
        pos = rng.randint(len(hay) // 4, 3 * len(hay) // 4)
        context = hay[:pos] + needle + hay[pos:]
        items.append({
            "id": f"ctx-{i:03d}",
            "cat": "longctx",
            "prompt": f"{context}\n\n问题：编号 {code} 的设备序列号是多少？只输出序列号，不要解释。",
            "answer": sn,
            "judge": "exact",
        })
    return items


def gen_format(rng: random.Random, n: int) -> list[dict]:
    items = []
    for i in range(n):
        city = rng.choice(["杭州", "成都", "南京", "武汉"])
        pop = round(rng.uniform(8.0, 22.0), 1)
        items.append({
            "id": f"format-{i:03d}",
            "cat": "format",
            "prompt": (
                f"把下面的信息转成 JSON 对象，键必须且只能是 city、population_million、"
                f"和 is_coastal 三个：{city}的常住人口约 {pop} 百万，不临海。"
                "只输出 JSON，不要解释，不要 markdown 代码块。"
            ),
            "answer": {"city": city, "population_million": pop, "is_coastal": False},
            "judge": "json",
        })
    return items


def gen_knowledge(n: int) -> list[dict]:
    items = []
    for i, (q, choices, ans) in enumerate(KNOWLEDGE[:n]):
        opts = "；".join(f"{k}. {v}" for k, v in choices.items())
        items.append({
            "id": f"know-{i:03d}",
            "cat": "knowledge",
            "prompt": f"{q}\n{opts}\n只输出正确选项的字母（A/B/C/D），不要解释。",
            "answer": ans,
            "judge": "choice",
        })
    return items


def main() -> None:
    rng = random.Random(20261117)
    items: list[dict] = []
    items += gen_arith(rng, 30)
    items += gen_extract(rng, 20)
    items += gen_longctx(rng, 30)
    items += gen_format(rng, 20)
    items += gen_knowledge(20)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    cats: dict[str, int] = {}
    for it in items:
        cats[it["cat"]] = cats.get(it["cat"], 0) + 1
    print(f"wrote {len(items)} items -> {OUT}")
    print("by category:", cats)


if __name__ == "__main__":
    main()
