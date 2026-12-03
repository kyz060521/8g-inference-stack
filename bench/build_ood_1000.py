"""Build a true out-of-distribution test set: new template *families*, 1000 items.

Why "true": the training corpus (teacher7b_cache / gold_cache) and the 120/240 test
sets were produced by the SAME generators with the SAME phrasings -- only the
numbers and entities differ. A model can score 85% by matching the template
("see '只输出数字' -> emit a number") without doing the task.

This file holds out entire template families: the phrasings below never appear in
training. Answers stay in the same format so the existing judge applies; what
changes is the *wording structure*, which is exactly the axis we want to test.

  python -m bench.build_ood_1000
  wsl -d vllm -- /opt/vllm/bin/python -m bench.compression_eval \\
      --model <dir> --dataset eval/dataset/eval_ood_1000.jsonl --tag ood1000-<name>
"""
from __future__ import annotations

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "eval" / "dataset" / "eval_ood_1000.jsonl"

CITIES = ["杭州", "南京", "成都", "武汉", "西安", "苏州", "青岛", "长沙", "合肥", "福州"]
SURNAMES = ["赵磊", "钱敏", "孙悦", "李强", "周婷", "吴昊", "郑爽", "王磊"]


def arith_ood(rng: random.Random, n: int) -> list[dict]:
    """Six new phrasings; none of them appears in the training generators."""
    out = []
    simple = lambda c: 1  # noqa: E731
    templates = [
        ("story", "小明有 {a} 块糖，又买了 {b} 块，现在一共有多少块？只给数字。"),
        ("question", "{a} 加 {b} 等于多少？不要解释。"),
        ("english", "What is {a} plus {b}? Answer with the number only."),
        ("bracket", "【计算题】{a} + {b} = ____（直接写结果）"),
        ("verb", "请把 {a} 和 {b} 相加，输出结果数字。"),
        ("bill", "账单第一项 {a} 元，第二项 {b} 元，合计多少元？只写数字。"),
    ]
    for i in range(n):
        name, tpl = templates[i % len(templates)]
        a, b = rng.randint(100, 999), rng.randint(100, 999)
        out.append({"id": f"ood-arith-{i}", "cat": "arith", "judge": "exact",
                    "prompt": tpl.format(a=a, b=b), "answer": str(a + b),
                    "family": f"ood-{name}"})
    return out


def extract_ood(rng: random.Random, n: int) -> list[dict]:
    templates = [
        ("amount", "报销单：{who}提交，金额 {amt} 元，用途为差旅。请只输出金额数字。"),
        ("english", "Extract the order id from: order {oid} was placed by {who}. Output the id only."),
        ("multi", "记录一：编号 {oid}。记录二：金额 {amt} 元。请问编号是多少？只回答编号。"),
        ("reverse", "在「{who} 的工号是 {oid}」这句话里，工号是什么？只给编号。"),
    ]
    out = []
    for i in range(n):
        name, tpl = templates[i % len(templates)]
        oid = f"E{rng.randint(10000, 99999)}"
        amt = rng.randint(100, 9999)
        who = rng.choice(SURNAMES)
        gold = str(amt) if name == "amount" else oid
        out.append({"id": f"ood-extract-{i}", "cat": "extract", "judge": "exact",
                    "prompt": tpl.format(who=who, oid=oid, amt=amt), "answer": gold,
                    "family": f"ood-{name}"})
    return out


def format_ood(rng: random.Random, n: int) -> list[dict]:
    """Same required keys as training (so the judge applies), new instruction style."""
    templates = [
        ("table", "把下面一行表格转成 JSON（键：city, population_million, is_coastal）："
                  "{city} | {pop} | {coast}"),
        ("english", "Convert to a JSON object with keys city, population_million, is_coastal: "
                    "{city} has about {pop} million residents and is {coast_en}."),
        ("strict", "输出 JSON，字段只能是 city/population_million/is_coastal，值来自："
                   "{city}，常住人口约 {pop} 百万，{coast}。"),
        ("numbered", "1) 城市：{city} 2) 人口：{pop} 百万 3) 是否临海：{coast}。"
                     "把这三条整理成 JSON（键同上）。"),
    ]
    out = []
    for i in range(n):
        name, tpl = templates[i % len(templates)]
        city = rng.choice(CITIES)
        pop = round(rng.uniform(5, 25), 1)
        coastal = rng.random() < 0.5
        out.append({
            "id": f"ood-format-{i}", "cat": "format", "judge": "json",
            "prompt": tpl.format(city=city, pop=pop,
                                 coast="临海" if coastal else "不临海",
                                 coast_en="coastal" if coastal else "not coastal"),
            "answer": json.dumps({"city": city, "population_million": pop,
                                  "is_coastal": coastal}, ensure_ascii=False),
            "family": f"ood-{name}"})
    return out


def longctx_ood(rng: random.Random, n: int) -> list[dict]:
    filler = ("机房运维手册规定：巡检需记录温度、风扇转速与显存占用；"
              "异常时先降载再排查，禁止直接重启服务。")
    templates = [
        ("buried", "背景资料：{ctx}\n请找出编号 {key} 对应的序列号，只回答序列号。"),
        ("list", "设备清单如下：{ctx}\n问题：{key} 的序列号是什么？只给序列号。"),
        ("qa", "{ctx}\n问：编号 {key} 的设备序列号？答："),
    ]
    out = []
    for i in range(n):
        name, tpl = templates[i % len(templates)]
        key = f"K{rng.randint(100, 999)}"
        sn = f"SN-{rng.randint(10000, 99999)}"
        others = [f"编号 K{rng.randint(100, 999)} 的序列号是 SN-{rng.randint(10000, 99999)}。"
                  for _ in range(6)]
        ctx = filler * 3 + " ".join(others) + f" 编号 {key} 的序列号是 {sn}。" + filler * 2
        out.append({"id": f"ood-longctx-{i}", "cat": "longctx", "judge": "exact",
                    "prompt": tpl.format(ctx=ctx, key=key), "answer": sn,
                    "family": f"ood-{name}"})
    return out


def main() -> None:
    rng = random.Random(20261123)
    items = (arith_ood(rng, 300) + extract_ood(rng, 250)
             + format_ood(rng, 250) + longctx_ood(rng, 200))
    rng.shuffle(items)
    with OUT.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    fams = sorted({i["family"] for i in items})
    print(f"[write] {OUT}  ({len(items)} items, {len(fams)} template families)")
    print("families:", ", ".join(fams))


if __name__ == "__main__":
    main()
