"""Build a synthetic "new knowledge" dataset for SFT experiments.

Design: 12 fictional devices (QX-100..QX-111), 5 attributes each. The split is by
*entity* and by *question phrasing*:

  train            entities 0-7, phrasings 0-3
  test_seen_para   entities 0-7, phrasings 4-5   -> tests recall under rephrasing
  test_unseen_ent  entities 8-11, phrasings 0-1  -> tests generalisation to new facts

If SFT only moves `test_seen_para` and leaves `test_unseen_ent` at zero, then the
model memorised a lookup table rather than learning a rule — which is the honest
description of what small-scale SFT does to a 1.5B model.

  python -m bench.build_sft_data
"""
from __future__ import annotations

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "eval" / "dataset" / "sft_facts"

ATTRS = ["额定功率", "保修年限", "工作温度上限", "整机重量", "防护等级"]

DEVICES = [
    # model, power kW, warranty y, temp C, weight kg, IP
    ("QX-100", "12", "3", "45", "8.5", "IP54"),
    ("QX-101", "18", "2", "50", "11.2", "IP55"),
    ("QX-102", "7.5", "4", "40", "6.1", "IP54"),
    ("QX-103", "22", "3", "55", "14.8", "IP56"),
    ("QX-104", "9", "5", "42", "7.3", "IP54"),
    ("QX-105", "30", "2", "60", "19.5", "IP57"),
    ("QX-106", "5.5", "4", "38", "4.9", "IP53"),
    ("QX-107", "15", "3", "48", "10.4", "IP55"),
    ("QX-108", "25", "2", "58", "16.7", "IP56"),
    ("QX-109", "11", "5", "44", "8.0", "IP54"),
    ("QX-110", "36", "3", "62", "23.4", "IP57"),
    ("QX-111", "4", "4", "36", "3.8", "IP53"),
]

TEMPLATES = [
    "{dev} 的{attr}是多少？",
    "请告诉我 {dev} 的{attr}。",
    "{dev} 型号的{attr}？",
    "关于 {dev}，它的{attr}是什么？",
    "我想了解一下 {dev} 的{attr}，请直接回答。",
    "麻烦确认一下：{dev} 的{attr}等于多少？",
]

UNITS = {"额定功率": "kW", "保修年限": "年", "工作温度上限": "℃", "整机重量": "kg", "防护等级": ""}


def answer(dev_idx: int, attr_idx: int) -> str:
    v = DEVICES[dev_idx][1 + attr_idx]
    unit = UNITS[ATTRS[attr_idx]]
    return f"{v}{unit}" if unit else v


def item(dev_idx: int, attr_idx: int, tpl_idx: int) -> dict:
    q = TEMPLATES[tpl_idx].format(dev=DEVICES[dev_idx][0], attr=ATTRS[attr_idx])
    return {
        "prompt": q,
        "answer": answer(dev_idx, attr_idx),
        "device": DEVICES[dev_idx][0],
        "attr": ATTRS[attr_idx],
        "template": tpl_idx,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    train, seen, unseen = [], [], []
    for d in range(8):
        for a in range(len(ATTRS)):
            for t in range(4):
                train.append(item(d, a, t))
            for t in (4, 5):
                seen.append(item(d, a, t))
    for d in range(8, 12):
        for a in range(len(ATTRS)):
            for t in (0, 1):
                unseen.append(item(d, a, t))

    rng = random.Random(7)
    rng.shuffle(train)

    for name, rows in (("train", train), ("test_seen_para", seen), ("test_unseen_ent", unseen)):
        p = OUT / f"{name}.jsonl"
        with p.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[write] {p}  n={len(rows)}")


if __name__ == "__main__":
    main()
