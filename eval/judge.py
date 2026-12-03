"""Answer judging, isolated from the HTTP client.

Keeping this dependency-free matters: the local compression experiments
(pruning / distillation) run inside the WSL torch environment, which has no
httpx, and they must use exactly the same judge as the HTTP evaluation.
"""
from __future__ import annotations

import json
import re
import unicodedata


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).strip().lower()
    s = re.sub(r"[\s，。、；：！？“”‘’（）()\[\]{}<>《》\"'`~!@#$%^&*_+=|\\/?,.:;-]+", "", s)
    return s


def parse_choice(text: str) -> str | None:
    m = re.search(r"\b([ABCD])\b", text.upper())
    if m:
        return m.group(1)
    m = re.search(r"([ABCD])", text.upper())
    return m.group(1) if m else None


def parse_json_obj(text: str) -> dict | None:
    t = text.strip()
    t = re.sub(r"^```(?:json)?", "", t).strip()
    t = re.sub(r"```$", "", t).strip()
    try:
        obj = json.loads(t)
        return obj if isinstance(obj, dict) else None
    except Exception:
        m = re.search(r"\{.*\}", t, re.S)
        if not m:
            return None
        try:
            return json.loads(m.group(0))
        except Exception:
            return None


def judge(item: dict, text: str) -> tuple[bool, str]:
    kind = item["judge"]
    if kind == "choice":
        pred = parse_choice(text)
        return pred == item["answer"], str(pred)
    if kind == "json":
        obj = parse_json_obj(text)
        if obj is None:
            return False, "<invalid json>"
        want = item["answer"]
        ok = set(obj) == set(want)
        if ok:
            for k, v in want.items():
                got = obj.get(k)
                if isinstance(v, str):
                    ok = ok and isinstance(got, str) and norm(got) == norm(v)
                elif isinstance(v, (int, float)):
                    try:
                        ok = ok and abs(float(got) - float(v)) < 0.05
                    except Exception:
                        ok = False
                elif isinstance(v, bool):
                    ok = ok and (got is v or str(got).lower() == str(v).lower())
        return ok, json.dumps(obj, ensure_ascii=False)[:120]
    want = norm(item["answer"])
    got = norm(text)
    if got == want:
        return True, got
    if want and (got.startswith(want) or got.endswith(want)) and len(got) <= len(want) * 3:
        return True, got
    return False, got[:120]
