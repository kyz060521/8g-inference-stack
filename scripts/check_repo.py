"""零依赖仓库自检：语法、JSON/JSONL 可解析、无 BOM、无绝对路径。

用法：python scripts/check_repo.py
退出码 0 表示通过；非 0 时打印失败项，便于 CI 门禁。
"""

from __future__ import annotations

import ast
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", ".venv", "venv", "models", "ollama_models", "out", "logs", "upload", "_scratch"}
ABS_PATH_MARKERS = ("C:\\Users", "D:\\", "/Users/")
SKIP_FILES = {"scripts/check_repo.py"}
TEXT_SUFFIX = {".md", ".py", ".json", ".txt", ".yaml", ".yml", ".toml", ".cfg", ".sh", ".csv"}


def tracked_files() -> list[pathlib.Path] | None:
    """优先用 git ls-files，只检查会被发布的文件；无 git 时回退到全盘扫描。"""
    try:
        out = subprocess.run(
            ["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True
        ).stdout
        names = [n for n in out.decode("utf-8", "replace").split("\0") if n]
        return [ROOT / n for n in names]
    except (OSError, subprocess.CalledProcessError):
        return None


def walk(suffixes: set[str]):
    tracked = tracked_files()
    if tracked is not None:
        for p in tracked:
            if p.suffix.lower() in suffixes and p.is_file():
                yield p
        return
    for p in ROOT.rglob("*"):
        if not p.is_file():
            continue
        if any(part in SKIP_DIRS for part in p.relative_to(ROOT).parts[:-1]):
            continue
        if p.suffix.lower() in suffixes:
            yield p


def main() -> int:
    errors: list[str] = []
    py = 0
    for p in walk({".py"}):
        py += 1
        src = p.read_bytes()
        if src.startswith(b"\xef\xbb\xbf"):
            errors.append(f"BOM: {p.relative_to(ROOT)}")
        try:
            ast.parse(src.decode("utf-8", errors="replace"))
        except SyntaxError as exc:
            errors.append(f"SyntaxError: {p.relative_to(ROOT)}:{exc.lineno} {exc.msg}")

    js = 0
    for p in walk({".json"}):
        js += 1
        try:
            json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"BadJSON: {p.relative_to(ROOT)}: {exc}")

    jl = 0
    for p in walk({".jsonl"}):
        jl += 1
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                json.loads(line)
            except Exception as exc:
                errors.append(f"BadJSONL: {p.relative_to(ROOT)}:{i}: {exc}")
                break

    for p in walk(TEXT_SUFFIX):
        rel = p.relative_to(ROOT).as_posix()
        if rel in SKIP_FILES:
            continue
        text = p.read_text(encoding="utf-8", errors="replace")
        for marker in ABS_PATH_MARKERS:
            if marker in text:
                errors.append(f"AbsPath({marker}): {rel}")
                break

    print(f"python={py} json={js} jsonl={jl}")
    if errors:
        print(f"FAILED: {len(errors)}")
        for e in errors[:30]:
            print(" ", e)
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
