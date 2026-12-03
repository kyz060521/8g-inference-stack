"""Command line entry point.

  python -m bench.cli env                     # environment snapshot -> results/env.json
  python -m bench.cli kv                      # KV-cache sizing table for the registry
  python -m bench.cli models                  # build ollama models from local GGUF files
  python -m bench.cli run --plan bench/plans/baseline.json
  python -m bench.cli summary                 # raw jsonl -> results/tables/*.csv
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import httpx

from . import models as registry
from .config import (
    MODELS_DIR, OLLAMA_BIN, RESULTS_RAW, RESULTS_TABLES, TOKENIZER_PATH,
    ensure_dirs, load_json,
)
from .env_probe import probe
from .http import get as http_get
from .promptgen import PromptBuilder
from .runner import BenchSession, Cell, write_raw
from .serverctl import OllamaServer


def cmd_env(_: argparse.Namespace) -> None:
    print(json.dumps(probe(), ensure_ascii=False, indent=2))


def cmd_kv(_: argparse.Namespace) -> None:
    print(f"{'model':<18}{'layers':>7}{'kv_heads':>9}{'KiB/token':>11}"
          f"{'4k GB':>8}{'8k GB':>8}{'32k GB':>9}")
    for m in registry.MODELS.values():
        print(f"{m.id:<18}{m.layers:>7}{m.kv_heads:>9}{m.kv_kib_per_token:>11.1f}"
              f"{m.kv_gb(4096)/1e3:>8.3f}{m.kv_gb(8192)/1e3:>8.3f}{m.kv_gb(32768)/1e3:>9.3f}")


def cmd_models(args: argparse.Namespace) -> None:
    """Turn local .gguf files into ollama models inside the bench model store.

    The 7B weights already live in the user's store on D:; re-creating the model
    copies the blob into our own store so that experiments never depend on (or
    mutate) the store the desktop app owns.
    """
    seven_blob = Path(
        "D:/ollama/models/blobs/sha256-2bada8a7450677000f678be90653b85d364de7db25eb5ea54136ada5f3933730"
    )
    cfg: dict[str, tuple[Path | None, int]] = {
        "qwen25-7b-q4km": (seven_blob if seven_blob.exists() else None, 4096),
        "qwen25-15b-fp16": (MODELS_DIR / "qwen2.5-1.5b-instruct-fp16.gguf", 4096),
        "qwen25-15b-q8": (MODELS_DIR / "qwen2.5-1.5b-instruct-q8_0.gguf", 4096),
        "qwen25-15b-q4km": (MODELS_DIR / "qwen2.5-1.5b-instruct-q4_k_m.gguf", 4096),
    }
    server = OllamaServer(port=args.port, name="modelbuild")
    server.start()
    try:
        for tag, (gguf, ctx) in cfg.items():
            target = args.tag_prefix + tag
            if gguf is None or not gguf.exists():
                print(f"[skip] {tag}: weight file not found")
                continue
            mf = MODELS_DIR / f"Modelfile.{tag}"
            mf.write_text(
                f"FROM {gguf}\n"
                f"PARAMETER num_ctx {ctx}\n"
                f"PARAMETER temperature 0\n"
                f"PARAMETER stop <|im_end|>\n",
                encoding="utf-8",
            )
            env = os.environ.copy()
            env["OLLAMA_HOST"] = server.base_url
            env["OLLAMA_MODELS"] = str(server.models_dir)
            r = subprocess.run(
                [str(OLLAMA_BIN), "create", target, "-f", str(mf)],
                env=env, capture_output=True,
            )
            out = (r.stdout or b"").decode("utf-8", errors="replace").strip()
            err = (r.stderr or b"").decode("utf-8", errors="replace").strip()
            tail = "\n".join((out or err).splitlines()[-6:])
            print(f"[{'ok' if r.returncode == 0 else 'fail'}] {target} {tail}")
        print("\nmodels in bench store:")
        print(http_get(f"{server.base_url}/api/tags", timeout=30).text[:2000])
    finally:
        server.stop()


def _median(vals: list[float]) -> float:
    clean = [v for v in vals if v == v]
    return statistics.median(clean) if clean else float("nan")


def cmd_run(args: argparse.Namespace) -> None:
    ensure_dirs()
    plan = load_json(Path(args.plan))
    name = plan["name"]
    srv_cfg = plan.get("server", {})
    backend = args.backend or plan.get("backend", "ollama")
    repeat = int(args.repeat or plan.get("repeat", 3))
    cells = [Cell.from_dict(c) for c in plan["cells"]]

    builder = PromptBuilder(Path(args.tokenizer) if args.tokenizer else TOKENIZER_PATH)

    own_server = (not args.base_url) and backend == "ollama"
    server: OllamaServer | None = None
    base_url = args.base_url or f"http://127.0.0.1:{srv_cfg.get('port', 11500)}"
    if own_server:
        server = OllamaServer(
            port=int(args.port or srv_cfg.get("port", 11500)),
            env=srv_cfg.get("env", {}),
            name=f"{name}",
        )
        server.start()
        base_url = server.base_url
        print(f"[server] {base_url} env={srv_cfg.get('env', {})} log={server.log_path}")
    else:
        print(f"[backend] {backend} -> {base_url}")

    raw_path = RESULTS_RAW / f"{name}_{time.strftime('%Y%m%d_%H%M%S')}.jsonl"
    session = BenchSession(
        base_url=base_url, builder=builder, plan_name=name,
        repeat=repeat, backend=backend,
    )
    rows: list[dict] = []
    overheads: dict[str, int] = {}
    try:
        if server is not None:
            for mid in sorted({c.model_id for c in cells}):
                tag = registry.OLLAMA_TAGS.get(mid, mid)
                ctx = max(c.num_ctx for c in cells if c.model_id == mid)
                print(f"[preload] {tag} ctx={ctx}")
                info = server.preload(tag, num_ctx=ctx)
                overheads[tag] = server.template_tokens(tag, num_ctx=ctx)
                print(f"[calibrate] {tag} template_tokens={overheads[tag]} "
                      f"(load {int(info.get('load_duration', 0) or 0)/1e6:.0f}ms)")

        for rep in range(repeat):
            for cell in cells:
                is_ollama = backend == "ollama"
                tag = registry.OLLAMA_TAGS.get(cell.model_id, cell.model_id) if is_ollama else cell.model_id
                quant = registry.MODELS[cell.model_id].quant if cell.model_id in registry.MODELS else plan.get("quant", "")
                session.template_overhead = overheads.get(tag, session.template_overhead)
                if server is not None and not args.no_reset:
                    # Ollama 0.40 keeps one KV cache entry per distinct prompt
                    # (~120 MiB at 2k tokens). Unique prompts therefore bloat the
                    # cache and the server starts thrashing. Dropping the model
                    # between cells resets that state; the 5 s reload is outside
                    # the timed window.
                    server.unload(tag)
                    time.sleep(0.3)
                    server.preload(tag, num_ctx=cell.num_ctx)
                cell_tagged = Cell(**{**cell.__dict__, "model_id": tag})
                res = asyncio.run(session.measure(cell_tagged, quant, rep))
                row = res.aggregate.to_row()
                row["repeat"] = rep
                row["model_id"] = cell.model_id
                row["name"] = name
                rows.append(row)
                write_raw(raw_path, res.records)
                print(f"[{rep}] {cell.model_id} in={cell.input_tokens} out={cell.output_tokens} "
                      f"c={cell.concurrency} ttft_p50={row['ttft_p50_ms']}ms "
                      f"tpot_p50={row['tpot_p50_ms']}ms agg={row['agg_output_tps']}tok/s "
                      f"vram={row['vram_peak_mib']}MiB")
    finally:
        if server is not None:
            log_lines = server.log_excerpt()
            if log_lines:
                (RESULTS_RAW / f"{name}_serverlog.txt").write_text(
                    "\n".join(log_lines), encoding="utf-8"
                )
            server.stop()

    # per-cell median across repeats
    grouped: dict[tuple, list[dict]] = {}
    for r in rows:
        key = (r["model_id"], r["in_tok_target"], r["out_tok"], r["concurrency"],
               r.get("num_ctx", 4096), r.get("mode", "unique"))
        grouped.setdefault(key, []).append(r)

    merged: list[dict] = []
    for key, rs in grouped.items():
        base = dict(rs[0])
        for col, val in list(base.items()):
            if isinstance(val, (int, float)) and col not in ("in_tok_target", "out_tok", "concurrency"):
                base[col] = _median([float(r[col]) for r in rs])
        base["repeat"] = "median"
        merged.append(base)

    out_csv = RESULTS_TABLES / f"{name}.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(merged[0].keys()))
        w.writeheader()
        for r in sorted(merged, key=lambda x: (x["model"], x["in_tok_target"], x["concurrency"])):
            w.writerow(r)
    print(f"\n[write] {out_csv}")


def cmd_summary(args: argparse.Namespace) -> None:
    files = sorted(RESULTS_RAW.glob("*.jsonl"))
    if not files:
        print("no raw results")
        return
    for fp in files:
        print(f"{fp.name}: {sum(1 for _ in fp.open(encoding='utf-8'))} records")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="bench")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("env").set_defaults(func=cmd_env)
    sub.add_parser("kv").set_defaults(func=cmd_kv)
    sub.add_parser("summary").set_defaults(func=cmd_summary)

    pm = sub.add_parser("models")
    pm.add_argument("--port", type=int, default=11600)
    pm.add_argument("--tag-prefix", default="")
    pm.set_defaults(func=cmd_models)

    pr = sub.add_parser("run")
    pr.add_argument("--plan", required=True)
    pr.add_argument("--port", type=int, default=0)
    pr.add_argument("--repeat", type=int, default=0)
    pr.add_argument("--base-url", default=None)
    pr.add_argument("--backend", default=None, choices=["ollama", "openai"])
    pr.add_argument("--no-reset", action="store_true",
                    help="keep the model loaded between cells (faster, but prompt cache carries over)")
    pr.add_argument("--tokenizer", default=None)
    pr.set_defaults(func=cmd_run)

    args = p.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
