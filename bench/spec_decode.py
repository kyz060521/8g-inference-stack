"""Speculative decoding benchmark: does the distilled 0.5B pay for itself as a draft?

Design:
  target  = Qwen2.5-1.5B-Instruct-AWQ   (1.1 GB)
  draft   = qwen25-0.5b-distill-v1      (1.0 GB, same 151936 vocab)
  k       = 0 (baseline) / 2 / 3 / 5

For each k we start a fresh vLLM server (the engine cannot switch spec config at
runtime), warm up, measure c=1/4/8 with forced 64 output tokens (5 reps, median),
then read `vllm:spec_decode_num_accepted_tokens_total` and
`..._num_draft_tokens_total` from /metrics to compute the acceptance rate.

The interesting number is not the c=1 speedup: it is **where the crossover is**,
because the draft pass is wasted work whenever the target would have batched it
for free.

  wsl -d vllm -- /opt/vllm/bin/python -m bench.spec_decode
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.stability import one_round, clock  # noqa: E402

OUT = ROOT / "results" / "tables" / "spec_decode.json"
PY = "/opt/vllm/bin/python"


def start_server(port: int, target: str, draft: str | None, k: int,
                 max_len: int, gpu_util: float, log: Path) -> subprocess.Popen:
    cmd = [PY, "-m", "vllm.entrypoints.openai.api_server",
           "--model", target, "--served-model-name", "target",
           "--port", str(port), "--max-model-len", str(max_len),
           "--gpu-memory-utilization", str(gpu_util), "--swap-space", "1",
           "--disable-log-requests"]
    if draft:
        cmd += ["--speculative-model", draft, "--num-speculative-tokens", str(k)]
    env = dict(os.environ, TMPDIR="/tmp")
    return subprocess.Popen(cmd, stdout=log.open("w"), stderr=subprocess.STDOUT,
                            env=env, start_new_session=True)


def wait_health(port: int, timeout: int = 420) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            r = httpx.get(f"http://127.0.0.1:{port}/health", timeout=2, trust_env=False)
            if r.status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(3)
    return False


def scrape(port: int) -> dict:
    try:
        txt = httpx.get(f"http://127.0.0.1:{port}/metrics", timeout=10, trust_env=False).text
    except Exception:
        return {}
    out = {}
    for line in txt.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        if "spec_decode" in line:
            name = line.split("{")[0].split(" ")[0].strip()
            try:
                out[name] = float(line.rsplit(" ", 1)[1])
            except ValueError:
                pass
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default=str(ROOT / "models/qwen2.5-1.5b-instruct-awq"))
    ap.add_argument("--draft", default="./release/qwen25-0.5b-distill-v1/model")
    ap.add_argument("--ks", type=int, nargs="+", default=[0, 2, 3, 5])
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 8])
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--gpu-util", type=float, default=0.90)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    results = {}
    port = 8100
    for k in args.ks:
        tag = "baseline" if k == 0 else f"k{k}"
        log = ROOT / "logs" / f"spec_{tag}.log"
        log.parent.mkdir(exist_ok=True)
        print(f"=== launching {tag} ===", flush=True)
        proc = start_server(port, args.target, None if k == 0 else args.draft, k,
                            args.max_len, args.gpu_util, log)
        try:
            if not wait_health(port):
                print(f"  !! {tag} failed to start, see {log}", flush=True)
                results[tag] = {"error": "start_failed"}
                continue
            c = httpx.Client(timeout=180, trust_env=False)
            for _ in range(6):
                c.post(f"http://127.0.0.1:{port}/v1/chat/completions", json={
                    "model": "target", "messages": [{"role": "user", "content": "1+1=?"}],
                    "max_tokens": 16, "temperature": 0})
            before = scrape(port)
            per_c = {}
            for conc in args.concurrency:
                samples = []
                for _ in range(args.reps):
                    s = one_round(c, f"http://127.0.0.1:{port}", "target", conc, args.max_tokens)
                    s["clock_mhz"] = clock()
                    samples.append(s)
                tps = sorted(x["agg_tps"] for x in samples)
                per_c[f"c{conc}"] = {
                    "tps_median": round(tps[len(tps) // 2], 1),
                    "tps_min": round(tps[0], 1), "tps_max": round(tps[-1], 1),
                    "clocks": [x["clock_mhz"] for x in samples],
                }
                print(f"  c={conc}: {per_c[f'c{conc}']['tps_median']} tok/s "
                      f"[{per_c[f'c{conc}']['tps_min']}–{per_c[f'c{conc}']['tps_max']}]", flush=True)
            after = scrape(port)
            acc = {}
            for key in ("vllm:spec_decode_num_accepted_tokens_total",
                        "vllm:spec_decode_num_draft_tokens_total",
                        "vllm:spec_decode_num_emitted_tokens_total"):
                if key in after:
                    acc[key] = after[key] - before.get(key, 0)
            a = acc.get("vllm:spec_decode_num_accepted_tokens_total")
            d = acc.get("vllm:spec_decode_num_draft_tokens_total")
            results[tag] = {
                "k": k, "concurrency": per_c,
                "spec_counters": acc,
                "acceptance_rate": round(a / d, 3) if (a and d) else None,
                "mean_accepted_per_step": round(a / (d / k), 2) if (a and d and k) else None,
            }
            print(f"  acceptance {results[tag]['acceptance_rate']}  "
                  f"mean accepted/step {results[tag]['mean_accepted_per_step']}", flush=True)
        finally:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except Exception:
                pass
            time.sleep(5)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != 'concurrency'}
                      for k, v in results.items()}, ensure_ascii=False, indent=2))
    print(f"[write] {out_path}")


if __name__ == "__main__":
    main()
