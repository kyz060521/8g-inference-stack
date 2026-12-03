"""Run several plans back-to-back, isolating failures.

Boundary experiments (OOM at 8 slots x 4k ctx, 32k context with f16 KV) are
*expected* to fail; a batch runner must record that as a result rather than
aborting the rest of the queue.

  python -m bench.batch bench/plans/sweep_np8_ctx2048.json ...
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

from .config import RESULTS_TABLES


def main(plans: list[str]) -> int:
    RESULTS_TABLES.mkdir(parents=True, exist_ok=True)
    status = []
    for plan in plans:
        t0 = time.time()
        print(f"\n===== {Path(plan).name} =====", flush=True)
        proc = subprocess.run(
            [sys.executable, "-u", "-m", "bench.cli", "run", "--plan", plan],
            capture_output=True,
        )
        out = (proc.stdout or b"").decode("utf-8", errors="replace")
        err = (proc.stderr or b"").decode("utf-8", errors="replace")
        tail = "\n".join(out.strip().splitlines()[-6:])
        print(tail)
        if proc.returncode != 0:
            print("[stderr tail]", "\n".join(err.strip().splitlines()[-6:]))
        status.append({
            "plan": Path(plan).stem,
            "returncode": proc.returncode,
            "ok": proc.returncode == 0,
            "elapsed_s": round(time.time() - t0, 1),
            "stdout_tail": tail,
            "stderr_tail": err.strip().splitlines()[-3:],
        })

    out_path = RESULTS_TABLES / "batch_status.json"
    out_path.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[write] {out_path}")
    for s in status:
        print(f"  {'OK  ' if s['ok'] else 'FAIL'} {s['plan']:<24} {s['elapsed_s']:>6.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
