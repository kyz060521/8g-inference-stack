"""Split the mixed-workload runs by prompt length and compare chunked prefill.

A mixed cell (1/3 long prompts, 2/3 short) is useless as a single aggregate: the
question is whether long prefills block the decode of short requests. So we read
the raw per-request records and bucket by the prompt length that was actually
planned, then report TTFT and inter-token latency per bucket.

  python -m report.chunked_analysis
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"
TABLES = ROOT / "results" / "tables"
FIGS = ROOT / "results" / "figures"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["savefig.bbox"] = "tight"


def pct(xs: list[float], q: float) -> float:
    if not xs:
        return float("nan")
    xs = sorted(xs)
    pos = (len(xs) - 1) * q / 100
    lo, hi = int(pos), min(int(pos) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def load(tag: str) -> list[dict]:
    files = sorted(RAW.glob(f"{tag}_*.jsonl"))
    recs: list[dict] = []
    for f in files:
        for line in f.open(encoding="utf-8"):
            recs.append(json.loads(line))
    return recs


def bucket(rec: dict) -> str:
    planned = rec.get("planned_in") or rec.get("in_target") or 0
    return "long(1536)" if int(planned) >= 1000 else "short(128)"


def summarise(tag: str, label: str) -> list[dict]:
    recs = [r for r in load(tag) if r.get("ok") and r.get("ttft_ms") is not None]
    out = []
    for name in ("short(128)", "long(1536)"):
        rs = [r for r in recs if bucket(r) == name]
        if not rs:
            continue
        ttft = [float(r["ttft_ms"]) for r in rs]
        itls = [sum(r["itl_ms"]) / len(r["itl_ms"]) for r in rs if r.get("itl_ms")]
        out.append({
            "config": label,
            "bucket": name,
            "n": len(rs),
            "ttft_p50_ms": round(pct(ttft, 50), 1),
            "ttft_p95_ms": round(pct(ttft, 95), 1),
            "itl_p50_ms": round(pct(itls, 50), 2) if itls else "",
            "itl_p95_ms": round(pct(itls, 95), 2) if itls else "",
        })
    return out


def plot(rows: list[dict]) -> None:
    if not rows:
        return
    configs = ["chunk off", "chunk on"]
    buckets = ["short(128)", "long(1536)"]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.6))
    for ax, metric, title in ((axes[0], "ttft_p95_ms", "TTFT p95 (ms)"),
                              (axes[1], "itl_p95_ms", "ITL p95 (ms)")):
        width = 0.35
        for i, b in enumerate(buckets):
            vals = []
            for c in configs:
                v = next((float(r[metric]) for r in rows
                          if r["config"] == c and r["bucket"] == b and r[metric] != ""), float("nan"))
                vals.append(v)
            xs = [j + (i - 0.5) * width for j in range(len(configs))]
            ax.bar(xs, vals, width=width, label=b,
                   color=["#c9d6f5", "#2f6fed"][i])
            for x, v in zip(xs, vals):
                if v == v:
                    ax.text(x, v, f"{v:.0f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(range(len(configs)))
        ax.set_xticklabels(configs)
        ax.set_title(title)
        ax.grid(alpha=0.3, axis="y")
        ax.legend(fontsize=8)
    fig.suptitle("长短混合负载下 chunked prefill 的作用（vLLM 0.6.6，并发 6）", fontsize=9)
    fig.tight_layout()
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / "fig_chunked_prefill.png")
    plt.close(fig)


def main() -> None:
    rows = summarise("vllm_chunk_off", "chunk off") + summarise("vllm_chunk_on", "chunk on")
    if not rows:
        print("no chunked-prefill raw data")
        return
    TABLES.mkdir(parents=True, exist_ok=True)
    out = TABLES / "chunked_prefill.csv"
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"[write] {out}")
    for r in rows:
        print(f"  {r['config']:<11}{r['bucket']:<12}n={r['n']:<4} "
              f"ttft_p50={r['ttft_p50_ms']:>8} ttft_p95={r['ttft_p95_ms']:>8} "
              f"itl_p95={r['itl_p95_ms']}")
    plot(rows)


if __name__ == "__main__":
    main()
