"""Query Prometheus for the live run and draw the SLO panel.

The point is to prove the metrics pipeline end-to-end: gateway -> Prometheus
scrape -> PromQL -> numbers in the report. Grafana is provisioned from the same
Prometheus datasource (verified through its API), but its image renderer plugin
is not installed here, so the figure is drawn from the identical PromQL results.

  python -m report.slo_live
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import httpx
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = ROOT / "results" / "slo_live_series.json"
OUT_FIG = ROOT / "results" / "figures" / "fig_slo_live.png"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["savefig.bbox"] = "tight"

QUERIES = {
    "ttft_p95_ms": '1000 * histogram_quantile(0.95, sum(rate(llm_ttft_seconds_bucket[30s])) by (le))',
    "req_per_s": 'sum(rate(llm_requests_total{status="ok"}[30s]))',
    "queue_depth": 'max(llm_queue_depth)',
    "rejected_per_s": 'sum(rate(llm_rejected_total[30s]))',
}


def query_range(prom: str, expr: str, start: float, end: float, step: int = 2):
    r = httpx.get(f"{prom}/api/v1/query_range",
                  params={"query": expr, "start": start, "end": end, "step": step},
                  timeout=20.0, trust_env=False)
    r.raise_for_status()
    data = r.json()["data"]["result"]
    if not data:
        return []
    return [(float(t), float(v)) for t, v in data[0]["values"]]


def main() -> None:
    prom = "http://127.0.0.1:9090"
    end = time.time()
    start = end - 420
    series = {k: query_range(prom, q, start, end) for k, q in QUERIES.items()}
    if not any(series.values()):
        print("no data from Prometheus")
        return

    OUT_JSON.write_text(json.dumps(
        {k: [[round(t, 1), round(v, 4)] for t, v in vs] for k, vs in series.items()},
        ensure_ascii=False), encoding="utf-8")

    fig, axes = plt.subplots(2, 2, figsize=(10.4, 6.0))
    def plot(ax, key, title, color, ylabel, scale=1.0):
        pts = series.get(key) or []
        if not pts:
            ax.set_visible(False)
            return
        xs = [(t - start) for t, _ in pts]
        ys = [v * scale for _, v in pts]
        ax.plot(xs, ys, color=color, lw=1.6)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("自采样起 (s)", fontsize=8)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=7)

    plot(axes[0][0], "ttft_p95_ms", "TTFT p95 (ms)，来自 Prometheus 直方图", "#d64545", "ms")
    plot(axes[0][1], "req_per_s", "成功请求 / 秒", "#2f6fed", "req/s")
    plot(axes[1][0], "queue_depth", "准入队列深度", "#9aa5b1", "requests")
    plot(axes[1][1], "rejected_per_s", "被 429 拒绝 / 秒", "#e69138", "req/s")

    fig.suptitle("网关实测：稳态 → 饱和 → 突发（Prometheus 抓取，2 s 步长）", fontsize=10)
    fig.tight_layout()
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG)
    plt.close(fig)

    print(f"[write] {OUT_JSON}")
    print(f"[write] {OUT_FIG}")
    for k, vs in series.items():
        if vs:
            vals = [v for _, v in vs]
            print(f"  {k:<15} n={len(vals):<4} max={max(vals):.3f}  last={vals[-1]:.3f}")


if __name__ == "__main__":
    main()
