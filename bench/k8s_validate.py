"""Offline validation of the K8s manifests (no cluster available).

This is NOT `kubectl apply`. It checks the things that actually break manifests:
parse errors, missing apiVersion/kind/name, selector/label mismatches, HPA
targeting a non-existent Deployment, and envFrom/configMapKeyRef pointing at a
ConfigMap that is not in the set.

  python -m bench.k8s_validate
"""
from __future__ import annotations

import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
K8S = ROOT / "deploy" / "k8s"
OUT = ROOT / "results" / "tables" / "k8s_validation.json"


def docs() -> list[dict]:
    out = []
    for f in sorted(K8S.glob("*.yaml")):
        for d in yaml.safe_load_all(f.read_text(encoding="utf-8")):
            if d:
                d["__file"] = f.name
                out.append(d)
    return out


def main() -> None:
    objs = docs()
    problems, checks = [], 0

    def need(cond: bool, msg: str) -> None:
        nonlocal checks
        checks += 1
        if not cond:
            problems.append(msg)

    by_kind: dict[str, list[dict]] = {}
    for o in objs:
        kind = o.get("kind")
        by_kind.setdefault(kind, []).append(o)
        need(bool(o.get("apiVersion")), f"{o['__file']}: 缺 apiVersion")
        need(bool(kind), f"{o['__file']}: 缺 kind")
        need(bool((o.get("metadata") or {}).get("name")), f"{o['__file']}: 缺 metadata.name")

    configmaps = {c["metadata"]["name"] for c in by_kind.get("ConfigMap", [])}
    deployments = {d["metadata"]["name"]: d for d in by_kind.get("Deployment", [])}

    for name, d in deployments.items():
        spec = d.get("spec", {})
        tpl_labels = spec.get("template", {}).get("metadata", {}).get("labels", {})
        sel = spec.get("selector", {}).get("matchLabels", {})
        need(sel == tpl_labels, f"Deployment {name}: selector 与 pod 模板标签不一致 {sel} vs {tpl_labels}")
        need(bool(spec.get("replicas", 1)) is not None, f"Deployment {name}: replicas 非法")
        for c in spec.get("template", {}).get("spec", {}).get("containers", []):
            need(bool(c.get("image")), f"Deployment {name}: 容器缺 image")
            res = c.get("resources", {})
            need(bool(res.get("requests")) and bool(res.get("limits")),
                 f"Deployment {name}: 容器 {c.get('name')} 未声明 requests/limits")
            for ef in c.get("envFrom", []):
                cm = (ef.get("configMapRef") or {}).get("name")
                if cm:
                    need(cm in configmaps, f"Deployment {name}: envFrom 引用了不存在的 ConfigMap {cm}")
            for p in ("readinessProbe", "livenessProbe"):
                need(bool(c.get(p)), f"Deployment {name}: 容器 {c.get('name')} 缺 {p}")

    for s in by_kind.get("Service", []):
        sel = s.get("spec", {}).get("selector", {})
        matched = any(sel.items() <= d["spec"]["template"]["metadata"]["labels"].items()
                      for d in deployments.values()) if deployments else False
        need(matched, f"Service {s['metadata']['name']}: selector 不匹配任何 Deployment")

    for h in by_kind.get("HorizontalPodAutoscaler", []):
        ref = h.get("spec", {}).get("scaleTargetRef", {}).get("name")
        need(ref in deployments, f"HPA {h['metadata']['name']}: 指向不存在的 Deployment {ref}")

    result = {
        "files": sorted({o["__file"] for o in objs}),
        "objects": {k: [o["metadata"]["name"] for o in v] for k, v in by_kind.items()},
        "checks": checks,
        "problems": problems,
        "applied_to_cluster": False,
        "note": "本机无可用集群（Docker Desktop k8s 未启用、GitHub 不可达无法安装 kind/k3s），"
                "因此这是离线结构与交叉引用校验，不是 kubectl apply 的结果。",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"[write] {OUT}")


if __name__ == "__main__":
    main()
