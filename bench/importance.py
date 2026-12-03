"""Layer importance scoring for structured (depth) pruning.

Three cheap-but-complementary signals, all measured on the *real* Qwen2.5-1.5B
with one forward pass per layer (layers are bypassed with a forward hook, so no
28 model copies are needed):

  BI      ShortGPT's block influence: 1 - cos(h_in, h_out) averaged over tokens.
          Low BI  => the layer barely changes the residual stream => redundant.
  dloss   Oracle-ish: cross-entropy increase when the layer is skipped.
          Directly measures "what breaks if I remove it".
  kl      KL(full || skipped) over the next-token distribution. More sensitive
          than loss for instruction/format behaviour (it catches distribution
          shifts that argmax accuracy hides).

Output: results/tables/layer_importance.csv (+ a figure), used to choose which
layer to drop instead of blindly truncating the tail.

  wsl -d vllm -- /opt/vllm/bin/python -m bench.importance --model models/qwen2.5-1.5b-instruct
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "tables" / "layer_importance.csv"

CALIB = (
    "推理服务的性能由请求排队、上下文预填充与逐 token 解码共同决定。预填充阶段把整段提示一次性"
    "送进注意力计算，解码阶段每生成一个 token 都要把全部权重读一遍。KV 缓存让解码不必重算历史"
    "注意力，但它随上下文长度线性膨胀。页式注意力把 KV 切成固定大小的块，用块表做逻辑到物理的"
    "映射，从而消除外部碎片。连续批处理让新请求可以立刻插入正在解码的批次。"
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, trust_remote_code=True
    ).cuda().eval()

    n_layers = model.config.num_hidden_layers
    text = (CALIB * 40)
    ids = tok(text, return_tensors="pt", truncation=True,
              max_length=args.seq * args.batch)["input_ids"][0]
    ids = ids[: (ids.numel() // args.seq) * args.seq].view(-1, args.seq).cuda()
    print(f"[calib] batch={ids.shape[0]} seq={ids.shape[1]} layers={n_layers}")

    layers = list(model.model.layers)

    with torch.no_grad():
        out = model(ids, output_hidden_states=True, use_cache=False)
        base_loss = F.cross_entropy(
            out.logits[:, :-1, :].reshape(-1, out.logits.shape[-1]),
            ids[:, 1:].reshape(-1),
        ).item()
        base_logits = out.logits[:, :-1, :].float()
        hs = out.hidden_states

    rows = []
    for i in range(n_layers):
        # BI: cosine between the layer's input and output residual streams
        a, b = hs[i].float(), hs[i + 1].float()
        cos = F.cosine_similarity(a, b, dim=-1).mean().item()
        bi = 1.0 - cos

        # skip the layer with a forward hook (output := input)
        def hook(module, inputs, output):
            if isinstance(output, tuple):
                return (inputs[0],) + tuple(output[1:])
            return inputs[0]

        h = layers[i].register_forward_hook(hook)
        try:
            with torch.no_grad():
                o2 = model(ids, use_cache=False)
                loss2 = F.cross_entropy(
                    o2.logits[:, :-1, :].reshape(-1, o2.logits.shape[-1]),
                    ids[:, 1:].reshape(-1),
                ).item()
                logp2 = F.log_softmax(o2.logits[:, :-1, :].float(), dim=-1)
        finally:
            h.remove()
        logp1 = F.log_softmax(base_logits, dim=-1)
        kl = F.kl_div(logp2, logp1, log_target=True, reduction="batchmean").item()

        rows.append({
            "layer": i,
            "bi": round(bi, 6),
            "skip_dloss": round(loss2 - base_loss, 4),
            "skip_kl": round(kl, 5),
        })
        print(f"  L{i:02d}  BI={bi:.4f}  dloss={loss2 - base_loss:+.3f}  kl={kl:.4f}", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)

    def rank(key: str) -> list[int]:
        return [r["layer"] for r in sorted(rows, key=lambda r: r[key])]

    summary = {
        "model": args.model, "n_layers": n_layers, "base_loss": round(base_loss, 4),
        "most_redundant_by_bi": rank("bi")[:5],
        "most_redundant_by_dloss": rank("skip_dloss")[:5],
        "most_redundant_by_kl": rank("skip_kl")[:5],
        "least_redundant_by_kl": rank("skip_kl")[-3:],
    }
    (out_path.parent / "layer_importance_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[write] {out_path}")


if __name__ == "__main__":
    main()
