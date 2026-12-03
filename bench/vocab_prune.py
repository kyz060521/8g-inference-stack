"""Vocabulary pruning for the 0.5B distilled model.

Why this is the best-value pruning for a 0.5B model:
  embedding is 151936 x 896 x 2 bytes = 272 MB, i.e. ~29% of the 942 MiB weights.
  Because lm_head is tied to the embedding, every decode step reads that whole
  matrix just to produce one token. Shrinking the vocabulary shrinks both the
  file and the per-token bytes read -- the only pruning axis on this model where
  the speed effect can actually show up.

Method:
  1. tokenise a task corpus (eval sets + SFT data + replay text + general text)
  2. keep the ids that actually occur, plus every special/added token
  3. rebuild embed_tokens (and the tied lm_head) with renumbered rows
  4. rewrite tokenizer.json / vocab.json / added tokens with the same mapping

Limitation stated up front: this is task specialisation, not general compression.
Text containing pruned tokens falls back to byte-level tokens.

  wsl -d vllm -- /opt/vllm/bin/python -m bench.vocab_prune \\
      --model ./release/qwen25-0.5b-distill-v1/model \\
      --out ./models/vocab-pruned-48k --keep 48000
"""
from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoTokenizer


def corpus_texts(root: Path, scope: str = "train") -> list[str]:
    """Corpus for vocabulary selection.

    scope="train" uses ONLY training-side data (teacher cache, SFT facts, replay
    text). The evaluation sets are deliberately excluded: choosing the vocabulary
    on the test set would leak the test distribution into the model, which is the
    same mistake as tuning the learning rate on the test set.
    """
    texts: list[str] = []

    def take(p: Path) -> None:
        if p.suffix == ".jsonl":
            for line in p.open(encoding="utf-8"):
                try:
                    j = json.loads(line)
                except json.JSONDecodeError:
                    continue
                for k in ("prompt", "answer", "prompt_original", "gold", "text", "content"):
                    if isinstance(j.get(k), str):
                        texts.append(j[k])
        elif p.suffix == ".txt":
            texts.append(p.read_text(encoding="utf-8", errors="ignore"))

    if scope == "train":
        cand = [root / "results" / "teacher7b_cache.jsonl"]
        cand += sorted((root / "eval" / "dataset" / "sft_facts").rglob("*.*"))
        cand += sorted((root / "eval" / "dataset" / "replay").rglob("*.*"))
    else:
        cand = sorted((root / "eval" / "dataset").glob("*.jsonl"))
    for p in cand:
        if p.is_file():
            take(p)
    return texts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep", type=int, default=48000)
    ap.add_argument("--scope", default="train")
    ap.add_argument("--strategy", default="freq", choices=["freq", "id"])
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    src = Path(args.model)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(src, trust_remote_code=True)
    texts = corpus_texts(root, args.scope)
    print(f"[corpus] {len(texts)} texts", flush=True)

    cnt: Counter[int] = Counter()
    for t in texts:
        cnt.update(tok(t, add_special_tokens=False).input_ids)
    print(f"[corpus] {sum(cnt.values())} tokens, {len(cnt)} unique ids", flush=True)

    # special / added tokens must survive
    special = set(int(i) for i in tok.all_special_ids)
    special |= {int(k) for k in getattr(tok, "added_tokens_decoder", {}).keys()}
    # Qwen byte-level fallback lives in the low id range; keep the first 256 ids
    forced = set(range(256)) | special

    if args.strategy == "id":
        # keep the lowest ids: Qwen BPE ids roughly follow merge order, so low ids
        # are the high-frequency merges -> wide general coverage
        ranked = [i for i in range(int(tok.vocab_size)) if i not in forced]
    else:
        ranked = [i for i, _ in cnt.most_common() if i not in forced]
    budget = max(0, args.keep - len(forced))
    keep = forced | set(ranked[:budget])
    # sort by original id so tokenisation order is stable
    keep_sorted = sorted(keep)
    new_id = {old: i for i, old in enumerate(keep_sorted)}
    print(f"[keep] {len(keep_sorted)} tokens ({len(forced)} forced, {len(keep_sorted)-len(forced)} by frequency)",
          flush=True)
    coverage = sum(cnt[i] for i in keep_sorted) / max(1, sum(cnt.values()))
    print(f"[coverage] {coverage*100:.4f}% of corpus tokens retained", flush=True)

    # ---- model ----
    from safetensors.torch import load_file, save_file
    index = json.loads((src / "model.safetensors.index.json").read_text(encoding="utf-8")) \
        if (src / "model.safetensors.index.json").exists() else None
    if index:
        shards = sorted(set(index["weight_map"].values()))
        weights = {}
        for s in shards:
            weights.update(load_file(str(src / s)))
    else:
        weights = load_file(str(src / "model.safetensors"))

    emb_key = "model.embed_tokens.weight"
    old_emb = weights[emb_key]
    rows = torch.tensor(keep_sorted, dtype=torch.long)
    new_emb = old_emb[rows].contiguous()
    weights[emb_key] = new_emb
    lm_key = "lm_head.weight"
    tied = lm_key not in weights
    if not tied:
        weights[lm_key] = weights[lm_key][rows].contiguous()

    cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    cfg["vocab_size"] = len(keep_sorted)
    (out / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    save_file(weights, str(out / "model.safetensors"), metadata={"format": "pt"})
    print(f"[model] saved {out/'model.safetensors'}  tied_lm_head={tied}", flush=True)

    # ---- tokenizer ----
    tjson = json.loads((src / "tokenizer.json").read_text(encoding="utf-8"))
    vocab = {k: new_id[v] for k, v in tjson["model"]["vocab"].items() if v in new_id}
    tjson["model"]["vocab"] = vocab
    # the fast tokenizer also embeds a merges list -- must be filtered the same way
    raw_merges = tjson["model"].get("merges", [])
    kept_merges = []
    for m in raw_merges:
        if isinstance(m, str):
            a, _, b = m.partition(" ")
        else:
            a, b = m[0], m[1]
        if a in vocab and b in vocab and (a + b) in vocab:
            kept_merges.append(m)
    tjson["model"]["merges"] = kept_merges
    print(f"[merges-json] kept {len(kept_merges)}/{len(raw_merges)}", flush=True)
    if "added_tokens" in tjson:
        kept_at = [a for a in tjson["added_tokens"] if a["id"] in new_id]
        for a in kept_at:
            a["id"] = new_id[a["id"]]
        tjson["added_tokens"] = kept_at
    (out / "tokenizer.json").write_text(json.dumps(tjson, ensure_ascii=False), encoding="utf-8")

    vj = json.loads((src / "vocab.json").read_text(encoding="utf-8"))
    (out / "vocab.json").write_text(json.dumps(
        {k: new_id[v] for k, v in vj.items() if v in new_id}, ensure_ascii=False), encoding="utf-8")
    # merges must only reference tokens that survived, otherwise the fast
    # tokenizer refuses to load ("Token ... out of vocabulary")
    kept_tokens = set(vocab.keys())
    merges = (src / "merges.txt").read_text(encoding="utf-8").splitlines()
    out_merges = []
    for line in merges:
        if line.startswith("#") or not line.strip():
            out_merges.append(line)
            continue
        a, _, b = line.partition(" ")
        if a in kept_tokens and b in kept_tokens and (a + b) in kept_tokens:
            out_merges.append(line)
    (out / "merges.txt").write_text("\n".join(out_merges) + "\n", encoding="utf-8")
    print(f"[merges] kept {len(out_merges)}/{len(merges)}", flush=True)

    tc = json.loads((src / "tokenizer_config.json").read_text(encoding="utf-8"))
    if "added_tokens_decoder" in tc:
        tc["added_tokens_decoder"] = {
            str(new_id[int(k)]): v for k, v in tc["added_tokens_decoder"].items() if int(k) in new_id}
    (out / "tokenizer_config.json").write_text(json.dumps(tc, ensure_ascii=False), encoding="utf-8")
    for f in ("generation_config.json", "special_tokens_map.json"):
        if (src / f).exists():
            shutil.copy2(src / f, out / f)

    meta = {"source": str(src), "keep": len(keep_sorted), "original_vocab": int(old_emb.shape[0]),
            "forced": len(forced), "coverage": round(coverage, 6),
            "embed_bytes_old": old_emb.numel() * 2, "embed_bytes_new": new_emb.numel() * 2}
    (out / "vocab_prune_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                               encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
