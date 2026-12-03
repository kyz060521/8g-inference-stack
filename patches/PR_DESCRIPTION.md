# PR: docs: explain WSL2 "Too large swap space" startup error

## Motivation

On a machine with 8-16 GB of RAM, vLLM fails to start inside WSL2 with:

```
ValueError: Too large swap space. 4.00 GiB out of the 4.80 GiB total CPU memory
is allocated for the swap space.
```

The GPU is fine (an 8 GB laptop GPU runs a 1.5B model comfortably) and the model
fits in VRAM; the failure is purely the CPU-side swap reservation check in
`CacheConfig.verify_with_parallel_config`: the default `--swap-space` is 4 GiB
and the check rejects anything larger than a quarter of the memory visible to the
VM. WSL2 only assigns ~50% of host RAM to the VM by default, so this is easy to
hit and the traceback does not mention WSL at all.

## What changed

`docs/source/getting_started/installation.md`: next to the existing WSL note
about `MAX_JOBS` (which is about *building*), document the *runtime* failure and
two fixes: `--swap-space 1`, or raising `memory=` in `.wslconfig`.

## Reproduction (as verified)

- Windows 11, WSL2 Ubuntu 22.04, `.wslconfig` with `memory=5GB`
- vLLM 0.6.6.post1, torch 2.5.1+cu124, RTX 4060 Laptop 8 GB
- `vllm serve Qwen/Qwen2.5-1.5B-Instruct --max-model-len 4096 --gpu-memory-utilization 0.85`
  -> fails with the error above
- same command with `--swap-space 1` -> serves normally

## Notes

- Patch is generated against the v0.6.6.post1 tree; the added text is a plain
  paragraph in the Troubleshooting section and should apply to `main` with a
  trivial rebase.
- Docs-only change, no code paths touched.