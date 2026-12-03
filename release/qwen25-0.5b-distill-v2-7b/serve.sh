#!/usr/bin/env bash
# Start the release model with the exact flags the benchmark used.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
vllm serve "$HERE/model" \
  --served-model-name qwen25-0.5b-distill-v1 \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.80 \
  --swap-space 1
