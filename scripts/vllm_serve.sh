#!/usr/bin/env bash
# Launch vLLM inside WSL2 (Ubuntu 22.04) against the Windows workspace model dir.
# Run from Windows:  wsl -d vllm -- bash /mnt/c/.../scripts/vllm_serve.sh
set -euo pipefail

MODEL="${MODEL:-./models/qwen2.5-1.5b-instruct}"
SERVED="${SERVED:-qwen2.5-1.5b-instruct}"
PORT="${PORT:-8001}"
MAX_LEN="${MAX_LEN:-4096}"
GPU_UTIL="${GPU_UTIL:-0.85}"

export PATH=/usr/lib/wsl/lib:$PATH
echo "GPU:"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

exec /opt/vllm/bin/python -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" \
  --served-model-name "$SERVED" \
  --host 127.0.0.1 --port "$PORT" \
  --max-model-len "$MAX_LEN" \
  --gpu-memory-utilization "$GPU_UTIL" \
  --dtype half \
  --disable-log-requests
