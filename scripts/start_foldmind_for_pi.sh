#!/usr/bin/env bash
# Start FoldMind 2-Simplicial Agent OpenAI-Compatible Server for Pi / VM Agents
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

HOST="${FOLDMIND_HOST:-0.0.0.0}"
PORT="${FOLDMIND_PORT:-8000}"
CKPT="${FOLDMIND_CKPT:-out/foldmind_agent_256.zst}"
CFG="${FOLDMIND_CFG:-out/foldmind_agent_256_config.json}"
MODEL_ID="${FOLDMIND_MODEL_ID:-foldmind-2simplicial-agent}"

if [[ ! -f "$CKPT" ]]; then
  echo "[Error] Checkpoint not found: $CKPT"
  echo "Run training first: .venv/bin/python trainer/train_agent_sft.py"
  exit 1
fi

echo "Starting FoldMind OpenAI Server at http://${HOST}:${PORT}/v1 (model=${MODEL_ID})"
exec .venv/bin/python server/foldmind_openai_server.py \
  --checkpoint "$CKPT" \
  --config "$CFG" \
  --model_id "$MODEL_ID" \
  --host "$HOST" \
  --port "$PORT"
