#!/usr/bin/env bash
# One-click launcher: starts FoldMind OpenAI Server, configures ~/.pi/agent/models.json
# safely (preserving existing providers), waits for /health, and launches `pi`!
#
# Usage:
#   ./scripts/launch_pi_foldmind.sh               # Start server + launch pi locally
#   ./scripts/launch_pi_foldmind.sh --restart     # Kill old server on PORT, start fresh + launch pi
#   ./scripts/launch_pi_foldmind.sh --server-only # Only start server on 0.0.0.0:8000 (for VM access)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PORT="${FOLDMIND_PORT:-8000}"
HOST="${FOLDMIND_HOST:-0.0.0.0}"
CLIENT_HOST="${FOLDMIND_CLIENT_HOST:-127.0.0.1}"
CKPT="${FOLDMIND_CKPT:-out/foldmind_agent_256.zst}"
CFG="${FOLDMIND_CFG:-out/foldmind_agent_256_config.json}"
MODEL_ID="${FOLDMIND_MODEL_ID:-foldmind-2simplicial-agent}"
SERVER_ONLY=0
RESTART=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --server-only) SERVER_ONLY=1; shift ;;
    --restart) RESTART=1; shift ;;
    *) break ;;
  esac
done

if [[ ! -f "$CKPT" ]]; then
  echo "[FoldMind] Checkpoint $CKPT not found. Training quick checkpoint first..."
  .venv/bin/python dataset/agent_cli_sft_gen.py --num_train 1200 --num_val 60
  .venv/bin/python trainer/train_agent_sft.py --epochs 4 --batch_size 16 --max_seq_len 144
fi

# 1. Start FoldMind OpenAI Server in background if not already healthy
SERVER_PID=""
cleanup() {
  if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
    echo -e "\n[FoldMind] Stopping local server (pid=$SERVER_PID)..."
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
}

if [[ "$RESTART" == "1" ]]; then
  echo "[FoldMind] --restart: stopping any existing foldmind_openai_server on port ${PORT}..."
  pkill -f "foldmind_openai_server.py.*--port ${PORT}" 2>/dev/null || pkill -f "foldmind_openai_server.py" 2>/dev/null || true
  sleep 0.8
fi

if curl -sf "http://${CLIENT_HOST}:${PORT}/health" >/dev/null 2>&1; then
  echo "[FoldMind] Server already running at http://${CLIENT_HOST}:${PORT}"
else
  LOG_FILE="${ROOT_DIR}/out/foldmind_server.log"
  mkdir -p "${ROOT_DIR}/out"
  echo "[FoldMind] Starting OpenAI server on http://${HOST}:${PORT}/v1 (log: ${LOG_FILE})..."
  .venv/bin/python server/foldmind_openai_server.py \
    --checkpoint "$CKPT" \
    --config "$CFG" \
    --model_id "$MODEL_ID" \
    --host "$HOST" \
    --port "$PORT" >"$LOG_FILE" 2>&1 &
  SERVER_PID=$!
  trap cleanup EXIT INT TERM

  # Wait up to 30s for /health
  for _ in $(seq 1 60); do
    if [[ "$RESTART" == "1" ]]; then
  echo "[FoldMind] --restart: stopping any existing foldmind_openai_server on port ${PORT}..."
  pkill -f "foldmind_openai_server.py.*--port ${PORT}" 2>/dev/null || pkill -f "foldmind_openai_server.py" 2>/dev/null || true
  sleep 0.8
fi

if curl -sf "http://${CLIENT_HOST}:${PORT}/health" >/dev/null 2>&1; then
      echo "[FoldMind] Server is ready!"
      break
    fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "[FoldMind] Server exited unexpectedly. Log:"
      cat "$LOG_FILE"
      exit 1
    fi
    sleep 0.5
  done
fi

# 2. Merge FoldMind provider into ~/.pi/agent/models.json without clobbering existing config
PI_CFG="${HOME}/.pi/agent/models.json"
mkdir -p "$(dirname "$PI_CFG")"
.venv/bin/python - "$PI_CFG" "http://${CLIENT_HOST}:${PORT}/v1" "$MODEL_ID" <<'PY'
import json, os, sys
cfg_path, base_url, model_id = sys.argv[1], sys.argv[2], sys.argv[3]
data = {}
if os.path.exists(cfg_path):
    try:
        with open(cfg_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        data = {}
providers = data.setdefault("providers", {})
providers["foldmind"] = {
    "baseUrl": base_url,
    "apiKey": "foldmind-local",
    "api": "openai-completions",
    "models": [
        {
            "id": model_id,
            "name": "FoldMind 2-Simplicial Agent (5.84M)",
            "contextWindow": 32768,
            "maxTokens": 160,
        }
    ],
}
with open(cfg_path, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=2, ensure_ascii=False)
print(f"[FoldMind] Updated {cfg_path} -> foldmind ({base_url})")
PY

if [[ "$SERVER_ONLY" == "1" ]]; then
  echo "[FoldMind] Running in --server-only mode (Ctrl+C to stop)."
  echo "[FoldMind] Inside your VM, point ~/.pi/agent/models.json baseUrl to http://<HOST_IP>:${PORT}/v1"
  wait "$SERVER_PID"
  exit 0
fi

# 3. Launch Pi directly
if command -v pi >/dev/null 2>&1; then
  echo "[FoldMind] Launching pi --provider foldmind --model ${MODEL_ID} ..."
  pi --provider foldmind --model "$MODEL_ID" "$@"
else
  echo "[FoldMind] 'pi' CLI not found in PATH on this machine."
  echo "[FoldMind] Server is up at http://${HOST}:${PORT}/v1 — run this inside your VM where 'pi' is installed:"
  echo "  pi --provider foldmind --model ${MODEL_ID}"
  echo "[FoldMind] Press Ctrl+C to stop the server."
  wait "$SERVER_PID"
fi
