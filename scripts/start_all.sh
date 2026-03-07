#!/usr/bin/env bash
# Start the full Legal Deposition Simulator stack.
#
# Launches:
#   1. Docker Compose (API + Weaviate)
#   2. llama-server on the host (direct GPU access)
#
# Usage: bash scripts/start_all.sh
# Stop:  Ctrl+C (cleans up all services)

set -euo pipefail

MODEL_PATH="serving/models/qwen3.5-4b-q4_k_m.gguf"
LLM_PORT=8000
API_PORT=8080
WEAVIATE_PORT=8090

LLAMA_PID=""

# ── Cleanup on exit ──────────────────────────────────────────────────────

cleanup() {
    echo ""
    echo "Shutting down..."

    if [ -n "${LLAMA_PID}" ] && kill -0 "${LLAMA_PID}" 2>/dev/null; then
        echo "  Stopping llama-server (PID: ${LLAMA_PID})..."
        kill "${LLAMA_PID}" 2>/dev/null
        wait "${LLAMA_PID}" 2>/dev/null || true
    fi

    echo "  Stopping Docker Compose..."
    docker compose down 2>/dev/null || true

    echo "All services stopped."
    exit 0
}

trap cleanup SIGINT SIGTERM EXIT

# ── Prerequisite checks ─────────────────────────────────────────────────

echo "=== Legal Deposition Simulator — Start All ==="
echo ""
echo "Checking prerequisites..."

# Docker
if ! command -v docker &>/dev/null; then
    echo "[ERROR] docker not found. Install Docker Desktop or Docker Engine."
    exit 1
fi
echo "  [OK] docker"

# Docker Compose
if ! docker compose version &>/dev/null; then
    echo "[ERROR] docker compose not available. Update Docker or install compose plugin."
    exit 1
fi
echo "  [OK] docker compose"

# llama-server
if ! command -v llama-server &>/dev/null; then
    echo "[ERROR] llama-server not found in PATH."
    echo "  Build llama.cpp with CUDA: https://github.com/ggerganov/llama.cpp#build"
    exit 1
fi
echo "  [OK] llama-server"

# Model file
if [ ! -f "${MODEL_PATH}" ]; then
    echo "[ERROR] Model not found: ${MODEL_PATH}"
    echo "  Download: bash serving/download_model.sh"
    exit 1
fi
echo "  [OK] model file"

# CUDA backend library (required for GPU offload)
LLAMA_BIN="$(command -v llama-server)"
LLAMA_DIR="$(dirname "${LLAMA_BIN}")"
if [ -f "${LLAMA_DIR}/ggml-cuda.dll" ] || [ -f "${LLAMA_DIR}/libggml-cuda.so" ]; then
    echo "  [OK] CUDA backend (${LLAMA_DIR})"
else
    echo "  [WARN] ggml-cuda.dll / libggml-cuda.so not found in ${LLAMA_DIR}"
    echo "         Model will fall back to CPU (~5x slower)."
    echo "         Rebuild llama.cpp with: cmake -B build -DGGML_CUDA=ON && cmake --build build --config Release"
fi

# .env
if [ ! -f ".env" ]; then
    echo "[WARN] .env not found. Copying from .env.example..."
    cp .env.example .env
fi
echo "  [OK] .env"

echo ""

# ── Start Docker Compose ────────────────────────────────────────────────

echo "Starting Docker Compose (API + Weaviate)..."
docker compose up -d --build

# ── Start llama-server ──────────────────────────────────────────────────

echo ""
echo "Starting llama-server..."
llama-server \
    --model "${MODEL_PATH}" \
    --host 0.0.0.0 \
    --port "${LLM_PORT}" \
    --n-gpu-layers 999 \
    --ctx-size 2048 \
    --threads 4 \
    --flash-attn &
LLAMA_PID=$!
echo "  llama-server PID: ${LLAMA_PID}"

# ── Wait for health checks ──────────────────────────────────────────────

echo ""
echo "Waiting for services..."

wait_for_service() {
    local name="$1"
    local url="$2"
    local max_attempts=30

    for i in $(seq 1 ${max_attempts}); do
        if curl -sf "${url}" >/dev/null 2>&1; then
            echo "  [OK] ${name} ready"
            return 0
        fi
        sleep 1
    done
    echo "  [FAIL] ${name} did not start within ${max_attempts}s"
    return 1
}

wait_for_service "llama-server  :${LLM_PORT}" "http://localhost:${LLM_PORT}/health"
wait_for_service "Weaviate      :${WEAVIATE_PORT}" "http://localhost:${WEAVIATE_PORT}/v1/.well-known/ready"
wait_for_service "FastAPI       :${API_PORT}" "http://localhost:${API_PORT}/health"

# ── Status summary ───────────────────────────────────────────────────────

echo ""
echo "=========================================="
echo "  All services running"
echo "=========================================="
echo ""
echo "  llama-server (LLM):  http://localhost:${LLM_PORT}/v1"
echo "  FastAPI (API):       http://localhost:${API_PORT}"
echo "  Weaviate (vectors):  http://localhost:${WEAVIATE_PORT}"
echo ""
echo "  Health check:  curl http://localhost:${API_PORT}/health"
echo "  Run demo:      python scripts/demo.py"
echo ""
echo "  Press Ctrl+C to stop all services."
echo ""

# Wait for llama-server (keeps script alive)
wait "${LLAMA_PID}"
