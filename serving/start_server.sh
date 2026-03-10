#!/usr/bin/env bash
# Start llama.cpp server for Qwen 3.5-4B
#
# Reads configuration from serving/llama_cpp_config.yaml and launches
# llama-server with the corresponding CLI flags.
#
# Prerequisites:
#   - llama.cpp built with CUDA support (llama-server binary in PATH)
#     Build instructions: https://github.com/ggerganov/llama.cpp#build
#     For CUDA: cmake -B build -DGGML_CUDA=ON && cmake --build build --config Release
#   - Model downloaded via: bash serving/download_model.sh
#
# Usage:
#   bash serving/start_server.sh              # base model only
#   bash serving/start_server.sh --lora PATH  # with LoRA adapter
# Run from project root (legal-depo-sim/)

set -euo pipefail

CONFIG_FILE="serving/llama_cpp_config.yaml"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# --- Parse config (lightweight YAML parsing via grep/sed) ---
# Works with the flat structure of llama_cpp_config.yaml without
# requiring Python or a YAML parser at runtime.

parse_yaml() {
    local key="$1"
    grep -E "^\s+${key}:" "${CONFIG_FILE}" | head -1 | sed 's/.*:\s*//' | tr -d '"'
}

HOST=$(parse_yaml "host")
PORT=$(parse_yaml "port")
MODEL_PATH=$(parse_yaml "path")
N_GPU_LAYERS=$(parse_yaml "n_gpu_layers")
N_CTX=$(parse_yaml "n_ctx")
THREADS=$(parse_yaml "threads")
FLASH_ATTN=$(parse_yaml "flash_attn")
NO_MMAP=$(parse_yaml "no_mmap")

# Resolve model path relative to serving/ directory
MODEL_FULL_PATH="serving/${MODEL_PATH}"

# --- Validate ---

if ! command -v llama-server &>/dev/null; then
    echo "ERROR: llama-server not found in PATH."
    echo ""
    echo "You need llama.cpp built with CUDA support."
    echo "  git clone https://github.com/ggerganov/llama.cpp"
    echo "  cd llama.cpp"
    echo "  cmake -B build -DGGML_CUDA=ON"
    echo "  cmake --build build --config Release"
    echo ""
    echo "Then add the build/bin directory to your PATH."
    exit 1
fi

if [ ! -f "${MODEL_FULL_PATH}" ]; then
    echo "ERROR: Model file not found: ${MODEL_FULL_PATH}"
    echo "Run first: bash serving/download_model.sh"
    exit 1
fi

# Check for CUDA backend library next to llama-server binary.
# Without it, the model silently falls back to CPU (~5x slower).
LLAMA_BIN="$(command -v llama-server)"
LLAMA_DIR="$(dirname "${LLAMA_BIN}")"
if [ -f "${LLAMA_DIR}/ggml-cuda.dll" ] || [ -f "${LLAMA_DIR}/libggml-cuda.so" ]; then
    echo "  [OK] CUDA backend found in ${LLAMA_DIR}"
else
    echo "WARNING: ggml-cuda.dll (Windows) or libggml-cuda.so (Linux) not found in ${LLAMA_DIR}"
    echo "  The model will load on CPU instead of GPU (~5x slower)."
    echo "  Rebuild llama.cpp with CUDA:"
    echo "    cmake -B build -DGGML_CUDA=ON && cmake --build build --config Release"
    echo ""
fi

# --- Build CLI flags ---

FLAGS=(
    --model "${MODEL_FULL_PATH}"
    --host "${HOST}"
    --port "${PORT}"
    --n-gpu-layers "${N_GPU_LAYERS}"
    --ctx-size "${N_CTX}"
    --threads "${THREADS}"
)

if [ "${FLASH_ATTN}" = "true" ]; then
    FLAGS+=(--flash-attn)
fi

if [ "${NO_MMAP}" = "true" ]; then
    FLAGS+=(--no-mmap)
fi

# LoRA adapter support: pass --lora <path> to this script
# Convert PEFT adapter first: python scripts/convert_lora_gguf.py
LORA_PATH=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --lora)
            LORA_PATH="$2"
            shift 2
            ;;
        *)
            shift
            ;;
    esac
done

if [ -n "${LORA_PATH}" ]; then
    if [ ! -f "${LORA_PATH}" ]; then
        echo "ERROR: LoRA adapter file not found: ${LORA_PATH}"
        echo "Convert first: python scripts/convert_lora_gguf.py"
        exit 1
    fi
    FLAGS+=(--lora "${LORA_PATH}")
fi

# --- Clean shutdown on SIGINT/SIGTERM ---

cleanup() {
    echo ""
    echo "Shutting down llama-server (PID: ${SERVER_PID})..."
    kill "${SERVER_PID}" 2>/dev/null
    wait "${SERVER_PID}" 2>/dev/null
    echo "Server stopped."
    exit 0
}

trap cleanup SIGINT SIGTERM

# --- Launch ---

echo "=== llama.cpp Server ==="
echo ""
echo "  Model:      ${MODEL_FULL_PATH}"
if [ -n "${LORA_PATH}" ]; then
echo "  LoRA:       ${LORA_PATH}"
fi
echo "  Endpoint:   http://${HOST}:${PORT}/v1"
echo "  GPU layers: ${N_GPU_LAYERS}"
echo "  Context:    ${N_CTX} tokens"
echo "  Flash attn: ${FLASH_ATTN}"
echo "  Threads:    ${THREADS}"
echo ""
echo "Starting..."
echo ""

llama-server "${FLAGS[@]}" &
SERVER_PID=$!

echo ""
echo "=== Server running (PID: ${SERVER_PID}) ==="
echo ""
echo "Health check:"
echo "  curl http://localhost:${PORT}/health"
echo ""
echo "Test completion:"
echo "  curl http://localhost:${PORT}/v1/chat/completions \\"
echo "    -H 'Content-Type: application/json' \\"
echo "    -d '{\"model\": \"qwen3.5-4b\", \"messages\": [{\"role\": \"user\", \"content\": \"Hello\"}], \"max_tokens\": 32}'"
echo ""
echo "Press Ctrl+C to stop."

# Wait for server process
wait "${SERVER_PID}"
