#!/usr/bin/env bash
# Download Qwen 3.5-0.8B Q4_K_M GGUF from HuggingFace
#
# Source: unsloth/Qwen3.5-0.8B-GGUF (post-trained instruct variant)
# Size: ~533MB
# Quantization: Q4_K_M (recommended balance of quality vs VRAM)
#
# Usage: bash serving/download_model.sh
# Run from project root (legal-depo-sim/)

set -euo pipefail

REPO="unsloth/Qwen3.5-0.8B-GGUF"
FILENAME="Qwen3.5-0.8B-Q4_K_M.gguf"
URL="https://huggingface.co/${REPO}/resolve/main/${FILENAME}"
DEST_DIR="serving/models"
DEST_PATH="${DEST_DIR}/${FILENAME}"
# Symlink name matching llama_cpp_config.yaml model.path
LINK_NAME="${DEST_DIR}/qwen3.5-0.8b-q4_k_m.gguf"

echo "=== Qwen 3.5-0.8B Q4_K_M GGUF Downloader ==="
echo ""
echo "  Source: ${URL}"
echo "  Destination: ${DEST_PATH}"
echo "  Expected size: ~533MB"
echo ""

# Create models directory if missing
mkdir -p "${DEST_DIR}"

# Skip download if file already exists
if [ -f "${DEST_PATH}" ]; then
    echo "File already exists: ${DEST_PATH}"
    echo "Delete it and re-run this script to re-download."
else
    echo "Downloading..."

    # Prefer curl (available on most systems including Git Bash on Windows)
    if command -v curl &>/dev/null; then
        curl -L --progress-bar -o "${DEST_PATH}" "${URL}"
    elif command -v wget &>/dev/null; then
        wget --show-progress -O "${DEST_PATH}" "${URL}"
    else
        echo "ERROR: Neither curl nor wget found. Install one and retry."
        exit 1
    fi

    echo ""
    echo "Download complete."
fi

# Create symlink with the config-expected name if filenames differ
if [ "${DEST_PATH}" != "${LINK_NAME}" ] && [ ! -e "${LINK_NAME}" ]; then
    ln -sf "${FILENAME}" "${LINK_NAME}" 2>/dev/null || \
        cp "${DEST_PATH}" "${LINK_NAME}"
    echo "Created link: ${LINK_NAME} -> ${FILENAME}"
fi

# Print SHA256 for verification
echo ""
echo "=== SHA256 Checksum ==="
if command -v sha256sum &>/dev/null; then
    sha256sum "${DEST_PATH}"
elif command -v shasum &>/dev/null; then
    shasum -a 256 "${DEST_PATH}"
elif command -v certutil &>/dev/null; then
    # Windows fallback (Git Bash may have certutil)
    certutil -hashfile "${DEST_PATH}" SHA256
else
    echo "WARNING: No SHA256 tool found. Verify checksum manually."
fi

echo ""
echo "=== Done ==="
echo "Model ready at: ${DEST_PATH}"
echo "Start the server with: bash serving/start_server.sh"
