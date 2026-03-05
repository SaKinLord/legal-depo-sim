#!/usr/bin/env bash
# Initialize DVC for the legal-depo-sim project.
# Sets up local storage, data directories, and placeholder .dvc files.

set -euo pipefail

echo "=== Initializing DVC ==="

# Initialize DVC (skip if already initialised)
if [ ! -d ".dvc" ]; then
    dvc init
    echo "DVC initialized."
else
    echo "DVC already initialized, skipping."
fi

# Create data and model directories
mkdir -p ml/data/training
mkdir -p ml/models/base
mkdir -p ml/models/lora
mkdir -p ml/dvc-storage

echo "Created ml/data/ and ml/models/ directories."

# Add local DVC remote
dvc remote add -d local-store ml/dvc-storage -f
echo "Added local DVC remote: ml/dvc-storage"

# Create placeholder files so DVC can track the directories
touch ml/data/training/.gitkeep
touch ml/models/base/.gitkeep
touch ml/models/lora/.gitkeep

# Track directories with DVC
dvc add ml/data/training
dvc add ml/models/base
dvc add ml/models/lora

echo ""
echo "=== DVC Setup Complete ==="
echo "  Remote: local-store -> ml/dvc-storage/"
echo "  Data:   ml/data/training/"
echo "  Models: ml/models/base/"
echo "  LoRA:   ml/models/lora/"
echo ""
echo "Run 'dvc push' to sync to the local remote."
