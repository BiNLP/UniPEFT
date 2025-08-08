#!/bin/bash

# UniPEFT Incremental SFT Launch Script
# Usage: ./launch_incremental_sft.sh [config_path] [num_gpus]

set -e

# Default values
CONFIG_PATH=${1:-"examples/config_incremental_sft.yaml"}
NUM_GPUS=${2:-1}

echo "================================"
echo "🚀 UniPEFT Incremental SFT Training"
echo "================================"
echo "Config: $CONFIG_PATH"
echo "GPUs: $NUM_GPUS"
echo "================================"

# Check if config file exists
if [ ! -f "$CONFIG_PATH" ]; then
    echo "Error: Config file '$CONFIG_PATH' not found!"
    exit 1
fi

# Set environment variables for better performance
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="${PYTHONPATH}:$(pwd)/src"

# Launch training
if [ "$NUM_GPUS" -eq 1 ]; then
    echo "Launching single-GPU training..."
    python src/incremental_sft.py --config "$CONFIG_PATH"
else
    echo "Launching multi-GPU training with DeepSpeed..."
    deepspeed --num_gpus="$NUM_GPUS" src/incremental_sft.py --config "$CONFIG_PATH"
fi

echo "Training completed!"
