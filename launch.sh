#!/bin/bash

# UniPEFT Launch Script
# Usage: ./launch.sh [config_path] [num_gpus]

set -e

# Default values
CONFIG_PATH=${1:-"config.yaml"}
NUM_GPUS=${2:-1}

echo "================================"
echo "🚀 UniPEFT Training Launcher"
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
export CUDA_VISIBLE_DEVICES=0,1  # Adjust based your setup

# Launch training
if [ "$NUM_GPUS" -eq 1 ]; then
    echo "Launching single-GPU training..."
    python src/lora.py --config "$CONFIG_FILE"
else
    echo "Launching multi-GPU training with DeepSpeed..."
    deepspeed --num_gpus="$NUM_GPUS" src/lora.py --config "$CONFIG_PATH"
fi

echo "Training completed!"
