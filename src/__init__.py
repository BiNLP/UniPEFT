"""
UniPEFT - Universal Parameter-Efficient Fine-Tuning Framework

A modular and extensible framework for fine-tuning Large Language Models using 
Parameter-Efficient Fine-Tuning (PEFT) techniques like LoRA and full fine-tuning.

Key Features:
- Support for multiple dataset formats (Alpaca, Conversation, Custom, HuggingFace)
- Easy configuration through YAML files
- DeepSpeed integration for multi-GPU training
- Weights & Biases logging
- Modular design for easy extension
- Dual training modes: LoRA and Incremental SFT

Quick Start:
1. Install dependencies: pip install -r requirements.txt
2. For LoRA training: ./launch.sh -c config.yaml
3. For Incremental SFT: ./launch_incremental_sft.sh -c config_incremental_sft.yaml

For more detailed usage instructions, see the documentation.
"""

from .data import (
    BaseDataProcessor, 
    AlpacaDataProcessor, 
    ConversationDataProcessor,
    CustomDataProcessor,
    HuggingFaceDataProcessor,
    DataProcessorFactory
)
from .utils import setup_logger, log_config
from .utils import load_model_and_tokenizer, get_model_info, print_model_info

__version__ = "1.0.0"
__author__ = "Zhenbin Chen"

__all__ = [
    'BaseDataProcessor',
    'AlpacaDataProcessor',
    'ConversationDataProcessor', 
    'CustomDataProcessor',
    'HuggingFaceDataProcessor',
    'DataProcessorFactory',
    'setup_logger',
    'log_config',
    'load_model_and_tokenizer',
    'get_model_info',
    'print_model_info'
]
