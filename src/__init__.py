"""
UniPEFT - Universal Parameter-Efficient Fine-Tuning Framework

A modular and extensible framework for fine-tuning Large Language Models using 
Parameter-Efficient Fine-Tuning (PEFT) techniques like LoRA.

Key Features:
- Support for multiple dataset formats (Alpaca, Conversation, Custom, HuggingFace)
- Easy configuration through YAML files
- DeepSpeed integration for multi-GPU training
- Weights & Biases logging
- Modular design for easy extension

Quick Start:
1. Install dependencies: pip install -r requirements.txt
2. Configure your training in config.yaml
3. Run training: python main.py --config config.yaml

For more detailed usage instructions, see the documentation.
"""

from .main import main, PEFTTrainer, Config
from .data_processor import (
    BaseDataProcessor, 
    AlpacaDataProcessor, 
    ConversationDataProcessor,
    CustomDataProcessor,
    HuggingFaceDataProcessor,
    DataProcessorFactory
)
from .logger import setup_logger, setup_wandb, log_training_info
from .model_utils import load_model_and_tokenizer, get_model_info, print_model_info

__version__ = "1.0.0"
__author__ = "Zhenbin Chen"

__all__ = [
    'main',
    'PEFTTrainer', 
    'Config',
    'BaseDataProcessor',
    'AlpacaDataProcessor',
    'ConversationDataProcessor', 
    'CustomDataProcessor',
    'HuggingFaceDataProcessor',
    'DataProcessorFactory',
    'setup_logger',
    'setup_wandb',
    'log_training_info',
    'load_model_and_tokenizer',
    'get_model_info',
    'print_model_info'
]
