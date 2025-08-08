"""
Model loading utilities
"""

import torch
from typing import Tuple, Optional
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM,
    BitsAndBytesConfig
)
import logging


def load_model_and_tokenizer(
    model_name: str,
    model_path: Optional[str] = None,
    tokenizer_path: Optional[str] = None,
    max_length: int = 2048,
    load_in_8bit: bool = False,
    load_in_4bit: bool = False,
    device_map: str = "auto",
    trust_remote_code: bool = True
) -> Tuple[AutoModelForCausalLM, AutoTokenizer]:
    """
    Load model and tokenizer with optional quantization
    
    Args:
        model_name: HuggingFace model name or local path
        model_path: Optional local path to model
        tokenizer_path: Optional local path to tokenizer
        max_length: Maximum sequence length
        load_in_8bit: Whether to load model in 8-bit precision
        load_in_4bit: Whether to load model in 4-bit precision
        device_map: Device mapping strategy
        trust_remote_code: Whether to trust remote code
        
    Returns:
        Tuple of (model, tokenizer)
    """
    
    logger = logging.getLogger(__name__)
    
    # Determine paths
    model_name_or_path = model_path if model_path else model_name
    tokenizer_name_or_path = tokenizer_path if tokenizer_path else model_name_or_path
    
    logger.info(f"Loading tokenizer from: {tokenizer_name_or_path}")
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_name_or_path,
        trust_remote_code=trust_remote_code,
        padding_side="right",
        model_max_length=max_length
    )
    
    # Add pad token if missing
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.add_special_tokens({'pad_token': '[PAD]'})
    
    logger.info(f"Tokenizer loaded. Vocab size: {len(tokenizer)}")
    
    # Setup quantization config
    quantization_config = None
    if load_in_4bit:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4"
        )
        logger.info("Using 4-bit quantization")
    elif load_in_8bit:
        quantization_config = BitsAndBytesConfig(load_in_8bit=True)
        logger.info("Using 8-bit quantization")
    
    logger.info(f"Loading model from: {model_name_or_path}")
    
    # Load model
    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        quantization_config=quantization_config,
        device_map=device_map,
        trust_remote_code=trust_remote_code,
        torch_dtype=torch.float16 if not (load_in_8bit or load_in_4bit) else "auto",
        use_cache=False  # Required for gradient checkpointing
    )
    
    # Resize token embeddings if tokenizer was modified
    if len(tokenizer) != model.config.vocab_size:
        model.resize_token_embeddings(len(tokenizer))
        logger.info(f"Resized token embeddings to {len(tokenizer)}")
    
    # Enable gradient checkpointing to save memory
    if hasattr(model, 'gradient_checkpointing_enable'):
        model.gradient_checkpointing_enable()
        logger.info("Gradient checkpointing enabled")
    
    logger.info(f"Model loaded. Parameters: {model.num_parameters():,}")
    
    return model, tokenizer


def get_model_info(model: AutoModelForCausalLM) -> dict:
    """Get information about the loaded model"""
    
    info = {
        "total_params": model.num_parameters(),
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "model_size_mb": model.get_memory_footprint() / 1024 / 1024 if hasattr(model, 'get_memory_footprint') else "Unknown",
        "device": next(model.parameters()).device,
        "dtype": next(model.parameters()).dtype
    }
    
    info["trainable_percentage"] = (info["trainable_params"] / info["total_params"]) * 100
    
    return info


def print_model_info(model: AutoModelForCausalLM, logger: Optional[logging.Logger] = None):
    """Print model information"""
    
    if logger is None:
        logger = logging.getLogger(__name__)
    
    info = get_model_info(model)
    
    logger.info("=" * 50)
    logger.info("Model Information")
    logger.info("=" * 50)
    logger.info(f"Total Parameters: {info['total_params']:,}")
    logger.info(f"Trainable Parameters: {info['trainable_params']:,}")
    logger.info(f"Trainable Percentage: {info['trainable_percentage']:.2f}%")
    logger.info(f"Model Size: {info['model_size_mb']:.2f} MB")
    logger.info(f"Device: {info['device']}")
    logger.info(f"Data Type: {info['dtype']}")
    logger.info("=" * 50)
