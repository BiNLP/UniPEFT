"""
Logging utilities for UniPEFT
"""

import logging
import os
from pathlib import Path
from typing import Dict, Any


def setup_logger(config: Dict[str, Any]) -> logging.Logger:
    """设置日志记录器"""
    # 获取配置
    log_level = config.get('level', 'INFO')
    log_format = config.get('format', '%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    log_file = config.get('file')
    
    # 设置日志级别
    numeric_level = getattr(logging, log_level.upper(), None)
    if not isinstance(numeric_level, int):
        raise ValueError(f'Invalid log level: {log_level}')
    
    # 创建logger
    logger = logging.getLogger('unipeft')
    logger.setLevel(numeric_level)
    
    # 清除现有的handlers
    logger.handlers.clear()
    
    # 创建formatter
    formatter = logging.Formatter(log_format)
    
    # 控制台handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(numeric_level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # 文件handler（如果指定了文件路径）
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        file_handler = logging.FileHandler(log_path, encoding='utf-8')
        file_handler.setLevel(numeric_level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        
        logger.info(f"日志文件: {log_path}")
    
    return logger


def log_config(config: Dict[str, Any], logger: logging.Logger):
    """记录配置信息"""
    logger.info("=== 配置信息 ===")
    logger.info(f"模型: {config.get('model', {}).get('model_name', 'N/A')}")
    logger.info(f"数据集: {config.get('dataset', {}).get('dataset_name', 'N/A')}")
    logger.info(f"输出目录: {config.get('training', {}).get('output_dir', 'N/A')}")
    logger.info(f"训练轮数: {config.get('training', {}).get('epochs', 'N/A')}")
    logger.info(f"批次大小: {config.get('training', {}).get('batch_size', 'N/A')}")
    logger.info(f"学习率: {config.get('training', {}).get('learning_rate', 'N/A')}")
    logger.info("===============")
