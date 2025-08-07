#!/usr/bin/env python3
"""
UniPEFT Main Entry Point
Universal Parameter-Efficient Fine-Tuning Framework
"""

import os
import sys
import argparse
import logging
from pathlib import Path
from typing import Optional, Dict, Any

import yaml
import torch
from transformers import Trainer, TrainingArguments, DataCollatorForSeq2Seq
from peft import get_peft_model, LoraConfig, TaskType

# 添加当前目录到Python路径
current_dir = Path(__file__).parent
project_root = current_dir.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(current_dir))

from data_processor import DataProcessorFactory
from logger import setup_logger, log_config
from model_utils import load_model_and_tokenizer


def load_config(config_path: str) -> Dict[str, Any]:
    """加载配置文件"""
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        return config
    except Exception as e:
        raise RuntimeError(f"配置文件加载失败: {e}")


def setup_peft_config(config: Dict[str, Any]) -> LoraConfig:
    """设置PEFT配置"""
    peft_config = config['peft']
    
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=peft_config['lora_r'],
        lora_alpha=peft_config['lora_alpha'],
        lora_dropout=peft_config['lora_dropout'],
        target_modules=peft_config.get('target_modules', ["q_proj", "v_proj"]),
        bias=peft_config.get('bias', "none"),
        modules_to_save=peft_config.get('modules_to_save', None)
    )
    
    return lora_config


def setup_training_arguments(config: Dict[str, Any], output_dir: str) -> TrainingArguments:
    """设置训练参数"""
    train_config = config['training']
    wandb_config = config.get('wandb', {})
    
    # 检查是否使用DeepSpeed
    deepspeed_config = config.get('deepspeed', {}).get('config_file')
    if deepspeed_config and config.get('deepspeed', {}).get('enabled', False):
        # 确保使用绝对路径
        if not os.path.isabs(deepspeed_config):
            deepspeed_config = os.path.abspath(deepspeed_config)
    else:
        deepspeed_config = None
    
    # 设置wandb报告
    report_to = []
    if wandb_config.get('enabled', False):
        report_to.append("wandb")
        # 设置wandb环境变量
        if wandb_config.get('project'):
            os.environ["WANDB_PROJECT"] = wandb_config['project']
        if wandb_config.get('run_name'):
            os.environ["WANDB_NAME"] = wandb_config['run_name']
        if wandb_config.get('tags'):
            os.environ["WANDB_TAGS"] = ",".join(wandb_config['tags'])
    
    training_args = TrainingArguments(
        output_dir=output_dir,
        overwrite_output_dir=True,
        num_train_epochs=int(train_config['epochs']),
        per_device_train_batch_size=int(train_config['batch_size']),
        per_device_eval_batch_size=int(train_config.get('eval_batch_size', train_config['batch_size'])),
        gradient_accumulation_steps=int(train_config.get('gradient_accumulation_steps', 1)),
        learning_rate=float(train_config['learning_rate']),  # 确保是浮点数
        weight_decay=float(train_config.get('weight_decay', 0.01)),
        warmup_steps=int(train_config.get('warmup_steps', 100)),
        logging_steps=int(train_config.get('logging_steps', 10)),
        save_steps=int(train_config.get('save_steps', 500)),
        eval_steps=int(train_config.get('eval_steps', 500)),
        eval_strategy=train_config.get('eval_strategy', "steps"),
        save_strategy=train_config.get('save_strategy', "steps"),
        load_best_model_at_end=train_config.get('load_best_model_at_end', True),
        metric_for_best_model=train_config.get('metric_for_best_model', "eval_loss"),
        greater_is_better=train_config.get('greater_is_better', False),
        dataloader_num_workers=train_config.get('num_workers', 4),
        remove_unused_columns=False,
        report_to=report_to,  # 使用Trainer内置的wandb支持
        run_name=wandb_config.get('run_name'),
        deepspeed=deepspeed_config,
        fp16=train_config.get('fp16', False),
        bf16=train_config.get('bf16', False),
        gradient_checkpointing=train_config.get('gradient_checkpointing', True),
        dataloader_pin_memory=True,
        group_by_length=train_config.get('group_by_length', True),
        ddp_find_unused_parameters=False,
    )
    
    return training_args


class UniPEFTTrainer:
    """UniPEFT训练器"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = setup_logger(config.get('logging', {}))
        self.output_dir = Path(config['training']['output_dir'])
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 记录配置信息
        log_config(config, self.logger)
        
    def run(self):
        """运行训练"""
        try:
            self.logger.info("🚀 开始 UniPEFT 训练")
            
            # 1. 设置设备
            self._setup_device()
            
            # 2. 加载模型和分词器
            self.logger.info("正在加载模型和分词器...")
            model_config = self.config['model']
            
            # 检测是否在分布式模式下运行
            is_distributed = os.environ.get('LOCAL_RANK', '-1') != '-1'
            device_map = None if is_distributed else model_config.get('device_map', 'auto')
            
            if is_distributed:
                self.logger.info("检测到分布式训练，禁用 device_map")
            else:
                self.logger.info(f"单GPU训练，使用 device_map: {device_map}")
            
            self.model, self.tokenizer = load_model_and_tokenizer(
                model_name=model_config['model_name'],
                max_length=self.config['dataset'].get('max_length', 512),
                device_map=device_map,
                trust_remote_code=True
            )
            
            # 3. 设置PEFT配置
            self.logger.info("正在设置PEFT配置...")
            peft_config = setup_peft_config(self.config)
            self.model = get_peft_model(self.model, peft_config)
            
            # 打印可训练参数
            self.model.print_trainable_parameters()
            
            # 4. 加载和处理数据
            self.logger.info("正在加载和处理数据...")
            dataset_config = self.config['dataset'].copy()
            self.data_processor = DataProcessorFactory.create_processor(
                dataset_name=dataset_config['dataset_name'],
                tokenizer=self.tokenizer,
                data_path=dataset_config['data_path'],
                max_length=dataset_config.get('max_length', 512),
                **{k: v for k, v in dataset_config.items() 
                   if k not in ['dataset_name', 'data_path', 'max_length']}
            )
            
            self.train_dataset = self.data_processor.get_train_dataset()
            
            # 获取验证集（如果存在）
            eval_dataset = None
            try:
                eval_dataset = self.data_processor.get_eval_dataset()
                self.logger.info(f"验证集大小: {len(eval_dataset)}")
            except:
                self.logger.info("没有验证集，仅使用训练集")
            
            self.logger.info(f"训练集大小: {len(self.train_dataset)}")
            
            # 5. 设置数据整理器
            self.data_collator = DataCollatorForSeq2Seq(
                tokenizer=self.tokenizer,
                model=self.model,
                padding=True,
                return_tensors="pt"
            )
            
            # 6. 设置训练参数和创建训练器
            self.setup_trainer(eval_dataset)
            
            # 7. 开始训练
            self.logger.info("开始训练...")
            self.trainer.train()
            
            # 8. 保存模型
            self.logger.info("正在保存模型...")
            self.trainer.save_model()
            self.trainer.save_state()
            
            self.logger.info("✅ 训练完成！")
            
        except Exception as e:
            self.logger.error(f"训练过程中发生错误: {e}")
            raise
    
    def _setup_device(self):
        """设置设备"""
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
            self.logger.info(f"使用GPU训练: {torch.cuda.get_device_name()}, 数量: {torch.cuda.device_count()}")
        else:
            self.device = torch.device("cpu")
            self.logger.info("使用CPU训练")
    
    def setup_trainer(self, eval_dataset=None):
        """设置训练器"""
        self.logger.info("正在设置训练参数...")
        training_args = setup_training_arguments(self.config, str(self.output_dir))
        
        self.logger.info("正在创建训练器...")
        self.trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=self.train_dataset,
            eval_dataset=eval_dataset,
            data_collator=self.data_collator,
            tokenizer=self.tokenizer,
        )


def main():
    """主函数"""
    try:
        parser = argparse.ArgumentParser(description="UniPEFT: Universal Parameter-Efficient Fine-Tuning")
        parser.add_argument("--config", type=str, required=True, help="配置文件路径")
        parser.add_argument("--local_rank", type=int, default=-1, help="Local rank for distributed training")
        args = parser.parse_args()
        
        # 设置分布式训练环境变量
        if args.local_rank != -1:
            os.environ["LOCAL_RANK"] = str(args.local_rank)
            os.environ["RANK"] = str(args.local_rank)
        
        # 加载配置
        config = load_config(args.config)
        
        # 创建并运行训练器
        trainer = UniPEFTTrainer(config)
        trainer.run()
        
    except KeyboardInterrupt:
        print("\n❌ 训练被用户中断")
    except Exception as e:
        print(f"❌ 训练过程中发生错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
