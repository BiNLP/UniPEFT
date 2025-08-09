#!/usr/bin/env python3
"""
增量训练SFT模块
支持在已有模型基础上进行增量微调，而不使用LoRA等PEFT方法
"""

import os
import sys
import argparse
import logging
from pathlib import Path
from typing import Optional, Dict, Any

import yaml
import torch
from transformers import Trainer, TrainingArguments, DataCollatorForLanguageModeling
from transformers import AutoModelForCausalLM, AutoTokenizer

# 添加当前目录到Python路径
current_dir = Path(__file__).parent
project_root = current_dir.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(current_dir))

from data import DataProcessorFactory
from utils import setup_logger, log_config
from model import load_model_and_tokenizer


class IncrementalSFTTrainer:
    """增量训练SFT训练器"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = setup_logger(config.get('logging', {}))
        self.output_dir = Path(config['training']['output_dir'])
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 记录配置信息
        log_config(config, self.logger)
        
    def run(self):
        """运行增量训练"""
        try:
            self.logger.info("🚀 开始增量训练")
            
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
            
            # 加载基础模型
            base_model_path = model_config.get('base_model_path')
            if base_model_path and os.path.exists(base_model_path):
                self.logger.info(f"从已有检查点加载模型: {base_model_path}")
                self.model, self.tokenizer = self._load_from_checkpoint(
                    base_model_path, model_config, device_map
                )
            else:
                self.logger.info("加载原始预训练模型")
                self.model, self.tokenizer = load_model_and_tokenizer(
                    model_name=model_config['model_name'],
                    max_length=self.config['dataset'].get('max_length', 512),
                    device_map=device_map,
                    trust_remote_code=True
                )
            
            # 设置增量训练参数
            self._setup_incremental_training()
            
            # 3. 加载和处理数据
            self.logger.info("正在加载和处理数据...")
            dataset_config = self.config['dataset'].copy()
            self.data_processor = DataProcessorFactory.create_processor(
                dataset_name=dataset_config['dataset_name'],
                tokenizer=self.tokenizer,
                data_path=dataset_config['data_path'],
                max_length=dataset_config.get('max_length', 512),
                training_mode="causal",  # 增量训练使用因果语言建模
                **{k: v for k, v in dataset_config.items() 
                   if k not in ['dataset_name', 'data_path', 'max_length']}
            )
            
            self.train_dataset = self.data_processor.get_train_dataset()
            self.logger.info(f"训练集大小: {len(self.train_dataset)}")
            
            # 获取验证集（如果存在）
            eval_dataset = None
            try:
                eval_dataset = self.data_processor.get_eval_dataset()
                self.logger.info(f"验证集大小: {len(eval_dataset)}")
            except:
                self.logger.info("没有验证集，仅使用训练集")
            
            self.logger.info(f"训练集大小: {len(self.train_dataset)}")
            
            # 4. 设置数据整理器
            # 使用transformers提供的标准DataCollatorForLanguageModeling
            # 这个数据整理器专门用于因果语言建模，会自动处理padding和labels
            self.data_collator = DataCollatorForLanguageModeling(
                tokenizer=self.tokenizer,
                mlm=False,  # 不使用MLM（masked language modeling），而是用因果语言建模
                pad_to_multiple_of=None,  # 不需要padding到特定倍数
                return_tensors="pt"  # 返回PyTorch张量
            )
            
            # 5. 设置训练参数和创建训练器
            self.setup_trainer(eval_dataset)
            
            # 6. 开始训练
            self.logger.info("开始增量训练...")
            
            # 如果指定了resume_from_checkpoint，则从检查点恢复
            resume_from_checkpoint = self.config['training'].get('resume_from_checkpoint')
            if resume_from_checkpoint and os.path.exists(resume_from_checkpoint):
                self.logger.info(f"从检查点恢复训练: {resume_from_checkpoint}")
                self.trainer.train(resume_from_checkpoint=resume_from_checkpoint)
            else:
                self.trainer.train()
            
            # 7. 保存模型
            self.logger.info("正在保存模型...")
            self.trainer.save_model()
            self.trainer.save_state()
            
            # 保存完整模型（包括tokenizer）
            final_model_path = self.output_dir / "final_model"
            self.model.save_pretrained(final_model_path)
            self.tokenizer.save_pretrained(final_model_path)
            self.logger.info(f"完整模型已保存到: {final_model_path}")
            
            self.logger.info("✅ 增量训练完成！")
            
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
    
    def _load_from_checkpoint(self, checkpoint_path: str, model_config: Dict[str, Any], device_map: str):
        """从检查点加载模型"""
        self.logger.info(f"从检查点加载模型: {checkpoint_path}")
        
        # 加载tokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            checkpoint_path,
            trust_remote_code=True,
            padding_side="right",
            model_max_length=self.config['dataset'].get('max_length', 1024)
        )
        
        # 添加pad token如果缺失
        if tokenizer.pad_token is None:
            if tokenizer.eos_token is not None:
                tokenizer.pad_token = tokenizer.eos_token
            else:
                tokenizer.add_special_tokens({'pad_token': '[PAD]'})
        
        # 加载模型
        model = AutoModelForCausalLM.from_pretrained(
            checkpoint_path,
            device_map=device_map,
            trust_remote_code=True,
            torch_dtype=torch.float16,
            use_cache=False
        )
        
        # 调整tokenizer大小（如果需要）
        if len(tokenizer) != model.config.vocab_size:
            model.resize_token_embeddings(len(tokenizer))
            self.logger.info(f"调整token embeddings大小到: {len(tokenizer)}")
        
        return model, tokenizer
    
    def _setup_incremental_training(self):
        """设置增量训练参数"""
        incremental_config = self.config.get('incremental', {})
        
        # 冻结部分层（如果指定）
        freeze_layers = incremental_config.get('freeze_layers', [])
        if freeze_layers:
            self.logger.info(f"🔒 准备冻结层: {freeze_layers}")
            
            frozen_count = 0
            total_params = 0
            frozen_param_names = []
            trainable_param_names = []
            
            for name, param in self.model.named_parameters():
                total_params += 1
                should_freeze = False
                
                # 检查参数名是否匹配任何冻结层模式
                for freeze_pattern in freeze_layers:
                    # 使用更精确的匹配逻辑
                    if freeze_pattern == "model.embed_tokens" and name.startswith("model.embed_tokens"):
                        should_freeze = True
                        break
                    elif freeze_pattern.startswith("model.layers.") and "layers." in name:
                        # 提取层号进行精确匹配
                        try:
                            pattern_layer = freeze_pattern.split("model.layers.")[1]
                            if name.startswith(f"model.layers.{pattern_layer}."):
                                should_freeze = True
                                break
                        except:
                            # 如果解析失败，使用原始匹配
                            if freeze_pattern in name:
                                should_freeze = True
                                break
                    elif freeze_pattern in name:
                        should_freeze = True
                        break
                
                if should_freeze:
                    param.requires_grad = False
                    frozen_count += 1
                    frozen_param_names.append(name)
                    self.logger.debug(f"❄️ 冻结: {name}")
                else:
                    param.requires_grad = True
                    trainable_param_names.append(name)
                    self.logger.debug(f"🔥 训练: {name}")
            
            self.logger.info(f"🔒 冻结了 {frozen_count}/{total_params} 个参数")
            
            # 输出一些示例来验证
            if frozen_param_names:
                self.logger.info(f"🔒 冻结参数示例: {frozen_param_names[:5]}...")
            if trainable_param_names:
                self.logger.info(f"🔥 可训练参数示例: {trainable_param_names[:5]}...")
            
            # 验证具体的层冻结情况
            layer_status = {}
            for name, param in self.model.named_parameters():
                if "layers." in name:
                    layer_num = name.split("layers.")[1].split(".")[0]
                    if layer_num not in layer_status:
                        layer_status[layer_num] = {"frozen": 0, "trainable": 0}
                    
                    if param.requires_grad:
                        layer_status[layer_num]["trainable"] += 1
                    else:
                        layer_status[layer_num]["frozen"] += 1
            
            # 输出层级冻结状态
            for layer_num in sorted(layer_status.keys(), key=lambda x: int(x) if x.isdigit() else float('inf')):
                status = layer_status[layer_num]
                total_layer_params = status["frozen"] + status["trainable"]
                if total_layer_params > 0:
                    frozen_ratio = status["frozen"] / total_layer_params * 100
                    if frozen_ratio == 100:
                        self.logger.info(f"🔒  Layer {layer_num}: 完全冻结 ({status['frozen']}/{total_layer_params})")
                    elif frozen_ratio == 0:
                        self.logger.info(f"🔥  Layer {layer_num}: 完全训练 ({status['trainable']}/{total_layer_params})")
                    else:
                        self.logger.info(f"📊 Layer {layer_num}: 部分冻结 (冻结:{status['frozen']}, 训练:{status['trainable']})")
        
        # 设置学习率衰减（针对不同层）
        layer_lr_decay = incremental_config.get('layer_lr_decay', 1.0)
        if layer_lr_decay != 1.0:
            self.logger.info(f"使用层级学习率衰减: {layer_lr_decay}")
            self._setup_layer_lr_decay(layer_lr_decay)
        
        # 启用梯度检查点以节省内存
        if hasattr(self.model, 'gradient_checkpointing_enable'):
            self.model.gradient_checkpointing_enable()
            self.logger.info("启用梯度检查点")
        
        # 打印可训练参数
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in self.model.parameters())
        self.logger.info(f"📊 可训练参数: {trainable_params:,}")
        self.logger.info(f"📊 总参数: {total_params:,}")
        self.logger.info(f"📊 可训练比例: {trainable_params/total_params*100:.2f}%")
        
        # 如果可训练比例太高，给出警告
        trainable_ratio = trainable_params/total_params
        if trainable_ratio > 0.8:
            self.logger.warning(f"⚠️ 可训练参数比例过高 ({trainable_ratio*100:.1f}%)，可能不是真正的增量训练!")
            self.logger.warning("⚠️ 建议检查 freeze_layers 配置是否正确")
        elif trainable_ratio < 0.1:
            self.logger.info(f"✅ 增量训练设置合理，只训练 {trainable_ratio*100:.1f}% 的参数")
        else:
            self.logger.info(f"✅ 中等程度增量训练，训练 {trainable_ratio*100:.1f}% 的参数")
    
    def _setup_layer_lr_decay(self, decay_factor: float):
        """设置层级学习率衰减"""
        # 这个功能需要在optimizer中实现，这里只是记录
        self.layer_lr_decay = decay_factor
    
    def setup_trainer(self, eval_dataset=None):
        """设置训练器"""
        self.logger.info("正在设置训练参数...")
        training_args = self._setup_training_arguments()
        
        self.logger.info("正在创建训练器...")
        
        # 如果有层级学习率衰减，需要自定义optimizer
        optimizer = None
        if hasattr(self, 'layer_lr_decay') and self.layer_lr_decay != 1.0:
            optimizer = self._create_layered_optimizer()
        
        trainer_kwargs = {
            'model': self.model,
            'args': training_args,
            'train_dataset': self.train_dataset,
            'eval_dataset': eval_dataset,
            'data_collator': self.data_collator,
            'tokenizer': self.tokenizer,
        }
        
        if optimizer:
            trainer_kwargs['optimizers'] = (optimizer, None)
        
        self.trainer = Trainer(**trainer_kwargs)
    
    def _create_layered_optimizer(self):
        """创建层级学习率优化器"""
        from torch.optim import AdamW
        
        base_lr = float(self.config['training']['learning_rate'])
        decay_factor = self.layer_lr_decay
        
        # 获取模型层数
        layer_names = []
        for name, _ in self.model.named_parameters():
            if 'layers.' in name:
                layer_num = name.split('layers.')[1].split('.')[0]
                if layer_num.isdigit():
                    layer_names.append(int(layer_num))
        
        if layer_names:
            max_layer = max(layer_names)
            self.logger.info(f"检测到 {max_layer + 1} 层，应用层级学习率衰减")
        else:
            self.logger.warning("未检测到标准层结构，使用统一学习率")
            return None
        
        # 创建参数组
        param_groups = []
        for layer_id in range(max_layer + 1):
            layer_params = []
            layer_lr = base_lr * (decay_factor ** (max_layer - layer_id))
            
            for name, param in self.model.named_parameters():
                if param.requires_grad and f'layers.{layer_id}.' in name:
                    layer_params.append(param)
            
            if layer_params:
                param_groups.append({
                    'params': layer_params,
                    'lr': layer_lr,
                    'weight_decay': float(self.config['training'].get('weight_decay', 0.01))
                })
                self.logger.info(f"层 {layer_id}: lr={layer_lr:.2e}, 参数数量={len(layer_params)}")
        
        # 添加其他参数（非层参数）
        other_params = []
        for name, param in self.model.named_parameters():
            if param.requires_grad and 'layers.' not in name:
                other_params.append(param)
        
        if other_params:
            param_groups.append({
                'params': other_params,
                'lr': base_lr,
                'weight_decay': float(self.config['training'].get('weight_decay', 0.01))
            })
            self.logger.info(f"其他参数: lr={base_lr:.2e}, 参数数量={len(other_params)}")
        
        return AdamW(param_groups)
    
    def _setup_training_arguments(self) -> TrainingArguments:
        """设置训练参数"""
        train_config = self.config['training']
        wandb_config = self.config.get('wandb', {})
        
        # 检查是否使用DeepSpeed
        deepspeed_config = self.config.get('deepspeed', {}).get('config_file')
        if deepspeed_config and self.config.get('deepspeed', {}).get('enabled', False):
            if not os.path.isabs(deepspeed_config):
                deepspeed_config = os.path.abspath(deepspeed_config)
        else:
            deepspeed_config = None
        
        # 设置wandb报告
        report_to = []
        if wandb_config.get('enabled', False):
            report_to.append("wandb")
            if wandb_config.get('project'):
                os.environ["WANDB_PROJECT"] = wandb_config['project']
            if wandb_config.get('run_name'):
                os.environ["WANDB_NAME"] = wandb_config['run_name']
            if wandb_config.get('tags'):
                os.environ["WANDB_TAGS"] = ",".join(wandb_config['tags'])
        
        training_args = TrainingArguments(
            output_dir=str(self.output_dir),
            overwrite_output_dir=True,
            num_train_epochs=int(train_config['epochs']),
            per_device_train_batch_size=int(train_config['batch_size']),
            per_device_eval_batch_size=int(train_config.get('eval_batch_size', train_config['batch_size'])),
            gradient_accumulation_steps=int(train_config.get('gradient_accumulation_steps', 1)),
            learning_rate=float(train_config['learning_rate']),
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
            report_to=report_to,
            run_name=wandb_config.get('run_name'),
            deepspeed=deepspeed_config,
            fp16=train_config.get('fp16', False),
            bf16=train_config.get('bf16', False),
            gradient_checkpointing=train_config.get('gradient_checkpointing', True),
            dataloader_pin_memory=True,
            group_by_length=train_config.get('group_by_length', True),
            ddp_find_unused_parameters=False,
            save_total_limit=train_config.get('save_total_limit', 3),
        )
        
        return training_args


def load_config(config_path: str) -> Dict[str, Any]:
    """加载配置文件"""
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        return config
    except Exception as e:
        raise RuntimeError(f"配置文件加载失败: {e}")


def main():
    """主函数"""
    try:
        parser = argparse.ArgumentParser(description="UniPEFT: 增量训练SFT")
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
        trainer = IncrementalSFTTrainer(config)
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
