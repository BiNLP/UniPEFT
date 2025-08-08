#!/usr/bin/env python3
"""
训练问题诊断脚本
"""

import os
import sys
import torch
import yaml
from pathlib import Path

# 添加路径
current_dir = Path(__file__).parent
sys.path.insert(0, str(current_dir))

from src.data import DataProcessorFactory
from src.utils import load_model_and_tokenizer

def diagnose_training_issue(config_path: str):
    """诊断训练问题"""
    
    print("🔍 开始诊断训练问题...")
    
    # 1. 加载配置
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 2. 加载模型和分词器
    print("\n📥 加载模型和分词器...")
    model, tokenizer = load_model_and_tokenizer(
        model_name=config['model']['model_name'],
        max_length=config['dataset'].get('max_length', 512),
        device_map='auto',
        trust_remote_code=True
    )
    
    # 3. 加载数据
    print("\n📊 加载和检查数据...")
    dataset_config = config['dataset'].copy()
    data_processor = DataProcessorFactory.create_processor(
        dataset_name=dataset_config['dataset_name'],
        tokenizer=tokenizer,
        data_path=dataset_config['data_path'],
        max_length=dataset_config.get('max_length', 512),
        **{k: v for k, v in dataset_config.items() 
           if k not in ['dataset_name', 'data_path', 'max_length']}
    )
    
    train_dataset = data_processor.get_train_dataset()
    print(f"训练集大小: {len(train_dataset)}")
    
    # 4. 检查数据样本
    print("\n🔍 检查数据样本...")
    for i in range(min(3, len(train_dataset))):
        sample = train_dataset[i]
        print(f"\n样本 {i+1}:")
        print(f"  input_ids shape: {sample['input_ids'].shape if torch.is_tensor(sample['input_ids']) else len(sample['input_ids'])}")
        print(f"  labels shape: {sample['labels'].shape if torch.is_tensor(sample['labels']) else len(sample['labels'])}")
        
        # 检查input_ids
        if isinstance(sample['input_ids'], list):
            input_ids = torch.tensor(sample['input_ids'])
        else:
            input_ids = sample['input_ids']
            
        if isinstance(sample['labels'], list):
            labels = torch.tensor(sample['labels'])
        else:
            labels = sample['labels']
        
        print(f"  input_ids 前10个: {input_ids[:10].tolist()}")
        print(f"  labels 前10个: {labels[:10].tolist()}")
        
        # 解码查看文本
        text = tokenizer.decode(input_ids, skip_special_tokens=False)
        print(f"  解码文本前200字符: {text[:200]}")
        
        # 检查标签
        valid_labels = labels[labels != -100]
        if len(valid_labels) > 0:
            label_text = tokenizer.decode(valid_labels, skip_special_tokens=False)
            print(f"  标签文本前100字符: {label_text[:100]}")
        else:
            print("  ⚠️ 警告: 没有有效标签!")
    
    # 5. 检查模型前向传播
    print("\n🧠 测试模型前向传播...")
    model.eval()
    
    with torch.no_grad():
        sample = train_dataset[0]
        
        # 准备输入
        if isinstance(sample['input_ids'], list):
            input_ids = torch.tensor(sample['input_ids']).unsqueeze(0)
        else:
            input_ids = sample['input_ids'].unsqueeze(0)
            
        if isinstance(sample['labels'], list):
            labels = torch.tensor(sample['labels']).unsqueeze(0)
        else:
            labels = sample['labels'].unsqueeze(0)
            
        attention_mask = sample.get('attention_mask')
        if attention_mask is not None:
            if isinstance(attention_mask, list):
                attention_mask = torch.tensor(attention_mask).unsqueeze(0)
            else:
                attention_mask = attention_mask.unsqueeze(0)
        
        # 前向传播
        try:
            outputs = model(
                input_ids=input_ids.to(model.device),
                attention_mask=attention_mask.to(model.device) if attention_mask is not None else None,
                labels=labels.to(model.device)
            )
            
            print(f"  损失: {outputs.loss.item():.6f}")
            print(f"  logits shape: {outputs.logits.shape}")
            
            # 检查损失是否正常
            if outputs.loss.item() > 10:
                print("  ⚠️ 警告: 初始损失异常高!")
            elif outputs.loss.item() < 0.1:
                print("  ⚠️ 警告: 初始损失异常低!")
            else:
                print("  ✅ 初始损失看起来正常")
                
        except Exception as e:
            print(f"  ❌ 前向传播出错: {e}")
    
    # 6. 检查学习率
    print(f"\n📈 配置的学习率: {config['training']['learning_rate']}")
    lr = float(config['training']['learning_rate'])
    if lr > 1e-3:
        print("  ⚠️ 警告: 学习率可能过高!")
    elif lr < 1e-6:
        print("  ⚠️ 警告: 学习率可能过低!")
    else:
        print("  ✅ 学习率看起来合理")
    
    # 7. 检查梯度
    print(f"\n🎯 测试梯度计算...")
    model.train()
    
    # 清除之前的梯度
    model.zero_grad()
    
    # 前向传播计算损失
    sample = train_dataset[0]
    if isinstance(sample['input_ids'], list):
        input_ids = torch.tensor(sample['input_ids']).unsqueeze(0)
    else:
        input_ids = sample['input_ids'].unsqueeze(0)
        
    if isinstance(sample['labels'], list):
        labels = torch.tensor(sample['labels']).unsqueeze(0)
    else:
        labels = sample['labels'].unsqueeze(0)
        
    attention_mask = sample.get('attention_mask')
    if attention_mask is not None:
        if isinstance(attention_mask, list):
            attention_mask = torch.tensor(attention_mask).unsqueeze(0)
        else:
            attention_mask = attention_mask.unsqueeze(0)
    
    outputs = model(
        input_ids=input_ids.to(model.device),
        attention_mask=attention_mask.to(model.device) if attention_mask is not None else None,
        labels=labels.to(model.device)
    )
    
    # 反向传播
    loss = outputs.loss
    loss.backward()
    
    # 检查梯度
    grad_norms = []
    trainable_params = 0
    for name, param in model.named_parameters():
        if param.requires_grad and param.grad is not None:
            grad_norm = param.grad.norm().item()
            grad_norms.append(grad_norm)
            trainable_params += 1
    
    if grad_norms:
        avg_grad_norm = sum(grad_norms) / len(grad_norms)
        max_grad_norm = max(grad_norms)
        min_grad_norm = min(grad_norms)
        
        print(f"  可训练参数数量: {trainable_params}")
        print(f"  平均梯度范数: {avg_grad_norm:.6f}")
        print(f"  最大梯度范数: {max_grad_norm:.6f}")
        print(f"  最小梯度范数: {min_grad_norm:.6f}")
        
        if avg_grad_norm < 1e-6:
            print("  ⚠️ 警告: 梯度过小，可能存在梯度消失!")
        elif avg_grad_norm > 1.0:
            print("  ⚠️ 警告: 梯度过大，可能需要梯度裁剪!")
        else:
            print("  ✅ 梯度范数看起来正常")
    else:
        print("  ❌ 错误: 没有计算到梯度!")
    
    print("\n✅ 诊断完成!")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("用法: python debug_training.py <config_path>")
        sys.exit(1)
    
    config_path = sys.argv[1]
    diagnose_training_issue(config_path)
