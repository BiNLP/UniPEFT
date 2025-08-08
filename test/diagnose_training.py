#!/usr/bin/env python3
"""
诊断训练数据和模型问题
"""
import sys
import json
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

sys.path.append('/home/chenzhb/Workspaces/UniPEFT/src')
from data import DataProcessorFactory

def diagnose_data_and_model():
    print("🔍 开始诊断训练数据和模型...")
    
    # 1. 检查原始数据
    print("\n=== 1. 检查原始数据 ===")
    data_path = "/home/chenzhb/Workspaces/Datasets/Street-Reasoning-SFT/all"
    
    # 读取几条训练数据
    train_file = Path(data_path) / "train.jsonl"
    with open(train_file, 'r', encoding='utf-8') as f:
        sample_data = []
        for i, line in enumerate(f):
            if i >= 3:  # 只看前3条
                break
            sample_data.append(json.loads(line.strip()))
    
    print(f"数据文件: {train_file}")
    print(f"数据格式示例:")
    for i, data in enumerate(sample_data):
        print(f"  样本 {i+1}: {list(data.keys())}")
        print(f"    内容: {str(data)[:200]}...")
    
    # 2. 检查tokenizer和模型
    print("\n=== 2. 检查tokenizer和模型 ===")
    model_path = "/home/chenzhb/Workspaces/LLMs/Qwen2.5-1.5B-Instruct"
    
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, 
        device_map="cpu", 
        torch_dtype=torch.float32,
        trust_remote_code=True
    )
    
    print(f"模型: {model_path}")
    print(f"词汇表大小: {len(tokenizer)}")
    print(f"Pad token: {tokenizer.pad_token}")
    print(f"EOS token: {tokenizer.eos_token}")
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")
    
    # 3. 检查数据处理器
    print("\n=== 3. 检查数据处理器 ===")
    
    data_processor = DataProcessorFactory.create_processor(
        dataset_name="street",
        tokenizer=tokenizer,
        data_path=data_path,
        max_length=512,  # 先用较短长度测试
        train_split="train",
        eval_split="dev"
    )
    
    # 获取训练数据
    train_dataset = data_processor.get_train_dataset()
    print(f"训练集大小: {len(train_dataset)}")
    
    # 检查处理后的数据
    print("\n=== 4. 检查处理后的数据 ===")
    for i in range(min(3, len(train_dataset))):
        sample = train_dataset[i]
        print(f"\n样本 {i+1}:")
        print(f"  input_ids shape: {len(sample['input_ids'])}")
        print(f"  labels shape: {len(sample['labels'])}")
        print(f"  attention_mask shape: {len(sample['attention_mask'])}")
        
        # 解码输入和标签
        input_text = tokenizer.decode(sample['input_ids'], skip_special_tokens=False)
        
        # 找到有效标签（非-100的部分）
        valid_labels = [id for id in sample['labels'] if id != -100]
        if valid_labels:
            labels_text = tokenizer.decode(valid_labels, skip_special_tokens=False)
        else:
            labels_text = "No valid labels!"
        
        print(f"  输入文本 (前200字符): {input_text[:200]}...")
        print(f"  标签文本 (前200字符): {labels_text[:200]}...")
        print(f"  有效标签数量: {len(valid_labels)} / {len(sample['labels'])}")
        
        # 检查标签是否合理
        if len(valid_labels) == 0:
            print("  ⚠️ 警告: 没有有效标签!")
        elif len(valid_labels) < 10:
            print("  ⚠️ 警告: 有效标签太少!")
    
    # 5. 快速测试模型推理
    print("\n=== 5. 测试模型推理 ===")
    test_input = "你好，请回答以下问题："
    inputs = tokenizer(test_input, return_tensors="pt")
    
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        
    print(f"输入长度: {inputs['input_ids'].shape}")
    print(f"输出logits shape: {logits.shape}")
    print(f"Logits范围: [{logits.min():.3f}, {logits.max():.3f}]")
    
    # 检查概率分布
    probs = torch.softmax(logits[0, -1, :], dim=-1)
    top_probs, top_indices = torch.topk(probs, 5)
    
    print("Top 5 预测tokens:")
    for prob, idx in zip(top_probs, top_indices):
        token = tokenizer.decode([idx])
        print(f"  '{token}': {prob:.4f}")
    
    # 6. 计算一个batch的损失
    print("\n=== 6. 测试损失计算 ===")
    from torch.utils.data import DataLoader
    from transformers import DataCollatorForSeq2Seq
    
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
        return_tensors="pt"
    )
    
    # 创建小batch测试
    small_dataset = [train_dataset[i] for i in range(min(2, len(train_dataset)))]
    dataloader = DataLoader(small_dataset, batch_size=2, collate_fn=data_collator)
    
    batch = next(iter(dataloader))
    print(f"Batch input_ids shape: {batch['input_ids'].shape}")
    print(f"Batch labels shape: {batch['labels'].shape}")
    
    # 计算损失
    with torch.no_grad():
        outputs = model(**batch)
        loss = outputs.loss
        
    print(f"计算出的损失: {loss.item():.4f}")
    
    if loss.item() > 10:
        print("⚠️ 损失异常高!")
    elif loss.item() < 0.1:
        print("⚠️ 损失异常低!")
    else:
        print("✅ 损失在正常范围")

if __name__ == "__main__":
    diagnose_data_and_model()
