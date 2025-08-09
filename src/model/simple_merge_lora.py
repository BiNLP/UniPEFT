#!/usr/bin/env python3
"""
简单的 LoRA 权重合并脚本
"""

import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

def simple_merge_lora():
    """简单的一键合并 LoRA 权重"""
    
    # 配置路径
    base_model_path = "/home/chenzhb/Workspaces/LLMs/Qwen2.5-1.5B-Instruct"
    lora_adapter_path = "./output/Qwen2.5-1.5B-Instruct-street-lora"
    output_path = "./output/Qwen2.5-1.5B-Instruct-street-merged"
    
    print("🚀 开始 LoRA 权重合并...")
    print(f"基础模型: {base_model_path}")
    print(f"LoRA adapter: {lora_adapter_path}")
    print(f"输出路径: {output_path}")
    
    # 1. 加载基础模型
    print("\n🔄 加载基础模型...")
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True
    )
    
    # 2. 加载 LoRA adapter
    print("🔄 加载 LoRA adapter...")
    model_with_lora = PeftModel.from_pretrained(
        base_model,
        lora_adapter_path
    )
    
    # 3. 合并权重
    print("🔗 合并权重...")
    merged_model = model_with_lora.merge_and_unload()
    
    # 4. 加载分词器
    print("🔄 加载分词器...")
    tokenizer = AutoTokenizer.from_pretrained(
        base_model_path,
        trust_remote_code=True
    )
    
    # 5. 创建输出目录
    os.makedirs(output_path, exist_ok=True)
    
    # 6. 保存合并后的模型
    print("💾 保存模型...")
    merged_model.save_pretrained(output_path, safe_serialization=True)
    tokenizer.save_pretrained(output_path)
    
    print(f"🎉 完成! 合并后的模型已保存到: {output_path}")
    
    # 7. 显示文件列表
    saved_files = os.listdir(output_path)
    print(f"📁 保存的文件: {saved_files}")

if __name__ == "__main__":
    simple_merge_lora()
