#!/usr/bin/env python3
"""
LoRA 权重合并脚本
将 LoRA 训练的权重与原模型合并，输出完整的模型权重
"""

import os
import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel, PeftConfig
import logging

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def merge_lora_weights(
    base_model_path: str,
    lora_adapter_path: str,
    output_path: str,
    device_map: str = "auto",
    torch_dtype: str = "float16"
):
    """
    合并 LoRA 权重到基础模型
    
    Args:
        base_model_path: 基础模型路径
        lora_adapter_path: LoRA adapter 路径
        output_path: 输出模型路径
        device_map: 设备映射
        torch_dtype: 数据类型
    """
    
    logger.info("🚀 开始 LoRA 权重合并...")
    
    # 1. 检查路径
    if not os.path.exists(base_model_path):
        raise FileNotFoundError(f"基础模型路径不存在: {base_model_path}")
    
    if not os.path.exists(lora_adapter_path):
        raise FileNotFoundError(f"LoRA adapter 路径不存在: {lora_adapter_path}")
    
    # 检查必要的 LoRA 文件
    adapter_config_path = os.path.join(lora_adapter_path, "adapter_config.json")
    adapter_model_path = os.path.join(lora_adapter_path, "adapter_model.safetensors")
    
    if not os.path.exists(adapter_config_path):
        raise FileNotFoundError(f"adapter_config.json 不存在: {adapter_config_path}")
    
    if not os.path.exists(adapter_model_path):
        raise FileNotFoundError(f"adapter_model.safetensors 不存在: {adapter_model_path}")
    
    # 2. 设置数据类型
    dtype_map = {
        "float16": torch.float16,
        "float32": torch.float32,
        "bfloat16": torch.bfloat16
    }
    torch_dtype = dtype_map.get(torch_dtype, torch.float16)
    
    logger.info(f"📁 基础模型路径: {base_model_path}")
    logger.info(f"📁 LoRA adapter 路径: {lora_adapter_path}")
    logger.info(f"📁 输出路径: {output_path}")
    logger.info(f"🔧 数据类型: {torch_dtype}")
    logger.info(f"🔧 设备映射: {device_map}")
    
    # 3. 加载 LoRA 配置
    logger.info("📋 加载 LoRA 配置...")
    peft_config = PeftConfig.from_pretrained(lora_adapter_path)
    logger.info(f"LoRA 配置: {peft_config}")
    
    # 4. 加载基础模型
    logger.info("🔄 加载基础模型...")
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        torch_dtype=torch_dtype,
        device_map=device_map,
        trust_remote_code=True,
        low_cpu_mem_usage=True
    )
    
    logger.info(f"基础模型参数量: {base_model.num_parameters():,}")
    
    # 5. 加载 LoRA 模型
    logger.info("🔄 加载 LoRA adapter...")
    model_with_lora = PeftModel.from_pretrained(
        base_model,
        lora_adapter_path,
        torch_dtype=torch_dtype
    )
    
    logger.info("LoRA adapter 加载完成")
    
    # 6. 合并权重
    logger.info("🔗 合并 LoRA 权重到基础模型...")
    merged_model = model_with_lora.merge_and_unload()
    
    logger.info("权重合并完成")
    
    # 7. 加载分词器
    logger.info("🔄 加载分词器...")
    tokenizer = AutoTokenizer.from_pretrained(
        base_model_path,
        trust_remote_code=True
    )
    
    # 8. 创建输出目录
    os.makedirs(output_path, exist_ok=True)
    
    # 9. 保存合并后的模型
    logger.info("💾 保存合并后的模型...")
    merged_model.save_pretrained(
        output_path,
        safe_serialization=True,  # 使用 safetensors 格式
        max_shard_size="5GB"  # 限制单个文件大小
    )
    
    # 10. 保存分词器
    logger.info("💾 保存分词器...")
    tokenizer.save_pretrained(output_path)
    
    # 11. 验证保存的模型
    logger.info("✅ 验证保存的模型...")
    saved_files = os.listdir(output_path)
    logger.info(f"保存的文件: {saved_files}")
    
    # 检查关键文件
    key_files = ["config.json", "tokenizer_config.json"]
    for file in key_files:
        if file in saved_files:
            logger.info(f"✓ {file} 已保存")
        else:
            logger.warning(f"⚠️ {file} 未找到")
    
    # 检查模型权重文件
    weight_files = [f for f in saved_files if f.endswith(('.safetensors', '.bin'))]
    if weight_files:
        logger.info(f"✓ 模型权重文件: {weight_files}")
    else:
        logger.error("❌ 没有找到模型权重文件!")
    
    logger.info(f"🎉 LoRA 权重合并完成! 输出路径: {output_path}")
    
    # 12. 可选：测试加载合并后的模型
    try:
        logger.info("🧪 测试加载合并后的模型...")
        test_model = AutoModelForCausalLM.from_pretrained(
            output_path,
            torch_dtype=torch_dtype,
            device_map="cpu",  # 用 CPU 快速测试
            trust_remote_code=True
        )
        logger.info(f"✅ 测试成功! 模型参数量: {test_model.num_parameters():,}")
        del test_model  # 释放内存
    except Exception as e:
        logger.error(f"❌ 测试加载失败: {e}")

def main():
    parser = argparse.ArgumentParser(description="LoRA 权重合并脚本")
    
    parser.add_argument(
        "--base_model_path",
        type=str,
        default="/home/chenzhb/Workspaces/LLMs/Qwen2.5-1.5B-Instruct",
        help="基础模型路径"
    )
    
    parser.add_argument(
        "--lora_adapter_path", 
        type=str,
        default="./output/Qwen2.5-1.5B-Instruct-street-lora",
        help="LoRA adapter 路径"
    )
    
    parser.add_argument(
        "--output_path",
        type=str,
        default="./output/Qwen2.5-1.5B-Instruct-street-merged",
        help="输出模型路径"
    )
    
    parser.add_argument(
        "--device_map",
        type=str,
        default="auto",
        help="设备映射策略"
    )
    
    parser.add_argument(
        "--torch_dtype",
        type=str,
        default="float16",
        choices=["float16", "float32", "bfloat16"],
        help="模型数据类型"
    )
    
    args = parser.parse_args()
    
    # 执行合并
    merge_lora_weights(
        base_model_path=args.base_model_path,
        lora_adapter_path=args.lora_adapter_path,
        output_path=args.output_path,
        device_map=args.device_map,
        torch_dtype=args.torch_dtype
    )

if __name__ == "__main__":
    main()
