# 增量训练SFT使用指南

## 概述

增量训练SFT是UniPEFT的一个扩展功能，允许您在已有模型基础上进行全参数微调，而不使用LoRA等PEFT方法。这对于需要保持模型完整性或追求最佳性能的场景非常有用。

## 主要特性

- **全参数微调**: 直接微调模型所有参数，不使用LoRA
- **从检查点继续**: 支持从已有的微调模型检查点开始增量训练
- **层级冻结**: 可选择冻结特定层以避免灾难性遗忘
- **层级学习率**: 为不同层设置不同的学习率
- **渐进式解冻**: 逐步解冻更多层进行训练
- **检查点恢复**: 支持从中断的训练中恢复

## 快速开始

### 1. 基础增量训练

```bash
# 使用默认配置进行增量训练
./launch_incremental_sft.sh

# 使用自定义配置
./launch_incremental_sft.sh -c ./examples/config_incremental_sft.yaml
```

### 2. 多GPU分布式训练

```bash
# 使用4个GPU进行分布式训练
./launch_incremental_sft.sh -c ./examples/config_incremental_sft.yaml -g 4
```

### 3. 从检查点恢复训练

```bash
# 从检查点恢复训练
./launch_incremental_sft.sh -c ./examples/config_incremental_resume.yaml
```

## 配置文件说明

### 基础配置结构

```yaml
# Model Configuration
model:
  model_name: "原始预训练模型路径"
  base_model_path: "可选：已有微调模型检查点路径"
  device_map: "auto"

# Dataset Configuration  
dataset:
  dataset_name: "数据集类型"
  data_path: "数据路径"
  max_length: 2048

# 增量训练特有配置
incremental:
  freeze_layers: []           # 要冻结的层
  layer_lr_decay: 1.0        # 层级学习率衰减
  progressive_unfreezing: false

# Training Configuration
training:
  output_dir: "./output/incremental-sft"
  epochs: 3
  batch_size: 2
  learning_rate: 1e-5        # 建议使用较小的学习率
  resume_from_checkpoint: null
```

### 高级配置选项

#### 1. 层级冻结
```yaml
incremental:
  freeze_layers: 
    - "embed_tokens"      # 冻结embedding层
    - "layers.0"          # 冻结第0层
    - "layers.1"          # 冻结第1层
```

#### 2. 层级学习率衰减
```yaml
incremental:
  layer_lr_decay: 0.9     # 越深的层学习率越小
```

#### 3. 渐进式解冻
```yaml
incremental:
  progressive_unfreezing: true
  unfreeze_layers_per_epoch: 2  # 每个epoch解冻2层
```

## 使用场景

### 1. 领域适应
在通用模型基础上针对特定领域进行微调：

```yaml
model:
  model_name: "Qwen/Qwen2.5-7B-Instruct"
  base_model_path: null

incremental:
  freeze_layers: ["embed_tokens"]  # 保持词嵌入不变
  layer_lr_decay: 0.95             # 保守的学习率策略
```

### 2. 多阶段训练
分阶段进行增量训练：

```yaml
# 第一阶段：冻结大部分层
incremental:
  freeze_layers: ["layers.0", "layers.1", "layers.2", "layers.3"]
  learning_rate: 1e-5

# 第二阶段：解冻更多层
incremental:
  freeze_layers: ["layers.0", "layers.1"]
  learning_rate: 5e-6
```

### 3. 继续训练
从已有检查点继续训练新数据：

```yaml
model:
  base_model_path: "./output/previous-model/checkpoint-1000"

training:
  resume_from_checkpoint: "./output/previous-model/checkpoint-1000"
  learning_rate: 5e-6  # 使用更小的学习率
```

## 最佳实践

### 1. 学习率设置
- **首次增量训练**: 1e-5 到 5e-5
- **继续训练**: 5e-6 到 1e-5
- **领域适应**: 1e-6 到 1e-5

### 2. 批量大小
- 由于是全参数训练，建议使用较小的batch size
- 通过gradient_accumulation_steps增加有效batch size
- 单卡推荐: batch_size=1-2, gradient_accumulation_steps=8-16

### 3. 内存优化
```yaml
training:
  gradient_checkpointing: true
  fp16: true  # 或bf16: true

deepspeed:
  enabled: true
  config_file: "./ds_config/deepspeed_stage2.json"
```

### 4. 监控和调试
```yaml
wandb:
  enabled: true
  project: "your-project"
  tags: ["incremental-sft"]

training:
  logging_steps: 10
  save_steps: 200  # 频繁保存检查点
```

## 故障排除

### 1. 内存不足
- 减小batch_size
- 启用gradient_checkpointing
- 使用DeepSpeed ZeRO Stage 2/3
- 启用optimizer offload

### 2. 训练不稳定
- 降低学习率
- 增加warmup_steps
- 使用layer_lr_decay
- 冻结部分层

### 3. 性能问题
- 使用bf16而不是fp16（如果硬件支持）
- 调整num_workers
- 启用group_by_length

## 与LoRA训练的对比

| 特性 | 增量SFT | LoRA训练 |
|------|---------|-----------|
| 参数效率 | 低（全参数） | 高（少量参数） |
| 训练速度 | 慢 | 快 |
| 内存需求 | 高 | 低 |
| 最终性能 | 最佳 | 良好 |
| 部署复杂度 | 简单 | 需要合并 |

## 示例命令

```bash
# 基础增量训练
./launch_incremental_sft.sh -c examples/config_incremental_sft.yaml

# 4卡分布式训练
./launch_incremental_sft.sh -c examples/config_incremental_sft.yaml -g 4

# 从检查点恢复
./launch_incremental_sft.sh -c examples/config_incremental_resume.yaml

# 查看帮助
./launch_incremental_sft.sh -h
```

## 注意事项

1. **内存需求**: 增量训练需要更多GPU内存，建议至少24GB显存
2. **学习率**: 使用比预训练更小的学习率避免灾难性遗忘
3. **数据质量**: 确保增量训练数据质量高，避免模型退化
4. **定期评估**: 在验证集上定期评估，防止过拟合
5. **检查点管理**: 保存多个检查点，便于回滚到最佳状态
