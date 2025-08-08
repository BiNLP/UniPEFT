# Qwen2.5 模型层冻结配置指南

## 🏗️ Qwen2.5 模型结构

Qwen2.5 模型的主要组件包括：

```
Qwen2ForCausalLM(
  (model): Qwen2Model(
    (embed_tokens): Embedding(151936, 1536)           # 词嵌入层
    (layers): ModuleList(                             # Transformer层列表
      (0-27): 28 x Qwen2DecoderLayer(                # 共28层
        (self_attn): Qwen2Attention(...)             # 自注意力机制
        (mlp): Qwen2MLP(...)                         # 前馈网络
        (input_layernorm): Qwen2RMSNorm(...)         # 输入层归一化
        (post_attention_layernorm): Qwen2RMSNorm(...) # 注意力后归一化
      )
    )
    (norm): Qwen2RMSNorm(1536)                       # 最终层归一化
  )
  (lm_head): Linear(1536, 151936, bias=False)        # 语言模型头
)
```

## 🔒 可冻结的层类型

### 1. 词嵌入层 (推荐冻结)
```yaml
freeze_layers:
  - "model.embed_tokens"  # 冻结词嵌入，保持词汇语义稳定
```

### 2. Transformer层 (按需冻结)
```yaml
freeze_layers:
  # 冻结前几层（保持底层特征提取能力）
  - "model.layers.0"
  - "model.layers.1" 
  - "model.layers.2"
  - "model.layers.3"
  
  # 或者冻结后几层（保持高层语义理解）
  # - "model.layers.24"
  # - "model.layers.25"
  # - "model.layers.26"
  # - "model.layers.27"
```

### 3. 注意力机制组件
```yaml
freeze_layers:
  # 冻结所有层的注意力机制
  - "model.layers.*.self_attn"
  
  # 冻结特定层的注意力
  # - "model.layers.0.self_attn"
  # - "model.layers.1.self_attn"
```

### 4. 前馈网络 (MLP)
```yaml
freeze_layers:
  # 冻结所有层的MLP
  - "model.layers.*.mlp"
  
  # 冻结特定层的MLP
  # - "model.layers.0.mlp"
  # - "model.layers.1.mlp"
```

### 5. 层归一化
```yaml
freeze_layers:
  # 冻结最终层归一化
  - "model.norm"
  
  # 冻结所有输入层归一化
  # - "model.layers.*.input_layernorm"
  
  # 冻结所有注意力后归一化  
  # - "model.layers.*.post_attention_layernorm"
```

### 6. 语言模型头 (通常不推荐冻结)
```yaml
freeze_layers:
  # - "lm_head"  # 不推荐冻结，会影响token生成能力
```

## 🎯 常用冻结策略

### 策略1: 保守策略 (推荐新手)
```yaml
freeze_layers:
  - "model.embed_tokens"     # 保持词汇语义
  - "model.layers.0"         # 保持底层特征
  - "model.layers.1"
  - "model.layers.2"
```

### 策略2: 中等策略
```yaml
freeze_layers:
  - "model.embed_tokens"     # 冻结embedding
  - "model.layers.0"         # 冻结前4层
  - "model.layers.1"
  - "model.layers.2"
  - "model.layers.3"
  - "model.norm"             # 冻结最终归一化
```

### 策略3: 激进策略 (适合领域适应)
```yaml
freeze_layers:
  - "model.embed_tokens"
  - "model.layers.0"         # 冻结前一半层
  - "model.layers.1"
  - "model.layers.2"
  - "model.layers.3"
  - "model.layers.4"
  - "model.layers.5"
  - "model.layers.6"
  - "model.layers.7"
  - "model.layers.8"
  - "model.layers.9"
  - "model.layers.10"
  - "model.layers.11"
  - "model.layers.12"
  - "model.layers.13"
```

### 策略4: 只训练顶层 (快速适应)
```yaml
freeze_layers:
  - "model.embed_tokens"
  - "model.layers.0"         # 冻结除最后4层外的所有层
  - "model.layers.1"
  - "model.layers.2"
  - "model.layers.3"
  - "model.layers.4"
  - "model.layers.5"
  - "model.layers.6"
  - "model.layers.7"
  - "model.layers.8"
  - "model.layers.9"
  - "model.layers.10"
  - "model.layers.11"
  - "model.layers.12"
  - "model.layers.13"
  - "model.layers.14"
  - "model.layers.15"
  - "model.layers.16"
  - "model.layers.17"
  - "model.layers.18"
  - "model.layers.19"
  - "model.layers.20"
  - "model.layers.21"
  - "model.layers.22"
  - "model.layers.23"
  # 只训练最后4层: layers.24, 25, 26, 27
```

## 🔍 通配符模式

支持使用通配符 `*` 来匹配多个层：

```yaml
freeze_layers:
  # 冻结前10层的所有组件
  - "model.layers.[0-9].self_attn"
  - "model.layers.[0-9].mlp"
  
  # 冻结所有层的注意力机制
  - "model.layers.*.self_attn"
  
  # 冻结所有层归一化
  - "model.layers.*.input_layernorm"
  - "model.layers.*.post_attention_layernorm"
```

## 💡 选择建议

1. **首次尝试**: 使用策略1，冻结embedding和前几层
2. **显存有限**: 使用策略4，只训练顶层
3. **领域适应**: 使用策略2或3，冻结更多底层
4. **精细控制**: 自定义组合，针对特定任务优化

## ⚠️ 注意事项

1. 冻结的层越多，训练速度越快，但可能影响适应性
2. 不要冻结 `lm_head`，除非有特殊需求
3. 可以先用较多冻结层训练，再逐步解冻进行精调
4. 根据训练效果调整冻结策略
