#!/usr/bin/env python3
"""
测试冻结层逻辑
"""
import yaml

# 模拟配置
config = {
    'incremental': {
        'freeze_layers': [
            "model.embed_tokens",
            "model.layers.0", "model.layers.1", "model.layers.2", "model.layers.3",
            "model.layers.4", "model.layers.5", "model.layers.6", "model.layers.7",
            "model.layers.8", "model.layers.9", "model.layers.10", "model.layers.11",
            "model.layers.12", "model.layers.13", "model.layers.14", "model.layers.15",
            "model.layers.16", "model.layers.17", "model.layers.18", "model.layers.19",
            "model.layers.20", "model.layers.21"
        ]
    }
}

# 模拟参数名
test_params = [
    "model.embed_tokens.weight",
    "model.layers.21.self_attn.q_proj.weight",
    "model.layers.22.self_attn.q_proj.weight",
    "model.layers.23.self_attn.q_proj.weight",
    "model.layers.27.self_attn.q_proj.weight",
    "model.norm.weight",
    "lm_head.weight"
]

print("=== 冻结逻辑测试 ===")
freeze_layers = config['incremental']['freeze_layers']
print(f"冻结层配置: {freeze_layers}")
print()

for param_name in test_params:
    should_freeze = False
    matching_pattern = None
    
    # 检查参数名是否匹配任何冻结层模式
    for freeze_pattern in freeze_layers:
        if freeze_pattern in param_name:
            should_freeze = True
            matching_pattern = freeze_pattern
            break
    
    status = "❄️ 冻结" if should_freeze else "🔥 训练"
    pattern_info = f" (匹配: {matching_pattern})" if matching_pattern else ""
    print(f"{status}: {param_name}{pattern_info}")
