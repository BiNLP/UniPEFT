#!/usr/bin/env python3
"""
测试修复后的冻结层逻辑
"""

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
    "model.layers.2.self_attn.q_proj.weight",
    "model.layers.21.self_attn.q_proj.weight", 
    "model.layers.22.self_attn.q_proj.weight",
    "model.layers.23.self_attn.q_proj.weight",
    "model.layers.27.self_attn.q_proj.weight",
    "model.norm.weight",
    "lm_head.weight"
]

print("=== 修复后的冻结逻辑测试 ===")
freeze_layers = config['incremental']['freeze_layers']
print(f"冻结层配置: {freeze_layers}")
print()

for param_name in test_params:
    should_freeze = False
    matching_pattern = None
    
    # 使用修复后的匹配逻辑
    for freeze_pattern in freeze_layers:
        # 使用更精确的匹配逻辑
        if freeze_pattern == "model.embed_tokens" and param_name.startswith("model.embed_tokens"):
            should_freeze = True
            matching_pattern = freeze_pattern
            break
        elif freeze_pattern.startswith("model.layers.") and "layers." in param_name:
            # 提取层号进行精确匹配
            try:
                pattern_layer = freeze_pattern.split("model.layers.")[1]
                if param_name.startswith(f"model.layers.{pattern_layer}."):
                    should_freeze = True
                    matching_pattern = freeze_pattern
                    break
            except:
                # 如果解析失败，使用原始匹配
                if freeze_pattern in param_name:
                    should_freeze = True
                    matching_pattern = freeze_pattern
                    break
        elif freeze_pattern in param_name:
            should_freeze = True
            matching_pattern = freeze_pattern
            break
    
    status = "❄️ 冻结" if should_freeze else "🔥 训练"
    pattern_info = f" (匹配: {matching_pattern})" if matching_pattern else ""
    print(f"{status}: {param_name}{pattern_info}")
    
print("\n=== 预期结果 ===")
print("应该冻结: layers.0-21, embed_tokens")  
print("应该训练: layers.22-27, norm, lm_head")
