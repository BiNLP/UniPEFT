# UniPEFT - Universal Parameter-Efficient Fine-Tuning Framework

[中文版README](README.md) | English

🚀 **A modular and extensible framework for fine-tuning Large Language Models using Parameter-Efficient Fine-Tuning (PEFT) techniques like LoRA.**

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![HuggingFace](https://img.shields.io/badge/🤗-Transformers-yellow.svg)](https://huggingface.co/transformers/)

## ✨ Key Features

- 🎯 **Multi-format Support**: Support for Alpaca, conversation, custom, and HuggingFace datasets
- ⚙️ **Easy Configuration**: Configure all training parameters through YAML files
- 🚄 **Efficient Training**: DeepSpeed integration for multi-GPU and distributed training
- 📊 **Complete Monitoring**: Weights & Biases integration for real-time training monitoring
- 🔧 **Modular Design**: Easy to extend and customize, quick addition of new dataset types
- 💾 **Memory Optimization**: Support for gradient checkpointing, mixed precision, model sharding

## 🏗️ Project Structure

```
UniPEFT/
├── main.py                    # Main entry point
├── config.yaml                # Configuration file  
├── data_processor.py          # Data processing classes
├── requirements.txt           # Dependencies
├── launch.sh                  # Launch script
├── README.md                  # Documentation
├── utils/                     # Utility modules
│   ├── __init__.py
│   ├── logger.py             # Logging and wandb setup
│   └── model_utils.py        # Model loading utilities
├── configs/                   # DeepSpeed configurations
│   ├── deepspeed_stage2.json # Stage 2 config
│   └── deepspeed_stage3.json # Stage 3 config
└── examples/                  # Example files
    ├── sample_data.json      # Sample data
    └── config_small.yaml    # Small model config example
```

## 🚀 Quick Start

### 📋 Requirements

- Python 3.8+
- CUDA 11.8+ (recommended)
- 8GB+ GPU memory (minimum)

### 📦 Installation

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/UniPEFT.git
cd UniPEFT

# Install dependencies
pip install -r requirements.txt
```

### 🎯 Data Preparation

Support for various data formats:

**Alpaca Format** (`dataset_name: "alpaca"`):
```json
[
    {
        "instruction": "Explain the concept of machine learning",
        "input": "",
        "output": "Machine learning is a branch of artificial intelligence..."
    }
]
```

**Conversation Format** (`dataset_name: "conversation"`):
```json
[
    {
        "conversations": [
            {"from": "human", "value": "Hello"},
            {"from": "gpt", "value": "Hello! How can I help you?"}
        ]
    }
]
```

### ⚙️ Configuration

Edit the `config.yaml` file:

```yaml
# Model configuration
model_name: "Qwen/Qwen2.5-7B-Instruct"
max_length: 2048

# LoRA configuration
lora_r: 16
lora_alpha: 32
lora_dropout: 0.1

# Training configuration
num_train_epochs: 3
per_device_train_batch_size: 4
learning_rate: 2.0e-4

# Data configuration
dataset_name: "alpaca"
data_path: "./data/train.json"
```

### 🏃‍♂️ Start Training

**Single GPU:**
```bash
python main.py --config config.yaml
```

**Multi-GPU:**
```bash
# Using launch script
./launch.sh config.yaml 4  # 4 GPUs

# Or directly with DeepSpeed
deepspeed main.py --config config.yaml
```

## 🔧 Extending with New Datasets

Simply inherit from `BaseDataProcessor` and implement two methods:

```python
class MyDataProcessor(BaseDataProcessor):
    def load_raw_data(self):
        # Data loading logic
        pass
    
    def format_example(self, example):
        # Format single example
        return {
            'instruction': example['question'],
            'input': '',
            'output': example['answer']
        }
```

## 📊 Monitoring

### Weights & Biases
```yaml
use_wandb: true
wandb_project: "my-llm-finetune"
wandb_run_name: "experiment-1"
```

Set environment variable:
```bash
export WANDB_API_KEY="your-api-key"
```

## ⚡ Performance Optimization

### Memory Optimization
1. Gradient checkpointing: Automatically enabled
2. DeepSpeed ZeRO: Configure deepspeed_config
3. Reduce batch size, increase gradient accumulation steps

### Speed Optimization
1. Use bf16 (newer hardware) or fp16
2. Increase dataloader_num_workers
3. Use Flash Attention (if supported)

## ❓ FAQ

### Q: Out of memory?
A: 
1. Reduce batch size
2. Enable DeepSpeed ZeRO
3. Use gradient checkpointing
4. Consider quantization

### Q: How to choose LoRA parameters?
A:
- rank: 8-64, larger rank = more expressive but more parameters
- alpha: Usually 2x the rank
- target_modules: Include all linear layers for best results

## 🤝 Contributing

We welcome contributions of all kinds! Please follow these steps:

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

MIT License - see [LICENSE](LICENSE) file for details

## 🙏 Acknowledgments

- [Hugging Face Transformers](https://github.com/huggingface/transformers)
- [PEFT](https://github.com/huggingface/peft)
- [DeepSpeed](https://github.com/microsoft/DeepSpeed)
- [Weights & Biases](https://wandb.ai/)

## 📞 Contact

If you have any questions or suggestions:
- Submit an [Issue](https://github.com/YOUR_USERNAME/UniPEFT/issues)
- Start a [Discussion](https://github.com/YOUR_USERNAME/UniPEFT/discussions)

---

⭐ If this project helps you, please give us a star!
