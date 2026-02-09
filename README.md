# CS336 Spring 2025 Assignment 1: Basics

For a full description of the assignment, see the assignment handout at
[cs336_spring2025_assignment1_basics.pdf](./cs336_spring2025_assignment1_basics.pdf)

If you see any issues with the assignment handout or code, please feel free to
raise a GitHub issue or open a pull request with a fix.

## 项目概述 / Project Overview

This repository contains a complete implementation of a Transformer-based language model from scratch, including custom neural network components, BPE tokenization, training infrastructure, and text generation capabilities. The project is part of CS336 (Large Language Models) coursework and demonstrates fundamental concepts in modern NLP and deep learning.

这个仓库包含了一个从零开始实现的基于Transformer的语言模型，包括自定义神经网络组件、BPE分词、训练基础设施和文本生成功能。该项目是CS336（大型语言模型）课程作业的一部分，展示了现代NLP和深度学习的基本概念。

## 主要特性 / Key Features

### Neural Network Components / 神经网络组件
- **Linear Layer**: Custom linear transformation module with truncated normal initialization
- **Embedding Layer**: Token embedding module for vocabulary representation
- **RMSNorm**: Root Mean Square Layer Normalization for stable training
- **SwiGLU**: Swish-Gated Linear Unit activation function for feedforward networks
- **RoPE (Rotary Position Embedding)**: Efficient position encoding for transformer models
- **Multi-Head Self-Attention**: Complete attention mechanism with causal masking
- **Transformer Block**: Full transformer layer with attention and feedforward components
- **Transformer Language Model**: Complete autoregressive language model architecture

### Tokenization / 分词
- **BPE Tokenizer**: Byte Pair Encoding tokenizer implementation
- **Pretokenization**: GPT-2 style regex-based text preprocessing
- **Efficient Token Merging**: Optimized pair counting and token merging algorithms

### Training Infrastructure / 训练基础设施
- **AdamW Optimizer**: AdamW optimizer with decoupled weight decay
- **Learning Rate Scheduling**: Cosine annealing with warmup
- **Gradient Clipping**: Gradient norm clipping for training stability
- **Cross-Entropy Loss**: Numerically stable cross-entropy implementation
- **Data Loading**: Memory-mapped dataset loading for efficient training
- **Batch Generation**: Random batch sampling with configurable context length

### Text Generation / 文本生成
- **Temperature Sampling**: Adjustable temperature for controlling randomness
- **Top-p (Nucleus) Sampling**: Probabilistic sampling from nucleus of distribution
- **Autoregressive Decoding**: Token-by-token generation with various sampling strategies

## 安装和设置 / Installation and Setup

### Prerequisites / 前置要求
- Python >= 3.11
- CUDA-compatible GPU (recommended for training)

### Install Dependencies / 安装依赖

```bash
# Using uv (recommended)
uv sync

# Or using pip
pip install -e .
```

## 使用方法 / Usage

### Training a Model / 训练模型

Training uses a YAML configuration file:

```bash
python cs336_basics/Training.py --config_path /path/to/config.yaml
```

Example configuration file structure:
```yaml
model:
  vocab_size: 10000
  d_model: 512
  num_layers: 6
  num_heads: 8
  d_ff: 2048
  context_length: 256

optimizer:
  lr: 1e-3
  betas: [0.9, 0.999]
  weight_decay: 0.01

training:
  data_path: /path/to/tokenized_data.npy
  batch_size: 32
  num_steps: 10000
```

### Text Generation / 文本生成

Use the decode function programmatically:

```python
from cs336_basics.Generate import decode
from cs336_basics.model_module import build_model
import torch

# Load your trained model
model = build_model(vocab_size=10000, d_model=512, num_layers=6, ...)
model.load_state_dict(torch.load('checkpoint.pt'))

# Prepare prompt tokens
prompt_tokens = torch.tensor([[1, 2, 3, 4]])  # Your tokenized prompt

# Generate text
generated = decode(
    model=model,
    prompt_tokens=prompt_tokens,
    max_length=100,
    temperature=0.8,
    top_p=0.9,
    eos_token_id=0,
    device='cuda'
)
```

### Training BPE Tokenizer / 训练BPE分词器

```python
from cs336_basics.BPE_tokenizer import bpe_tokenizer

# Train tokenizer on your corpus
vocab, merges = bpe_tokenizer(
    corpus=your_text_data,
    vocab_size=10000,
    special_tokens=["<|endoftext|>"]
)
```

## 项目结构 / Project Structure

```
cs336_basics/
├── model_module.py          # Neural network components and model architecture
├── Training.py              # Training loop and data loading utilities
├── Generate.py              # Text generation with various sampling strategies
├── BPE_tokenizer.py         # Byte Pair Encoding tokenizer implementation
├── utils.py                 # Optimizer, loss functions, and utilities
├── pretokenization_example.py  # Text preprocessing utilities
└── decode_text.py           # Text decoding utilities

tests/
├── test_model.py            # Tests for model components
├── test_optimizer.py        # Tests for optimization algorithms
├── test_tokenizer.py        # Tests for tokenization
└── test_train_bpe.py        # Tests for BPE training
```

## 技术细节 / Technical Details

### Model Architecture / 模型架构
- **Position Encoding**: Rotary Position Embedding (RoPE) with configurable theta
- **Attention**: Multi-head self-attention with causal masking
- **Feedforward**: SwiGLU activation with configurable hidden dimension
- **Normalization**: RMSNorm applied before attention and feedforward layers
- **Parameter Initialization**: Truncated normal initialization for stability

### Training Features / 训练特性
- **Optimizer**: AdamW with configurable betas and weight decay
- **Learning Rate**: Cosine decay with linear warmup
- **Gradient Clipping**: Global norm clipping across all parameters
- **Mixed Precision**: Support for different dtypes (float32, float16, bfloat16)
- **Memory Efficiency**: Memory-mapped data loading for large datasets

### Generation Strategies / 生成策略
- **Greedy Decoding**: Always select most probable token
- **Temperature Sampling**: Control randomness with temperature parameter
- **Top-p Sampling**: Sample from nucleus of probability distribution
- **Configurable Max Length**: Control generation length with max_length parameter

## 测试 / Testing

Run the test suite to verify all components:

```bash
# Run all tests
uv run pytest

# Run specific test modules
uv run pytest tests/test_model.py
uv run pytest tests/test_tokenizer.py
uv run pytest tests/test_optimizer.py

# Run with verbose output
uv run pytest -v
```

## 依赖项 / Dependencies

Key dependencies include:
- **PyTorch**: Deep learning framework (v2.6.0 for most platforms, v2.2.2 for Intel Macs)
- **einops**: Tensor operations library for elegant reshaping
- **tiktoken**: OpenAI's BPE tokenizer for comparison
- **wandb**: Experiment tracking and visualization
- **tqdm**: Progress bars for training
- **numpy**: Numerical computing
- **pytest**: Testing framework

See [pyproject.toml](./pyproject.toml) for the complete list.

## 许可证 / License

See [LICENSE](./LICENSE) file for details.

## 更新日志 / Changelog

For detailed changes and version history, see [CHANGELOG.md](./CHANGELOG.md).

---

# 一些想法 / Implementation Notes
这个作业我基本实现了模型的大部分内容，除了BPE的工程上的细节懒得去实现了（有点恶心）。
emmm，在写RoPE的时候说实话我感觉比较难去想，但是写出来了之后又会感觉实际上还好，不算太难。其他的模块倒是比较经典，不算难了，维度对不上就用这个uv pytest看一下，简单debug就可以实现了。
最后没有怎么调参，用了pdf中给的最简单的一个配置，生成的文本如下，有点好笑（

# Generated text (sample)
Once upon a time, they saw a big bear. The bear wanted to take the shiny thing from the forest. So, the bear picked up the shiny thing with his teeth and put it in his mouth. The bear was very happy to have the shiny thing.
After a while, the bear started to feel tired. He decided to take a nap under a big tree. While he was napping, a little bird flew down and sat on the bear's back. The bear was happy to see the bear and the shiny thing. They became good friends and play.
