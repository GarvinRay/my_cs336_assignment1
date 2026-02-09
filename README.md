# CS336 Spring 2025 Assignment 1: Basics

For a full description of the assignment, see the assignment handout at
[cs336_spring2025_assignment1_basics.pdf](./cs336_spring2025_assignment1_basics.pdf)

## Project Overview 
This repository contains a complete implementation of a Transformer-based language model from scratch, including custom neural network components, BPE tokenization, training infrastructure, and text generation capabilities. The project is part of CS336 (Large Language Models) coursework and demonstrates fundamental concepts in modern NLP and deep learning.

## key Features

### Neural Network Components 
- **Linear Layer**: Custom linear transformation module with truncated normal initialization
- **Embedding Layer**: Token embedding module for vocabulary representation
- **RMSNorm**: Root Mean Square Layer Normalization for stable training
- **SwiGLU**: Swish-Gated Linear Unit activation function for feedforward networks
- **RoPE (Rotary Position Embedding)**: Efficient position encoding for transformer models
- **Multi-Head Self-Attention**: Complete attention mechanism with causal masking
- **Transformer Block**: Full transformer layer with attention and feedforward components
- **Transformer Language Model**: Complete autoregressive language model architecture

### Tokenization (TODO)
- **BPE Tokenizer**: Byte Pair Encoding tokenizer implementation
- **Pretokenization**: GPT-2 style regex-based text preprocessing
- **Efficient Token Merging**: Optimized pair counting and token merging algorithms

### Training Infrastructure 
- **AdamW Optimizer**: AdamW optimizer with decoupled weight decay
- **Learning Rate Scheduling**: Cosine annealing with warmup
- **Gradient Clipping**: Gradient norm clipping for training stability
- **Cross-Entropy Loss**: Numerically stable cross-entropy implementation
- **Data Loading**: Memory-mapped dataset loading for efficient training
- **Batch Generation**: Random batch sampling with configurable context length

### Text Generation
- **Temperature Sampling**: Adjustable temperature for controlling randomness
- **Top-p (Nucleus) Sampling**: Probabilistic sampling from nucleus of distribution
- **Autoregressive Decoding**: Token-by-token generation with various sampling strategies

## Project Structure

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

# 一些想法
这个作业我基本实现了模型的大部分内容，除了BPE的工程上的细节懒得去实现了（有点恶心）。因此我这个部分就跳过了，直接去网上下载了对应的dataset。到时候直接在get_batch函数里面写一下读取就写了。
关于神经网络部分，emmm，在写RoPE的时候说实话我感觉比较难，但是写出来了之后复盘起来又会感觉实际上还好，不算太难。其他的模块倒是比较经典，不算难。在别人的论文代码里面见得多了。不过写的时候倒是一直在想如何设计这些接口，让他变得更加容易去上手，可苦恼了我好久。很多时候就是去参考一下别人的代码结构（其实也参考了部分别人的代码，因为有些不太会写，感觉主要是api不太熟悉的原因？但见一次之后感觉就容易很多了）。
最后实验部分没有怎么调参，用了pdf中给的最简单的一个配置，训练了大约1.5h。（显存只占用了4000mb，但是其实有48G的显存可以用的，开大batchsize应该可以显著加速训练）。
生成的文本如下，有点好笑（

## Generated text (sample)
Once upon a time, they saw a big bear. The bear wanted to take the shiny thing from the forest. So, the bear picked up the shiny thing with his teeth and put it in his mouth. The bear was very happy to have the shiny thing.
After a while, the bear started to feel tired. He decided to take a nap under a big tree. While he was napping, a little bird flew down and sat on the bear's back. The bear was happy to see the bear and the shiny thing. They became good friends and play.
