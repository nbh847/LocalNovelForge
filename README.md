# LocalNovelForge
Train a novel-style continuation model using a local graphics card

# LocalNovelForge

> 用你的本地显卡，训练一个专属的小说风格续写模型

## ✨ 项目简介

LocalNovelForge 是一个面向个人创作者的本地大模型微调工具包。你只需要一台配备 **8GB 显存显卡** 的电脑，就能用自己喜欢的小说风格，训练一个专属的 AI 续写助手。

**所有数据都在本地处理，不上传任何内容，完全隐私可控。**

## 🎯 适用场景

- 投喂你喜欢的小说（网文、经典文学、个人作品等）
- 让 AI 学习作者的文风、叙事节奏、人物对话风格
- 输入一段开头，让 AI 帮你续写符合风格的故事
- 完全本地运行，无需联网，数据不外传

## 🖥️ 硬件要求

| 组件 | 最低要求 | 推荐配置 |
|------|----------|----------|
| GPU | 6GB 显存 | 8GB 显存（RTX 3060 / 4060 / 5060 及以上）|
| 内存 | 16GB | 32GB |
| 硬盘 | 20GB 可用空间 | 50GB 可用空间 |
| 系统 | Windows / Linux / macOS | Windows 10/11 或 Ubuntu 20.04+ |

> 本项目使用 QLoRA 4-bit 量化技术，8GB 显存即可微调 7B 参数模型。

## 🚀 快速开始

## 项目结构
LocalNovelForge/
├── README.md                 # 项目说明文档
├── requirements.txt          # Python 依赖
├── data/
│   ├── raw/                  # 原始小说文本
│   └── processed/            # 处理后的 JSONL 训练数据
├── scripts/
│   ├── prepare_data.py       # 数据预处理脚本
│   └── train.sh              # 训练启动脚本
├── models/                   # 存放下载的基座模型
├── outputs/                  # 训练后的模型权重
└── config/
    └── lora_config.yaml      # LoRA 训练配置

## 备注
- 基座模型
Uncensored 版本（推荐，无内置过滤）
# 下载社区 Uncensored 版本
huggingface-cli download bartowski/Qwen2.5-7B-Instruct-GGUF --local-dir ./models/Qwen2.5-7B-Instruct-Uncensored




### 1. 克隆项目

```bash
git clone https://github.com/yourname/LocalNovelForge.git
cd LocalNovelForge


