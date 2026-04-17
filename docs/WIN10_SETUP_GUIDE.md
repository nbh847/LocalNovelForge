# Windows 10 + RTX 5060 训练指南

本文档说明如何在 Windows 10 + RTX 5060 8GB 环境下设置和训练。

## 环境准备

### 1. 安装 Python

1. 下载 Python 3.10 或 3.11：https://www.python.org/downloads/
2. 安装时勾选 "Add Python to PATH"

### 2. 安装 CUDA

1. 下载 CUDA 12.1 或更高版本：https://developer.nvidia.com/cuda-downloads
2. 安装并验证：`nvcc --version`

### 3. 克隆项目

```bash
git clone https://github.com/yourname/LocalNovelForge.git
cd LocalNovelForge
```

### 4. 创建虚拟环境

```bash
python -m venv venv
venv\Scripts\activate
```

### 5. 安装依赖

```bash
# 安装 Unsloth
pip install "unsloth[cuda12.2_torch2.3] @ git+https://github.com/unslothai/unsloth.git"

# 安装其他依赖
pip install xformers<0.0.26 trl peft accelerate bitsandbytes
pip install datasets pandas jieba pyyaml
```

### 6. 验证 GPU

```bash
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

应该输出：`CUDA available: True`

## 下载基座模型

### 方式1：HuggingFace CLI

```bash
pip install huggingface-hub

huggingface-cli download \
  tensorblock/Qwen2.5-7B-Instruct-Uncensored-GGUF \
  --local-dir ./models/base/Qwen2.5-7B-Instruct-Uncensored
```

### 方式2：ModelScope（国内推荐）

```bash
pip install modelscope

python -c "from modelscope import snapshot_download; snapshot_download('Qwen/Qwen2.5-7B-Instruct', cache_dir='./models')"
```

## 训练流程

### 1. 准备小说

将小说文本放到 `data/raw/` 目录，确保：
- 文件编码为 UTF-8
- 文件名清晰，如 `harry_potter.txt`

### 2. 生成训练数据

```bash
python scripts/generate_samples.py \
  --input ./data/raw/harry_potter.txt \
  --output ./data/processed/harry_potter_train.jsonl \
  --book-name "harry_potter"
```

### 3. 开始训练

```bash
python scripts/train_book.py \
  --input ./data/raw/harry_potter.txt \
  --book-name "harry_potter" \
  --output ./models/adapters/harry_potter
```

训练时间：约 2-4 小时（取决于数据量）

### 4. 测试续写

```bash
python src/continuer.py \
  --adapter harry_potter \
  --context "哈利醒来后，发现自己躺在霍格沃茨的医院病房..." \
  --length 800
```

## 常见问题

### Q1: 显存不足 (OOM)

**解决方案**：

1. 减小 batch size（编辑 `config/train_config.yaml`）：
   ```yaml
   per_device_train_batch_size: 1  # 从 2 改为 1
   ```

2. 减小序列长度：
   ```yaml
   max_seq_length: 1024  # 从 2048 改为 1024
   ```

### Q2: 训练速度慢

**检查**：

1. 确认 GPU 正在使用：
   ```bash
   nvidia-smi
   ```

2. 确认安装了 CUDA 版本的 PyTorch：
   ```bash
   python -c "import torch; print(torch.version.cuda)"
   ```

### Q3: 模型下载慢

**使用镜像**：

```bash
# 设置 HuggingFace 镜像
set HF_ENDPOINT=https://hf-mirror.com

# 然后重新下载
huggingface-cli download ...
```

## 项目文件说明

```
LocalNovelForge/
├── config/
│   └── train_config.yaml     # 训练配置（可调整）
├── scripts/
│   ├── generate_samples.py   # 生成训练样本
│   └── train_book.py         # 训练脚本
├── src/
│   └── continuer.py          # 续写引擎
├── data/
│   ├── raw/                  # 放置原始小说
│   └── processed/            # 生成的训练数据
└── models/
    ├── base/                 # 基座模型（手动下载）
    └── adapters/             # 训练出的适配器
```

## 下一步

训练完成后，可以：

1. **训练更多书籍**：重复步骤 1-3
2. **测试续写**：使用 `continuer.py` 测试效果
3. **优化参数**：调整 `train_config.yaml` 中的参数
4. **继续迭代**：给已有适配器投喂更多内容

## 需要帮助？

- 查看项目文档：`docs/` 目录
- 查看训练指南：`docs/03-plot-expansion-guide.md`
- 常见问题：`docs/03-plot-expansion-guide.md` 第九章
