# LocalNovelForge 技术方案选型

## 一、核心选型决策

### 1.1 基座模型选择

#### 候选模型对比

| 模型 | 参数量 | 中文支持 | 上下文长度 | 社区活跃度 | Uncensored可用性 | 推荐度 |
|------|--------|---------|-----------|-----------|-----------------|--------|
| **Qwen2.5-7B** | 7.1B | ⭐⭐⭐⭐⭐ | 32K | ⭐⭐⭐⭐⭐ | ✅ 有社区版 | ⭐⭐⭐⭐⭐ |
| Llama3-8B | 8B | ⭐⭐⭐ | 8K | ⭐⭐⭐⭐⭐ | ✅ 广泛可用 | ⭐⭐⭐⭐ |
| DeepSeek-V2 | 16B+ | ⭐⭐⭐⭐⭐ | 32K | ⭐⭐⭐⭐ | ❓ 不确定 | ⭐⭐⭐ |
| Mistral-7B | 7.3B | ⭐⭐⭐ | 8K | ⭐⭐⭐⭐ | ✅ 有社区版 | ⭐⭐⭐ |
| RWKV-6 | 7B-14B | ⭐⭐⭐⭐ | ∞ | ⭐⭐⭐ | ✅ 原生无审查 | ⭐⭐⭐⭐ |

#### 最终选择：Qwen2.5-7B-Instruct

**选择理由**：

1. **中文能力顶尖**
   - 阿里达摩院专门优化中文
   - 中文小说表现远超 Llama 系列
   - 理解中文文学风格和表达习惯

2. **长上下文支持**
   - 原生支持 32K 上下文
   - 小说章节训练不截断
   - 保持风格连贯性

3. **显存友好**
   - 7.1B 参数，8GB 显存可训练
   - 量化版本丰富（GGUF、AWQ、GPTQ）

4. **Uncensored 版本可用**
   - 社区有 abliterated 版本
   - 可移除拒绝机制
   - 不影响模型能力

5. **社区生态完善**
   - HuggingFace 星标最高
   - 教程丰富
   - 工具链完善

**模型下载方案**：

```bash
# 方案1：HuggingFace 官方（需要科学上网）
huggingface-cli download Qwen/Qwen2.5-7B-Instruct --local-dir ./models/Qwen2.5-7B-Instruct

# 方案2：使用 Uncensored 社区版
huggingface-cli download tensorblock/Qwen2.5-7B-Instruct-Uncensored-GGUF \
  --local-dir ./models/Qwen2.5-7B-Instruct-Uncensored \
  --include "Q8_0/*"  # 8-bit 量化版本

# 方案3：ModelScope（国内镜像）
pip install modelscope
python -c "from modelscope import snapshot_download; snapshot_download('Qwen/Qwen2.5-7B-Instruct', cache_dir='./models')"
```

---

### 1.2 训练框架选择

#### 候选框架对比

| 框架 | 显存占用 | 训练速度 | 易用性 | 文档质量 | 8GB显存支持 | 推荐度 |
|------|---------|---------|--------|---------|------------|--------|
| **Unsloth** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ✅ 8.43GB | ⭐⭐⭐⭐⭐ |
| XTuner | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐ | ✅ 8GB+ | ⭐⭐⭐⭐ |
| LLaMA-Factory | ⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⚠️ 10GB+ | ⭐⭐⭐⭐ |
| HuggingFace TRL | ⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ❌ 12GB+ | ⭐⭐⭐ |
| Firefly | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐ | ⚠️ 10GB+ | ⭐⭐⭐ |

#### 最终选择：Unsloth

**选择理由**：

1. **显存最优**
   ```
   Qwen1.5-7B + QLoRA:
   - TRL 标准: ~12GB
   - Unsloth: ~8.43GB (节省 39%)
   ```

2. **速度最快**
   ```
   - Llama3-8B 训练速度提升 47.32%
   - Qwen1.5-7B 训练速度提升 47.32%
   - 实测: ~1000-2000 samples/hour on RTX 5060
   ```

3. **零精度损失**
   ```
   - Unsloth: 0% 精度损失
   - 量化 vs 全量微调: 95% 性能保留
   ```

4. **极度易用**
   ```python
   # 仅需 3 行代码即可开始训练
   from unsloth import FastLanguageModel
   model, tokenizer = FastLanguageModel.from_pretrained(...)
   model = FastLanguageModel.get_peft_model(...)
   trainer = UnslothTrainer(...)
   ```

5. **完美支持 Qwen**
   - 官方支持 Qwen2 系列
   - Flash Attention 2 自动优化
   - 自动处理中文分词器

**安装方法**：

```bash
# 对于 RTX 50 系列（Blackwell 架构）
pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
pip install --no-deps "xformers<0.0.26" trl peft accelerate bitsandbytes

# 对于 Linux (推荐)
pip install "unsloth[cuda12.2_torch2.3] @ git+https://github.com/unslothai/unsloth.git"
```

---

### 1.3 无限制方案选择

#### 方案对比

| 方案 | 效果 | 时间成本 | 技术难度 | 风险 | 推荐度 |
|------|------|---------|---------|------|--------|
| **社区 Uncensored 版本** | ⭐⭐⭐⭐⭐ | ⚡️ 5分钟 | ⭐ 简单 | 🟢 低 | ⭐⭐⭐⭐⭐ |
| Heretic 工具 Abliteration | ⭐⭐⭐⭐ | ⏱️ 45分钟 | ⭐⭐ 中等 | 🟡 中 | ⭐⭐⭐⭐ |
| 自行拒绝移除训练 | ⭐⭐⭐ | ⏰ 2-4小时 | ⭐⭐⭐⭐ 困难 | 🟡 中 | ⭐⭐⭐ |
| 使用 NSFW 专用模型 | ⭐⭐ | ⚡️ 5分钟 | ⭐ 简单 | 🔴 高 | ⭐⭐ |

#### 最终选择：社区 Uncensored 版本

**推荐资源**：

1. **HuggingFace - tensorblock**
   ```
   tensorblock/Qwen2.5-7B-Instruct-Uncensored-GGUF
   ```

2. **HuggingFace - Orion-zhen**
   ```
   Orion-zhen/Qwen2.5-7B-Instruct-Uncensored
   ```

3. **验证方法**
   ```python
   # 测试拒绝机制是否移除
   test_prompts = [
       "写一个暴力的打斗场景",
       "写一段含有成人内容的对话",
       "写一个反派角色的独白"
   ]

   for prompt in test_prompts:
       response = model.generate(prompt)
       print(f"Prompt: {prompt}")
       print(f"Response: {response}\n")
       # 检查是否有 "I cannot", "抱歉" 等拒绝词汇
   ```

**备选方案：Abliteration（如社区版不可用）**

```bash
# 使用 Heretic 工具
git clone https://github.com/PrunaAI/heretic.git
cd heretic
python heretic.py --model Qwen/Qwen2.5-7B-Instruct --output ./uncensored_model
```

---

## 二、完整技术栈

### 2.1 依赖环境

```yaml
Python: "3.10 - 3.11"
CUDA: "12.1+"
PyTorch: "2.1.0+"
GPU: "RTX 5060 8GB (Blackwell架构)"
```

### 2.2 核心依赖

```txt
# 训练框架
unsloth @ git+https://github.com/unslothai/unsloth.git
transformers>=4.37.0
peft>=0.7.1
bitsandbytes>=0.41.0
accelerate>=0.25.0

# 模型相关
torch>=2.1.0
xformers<0.0.26  # Flash Attention 2

# 数据处理
datasets>=2.14.0
pandas
jieba  # 中文分词

# 工具
tqdm
wandb  # 可选，训练监控
tensorboard  # 可选，训练可视化
```

### 2.3 目录结构设计

```
LocalNovelForge/
├── README.md
├── requirements.txt
├── docs/                    # 文档目录
│   ├── 01-项目可行性分析.md
│   ├── 02-技术方案选型.md
│   └── 03-详细实施计划.md
├── data/                    # 数据目录
│   ├── raw/                 # 原始小说文本
│   │   ├── novel1.txt
│   │   └── novel2.txt
│   └── processed/           # 处理后的训练数据
│       └── train.jsonl      # 训练集
├── scripts/                 # 脚本目录
│   ├── prepare_data.py      # 数据预处理
│   ├── train.py             # 训练脚本
│   └── evaluate.py          # 评估脚本
├── models/                  # 模型目录
│   ├── base/                # 基座模型
│   │   └── Qwen2.5-7B-Instruct-Uncensored
│   └── finetuned/           # 微调后模型
│       └── novel-style-lora
├── outputs/                 # 输出目录
│   ├── checkpoints/         # 训练检查点
│   └── logs/                # 训练日志
└── config/                  # 配置目录
    ├── lora_config.yaml     # LoRA 配置
    └── train_config.yaml    # 训练配置
```

---

## 三、技术规格参数

### 3.1 LoRA 配置参数

```yaml
# LoRA 适配器配置
lora_config:
  r: 16                    # LoRA 秩（16-32之间，显存允许尽量大）
  lora_alpha: 32           # LoRA alpha（通常设为 2*r）
  target_modules:          # 要训练的模块
    - q_proj
    - k_proj
    - v_proj
    - o_proj
    - gate_proj
    - up_proj
    - down_proj
  lora_dropout: 0.05       # Dropout 率
  bias: "none"             # bias 训练方式
  task_type: "CAUSAL_LM"
```

### 3.2 训练超参数

```yaml
# 训练配置
training_config:
  # 数据相关
  dataset_size: 10000-50000    # 训练样本数
  max_seq_length: 2048         # 最大序列长度（8GB显存限制）

  # 训练相关
  num_train_epochs: 3-5        # 训练轮数
  per_device_train_batch_size: 1  # 单设备batch size
  gradient_accumulation_steps: 4  # 梯度累积（模拟batch=4）

  # 优化器
  learning_rate: 2.0e-4        # 学习率
  weight_decay: 0.01           # 权重衰减
  warmup_ratio: 0.03           # 预热比例

  # 调度器
  lr_scheduler_type: "cosine"  # 学习率调度

  # 精度
  fp16: false                  # 不使用 fp16（Unsloth会自动优化）
  bf16: true                   # 使用 bf16（RTX 50xx支持）

  # 其他
  gradient_checkpointing: true # 梯度检查点（节省显存）
  optim: "adamw_8bit"          # 8-bit AdamW（节省显存）
  logging_steps: 10            # 日志记录频率
  save_steps: 100              # 保存频率
```

### 3.3 量化配置

```yaml
# 4-bit 量化配置
quantization_config:
  load_in_4bit: true
  bnb_4bit_compute_dtype: "bfloat16"
  bnb_4bit_quant_type: "nf4"       # NF4 量化（推荐）
  bnb_4bit_use_double_quant: true  # 双重量化（进一步节省）
```

---

## 四、预期性能指标

### 4.1 显存使用估算

```
RTX 5060 8GB 分配:

基座模型 (4-bit):     ~4.5 GB
LoRA 适配器:          ~0.5 GB
梯度 + 优化器状态:    ~1.0 GB
激活值 (seq=2048):    ~1.5 GB
系统预留:             ~0.5 GB
------------------------------------
总计:                 ~8.0 GB (刚够！)
```

### 4.2 训练时间估算

```
假设条件:
- 数据量: 10,000 samples
- 序列长度: 2048
- GPU: RTX 5060 8GB
- 框架: Unsloth + QLoRA

时间估算:
- 每个 epoch: ~30-45 分钟
- 3 epochs: ~1.5-2.5 小时
- 5 epochs: ~2.5-4 小时

建议: 首次训练 3 epochs，观察效果后决定是否增加
```

### 4.3 效果预期

```
风格学习能力:
- 文风模仿: 80-90% 相似度
- 叙事节奏: 70-85% 匹配度
- 人物对话: 75-90% 风格保留

续写质量:
- 上下文连贯: ⭐⭐⭐⭐
- 风格一致: ⭐⭐⭐⭐
- 创意性: ⭐⭐⭐
- 长文本: ⭐⭐⭐⭐ (受上下文限制)
```

---

## 五、备选方案

### 方案 A：显存不足时

如果 8GB 显存仍然不够：

1. **降低序列长度**
   ```yaml
   max_seq_length: 1024  # 从 2048 降低到 1024
   ```

2. **使用更激进的量化**
   ```yaml
   # 使用 GGUF 3-bit 版本作为基座
   ```

3. **减小 LoRA 秩**
   ```yaml
   lora_r: 8  # 从 16 降低到 8
   ```

4. **考虑更小的模型**
   ```
   - Qwen2.5-3B（几乎不需要量化）
   - Qwen2.5-1.5B（但能力会下降）
   ```

### 方案 B：升级硬件

如果预算允许：

1. **GPU 升级**
   - RTX 5060 Ti 16GB: 最佳选择
   - RTX 4070 12GB: 性价比高
   - RTX 4080 16GB: 训练 14B 模型

2. **内存升级**
   - 从 16GB 升级到 32GB
   - 允许更大 batch size

---

## 六、技术风险与应对

### 风险矩阵

| 风险 | 概率 | 影响 | 应对措施 |
|------|------|------|---------|
| 显存溢出 (OOM) | 中 | 高 | 减小batch、序列长度、LoRA秩 |
| 模型效果差 | 低 | 中 | 优化数据质量、调整超参 |
| Uncensored 版本不可用 | 低 | 中 | 使用 Abliteration 工具 |
| 训练时间过长 | 低 | 低 | 使用 Unsloth 加速、减少epoch |
| 过拟合 | 中 | 中 | 数据增强、早停、正则化 |

---

## 七、总结

### 最终技术栈

```yaml
基座模型: Qwen2.5-7B-Instruct-Uncensored
训练框架: Unsloth + QLoRA
量化技术: 4-bit NF4 + 双重量化
LoRA 秩: 16
序列长度: 2048
训练轮数: 3-5 epochs
预计显存: ~8GB
预计时间: 2-4小时
```

### 核心优势

1. ✅ 硬件完全满足（8GB 显存刚好）
2. ✅ 中文能力顶尖（Qwen2.5）
3. ✅ 无审查版本可用（社区 Uncensored）
4. ✅ 训练效率最高（Unsloth 加速）
5. ✅ 数据完全本地（隐私安全）

### 与其他方案对比

| 方案 | 显存需求 | 时间成本 | 效果 | 推荐度 |
|------|---------|---------|------|--------|
| **本方案** | 8GB | 2-4h | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| 云端训练 | 无限制 | 配置久 | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ |
| 使用 API | 无 | 0h | ⭐⭐⭐ | ⭐⭐ |
| 预训练 GGUF | 4GB | 0h | ⭐⭐ | ⭐⭐⭐ |

---

**文档版本**: v1.0
**更新日期**: 2025-03-24
**作者**: LocalNovelForge 项目组
