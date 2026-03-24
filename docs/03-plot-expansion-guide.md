# LocalNovelForge 情节扩展训练完整指南

## 一、项目目标

### 核心目标

**持续投喂小说 → 训练模型学习风格 → 输入情节输出场景**

```
┌─────────────────────────────────────────────────────────────┐
│                    持续训练流程                               │
└─────────────────────────────────────────────────────────────┘

训练小说A（短篇5万字）
      ↓
训练小说B（中篇20万字）
      ↓
训练小说C（长篇100万字）
      ↓
        ...

使用时：
输入："主角在深夜街道遇到神秘黑衣人，对方递给他一封信后消失。"
      ↓
输出：【500-1500字完整场景，符合所有训练小说的融合风格】
```

### 任务定义

| 输入 | 输出 | 扩展比 |
|------|------|--------|
| 简要情节（20-100字） | 完整场景（200-1500字） | 5-30倍 |
| 包含核心要素 | 环境+动作+对话+心理 | 风格一致 |

---

## 二、技术方案

### 2.1 训练方法：指令微调（Instruction Tuning）

采用 **(指令, 输入, 输出)** 格式：

```json
{
  "instruction": "将以下情节扩展成完整的场景描写，注重环境氛围、人物动作和细节刻画。",
  "input": "主角在深夜的街道上遇到了神秘的黑衣人，对方递给他一封信后迅速消失。",
  "output": "夜色如墨，街道空无一人...【完整场景】"
}
```

### 2.2 持续训练策略

**LoRA 适配器累积**：

```
基座模型（Qwen2.5-7B-Uncensored，冻结）
    ↓
├─ LoRA v1（小说A）
├─ LoRA v2（小说A+B）
├─ LoRA v3（小说A+B+C）
└─ ...

推理时：
- 加载最新的LoRA → 获得所有小说的融合风格
```

**优势**：
- ✅ 避免灾难性遗忘（学新不忘旧）
- ✅ 风格逐渐融合
- ✅ 可随时回退到任意版本

### 2.3 不同长度小说的处理

| 小说类型 | 字数 | 处理策略 |
|---------|------|---------|
| 短篇 | <10万字 | 全部场景，均衡采样 |
| 中篇 | 10-50万字 | 最多300场景，均匀分布 |
| 长篇 | >50万字 | 最多500场景，从头到尾均匀采样 |

**目的**：避免长篇小说主导模型风格

---

## 三、数据准备

### 3.1 数据获取流程

```
原始小说 (.txt)
      ↓
┌─────────────────┐
│ 场景切分         │ ← 提取200-1500字的完整场景
└────────┬────────┘
         ↓
┌─────────────────┐
│ 情节摘要生成     │ ← 用API生成20-100字摘要
└────────┬────────┘
         ↓
┌─────────────────┐
│ 格式化           │ ← (指令, 摘要, 原场景)
└────────┬────────┘
         ↓
训练数据 (.jsonl)
```

### 3.2 场景切分

```python
# 按段落/章节切分场景
def split_scenes(text: str, min_length: int = 200, max_length: int = 1500):
    """
    切分场景

    规则：
    - 按双换行分段
    - 过滤过短（<200字）或过长（>1500字）的段落
    - 合并短段落，拆分长段落
    """
    scenes = []
    # 实现切分逻辑
    return scenes
```

### 3.3 情节摘要生成

使用大模型API生成摘要：

```python
# 摘要生成提示词
summary_prompt = """
请用简洁的语言概括以下场景的核心情节，不超过50字：

【场景】
{scene}

【情节摘要】
"""

# 示例
# 输入：500字的场景描写
# 输出："主角在深夜街道遇到神秘黑衣人，对方递给他一封信后迅速消失。"
```

### 3.4 指令模板多样化

```python
instruction_templates = [
    "将以下情节扩展成完整的场景描写，注重环境氛围、人物动作和细节刻画。",
    "根据情节梗概，写出详细的场景，保持风格一致。",
    "扩充以下情节，加入环境描写、人物动作、对话等细节。",
    "把这段情节写成完整的小说场景。",
    "用小说的笔法扩展以下情节。",
]
```

---

## 四、完整实施步骤

### 阶段1：环境准备（1-2小时）

```bash
# 1. 创建虚拟环境
python3 -m venv venv
source venv/bin/activate

# 2. 安装依赖
pip install "unsloth[cuda12.2_torch2.3] @ git+https://github.com/unslothai/unsloth.git"
pip install xformers<0.0.26 trl peft accelerate bitsandbytes
pip install datasets pandas jieba

# 3. 验证GPU
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"
```

### 阶段2：下载基座模型（30分钟-2小时）

```bash
# 下载 Uncensored 版本
huggingface-cli download \
  tensorblock/Qwen2.5-7B-Instruct-Uncensored-GGUF \
  --local-dir ./models/base/Qwen2.5-7B-Instruct-Uncensored
```

### 阶段3：准备第一本小说（1-2小时）

```bash
# 1. 放置小说文件
cp /path/to/novel1.txt ./data/raw/

# 2. 场景切分
python scripts/split_scenes.py \
  --input ./data/raw/novel1.txt \
  --output ./data/processed/novel1_scenes.jsonl

# 3. 生成摘要（需要API）
python scripts/generate_summaries.py \
  --input ./data/processed/novel1_scenes.jsonl \
  --output ./data/processed/novel1_summaries.jsonl

# 4. 格式化为训练数据
python scripts/format_expansion_data.py \
  --scenes ./data/processed/novel1_scenes.jsonl \
  --summaries ./data/processed/novel1_summaries.jsonl \
  --output ./data/processed/train_v1.jsonl
```

### 阶段4：首次训练（2-4小时）

```bash
python scripts/train.py \
  --model ./models/base/Qwen2.5-7B-Instruct-Uncensored \
  --data ./data/processed/train_v1.jsonl \
  --output ./models/adapters/lora_v1 \
  --epochs 3
```

### 阶段5：测试效果（30分钟）

```bash
python scripts/test_expansion.py \
  --model ./models/base/Qwen2.5-7B-Instruct-Uncensored \
  --adapter ./models/adapters/lora_v1

# 交互式测试
> 输入情节：主角走进茶馆，看到角落里坐着一个熟悉的身影
> 生成场景...
```

### 阶段6：持续投喂小说（每本1-3小时）

```bash
# 添加第二本小说
cp /path/to/novel2.txt ./data/raw/

# 处理新小说
python scripts/process_novel.py \
  --input ./data/raw/novel2.txt \
  --id novel2

# 合并训练数据（包含旧数据防遗忘）
python scripts/merge_training_data.py \
  --novels novel1 novel2 \
  --version 2

# 继续训练（在v1基础上）
python scripts/train_continual.py \
  --base-model ./models/base/Qwen2.5-7B-Instruct-Uncensored \
  --previous-adapter ./models/adapters/lora_v1 \
  --data ./data/processed/combined/train_v2.jsonl \
  --output ./models/adapters/lora_v2
```

---

## 五、目录结构

```
LocalNovelForge/
├── data/
│   ├── raw/                        # 原始小说
│   │   ├── novel1.txt
│   │   ├── novel2.txt
│   │   └── ...
│   └── processed/                  # 处理后的数据
│       ├── novel1_scenes.jsonl     # 场景
│       ├── novel1_summaries.jsonl  # 摘要
│       ├── train_v1.jsonl          # 第1轮训练数据
│       └── combined/
│           └── train_v2.jsonl      # 第2轮训练数据
│
├── models/
│   ├── base/                       # 基座模型（冻结）
│   │   └── Qwen2.5-7B-Instruct-Uncensored/
│   └── adapters/                   # LoRA 适配器
│       ├── lora_v1/                # 小说1
│       ├── lora_v2/                # 小说1+2
│       └── lora_v3/                # 小说1+2+3
│
├── scripts/
│   ├── split_scenes.py             # 场景切分
│   ├── generate_summaries.py       # 摘要生成
│   ├── format_expansion_data.py    # 格式化
│   ├── process_novel.py            # 处理单本小说
│   ├── merge_training_data.py      # 合并训练数据
│   ├── train.py                    # 首次训练
│   ├── train_continual.py          # 持续训练
│   └── test_expansion.py           # 测试
│
├── config/
│   ├── train_config.yaml           # 训练配置
│   └── continual_config.yaml       # 持续训练配置
│
└── metadata/
    ├── novel_index.json            # 小说索引
    └── training_history.json       # 训练历史
```

---

## 六、推理使用

### 6.1 初始化模型

```python
from scripts.expander import PlotExpander

# 加载最新模型
expander = PlotExpander(
    base_model="./models/base/Qwen2.5-7B-Instruct-Uncensored",
    adapter="./models/adapters/lora_v3"  # 最新版本
)
```

### 6.2 扩展情节

```python
# 简单使用
plot = "主角走进破旧的古董店，店内光线昏暗，架子上摆满了各种奇怪的物品。"

result = expander.expand(plot)
print(result)

# 输出：800字的场景描写，包含：
# - 古董店的氛围
# - 主角的观察和感受
# - 店主的出场
# - 关键物品的描写
```

### 6.3 自定义控制

```python
# 控制输出长度
result = expander.expand(plot, max_length=500)

# 控制创造性（温度）
result = expander.expand(plot, temperature=0.7)

# 生成多个版本选择
options = expander.expand_with_options(plot, num=3)
for i, option in enumerate(options, 1):
    print(f"\n[版本 {i}]")
    print(option)
```

---

## 七、训练参数

### 7.1 基础配置

```yaml
# config/train_config.yaml

# 模型配置
model_path: "./models/base/Qwen2.5-7B-Instruct-Uncensored"
max_seq_length: 2048              # 足够覆盖指令+输入+输出

# LoRA配置
lora_r: 16
lora_alpha: 32
lora_dropout: 0.05
target_modules:
  - q_proj
  - k_proj
  - v_proj
  - o_proj
  - gate_proj
  - up_proj
  - down_proj

# 训练配置
num_train_epochs: 3-5
per_device_train_batch_size: 2    # 情节扩展可以用较大的batch
gradient_accumulation_steps: 4
learning_rate: 5e-4               # 指令微调用稍高的学习率
warmup_ratio: 0.05

# 精度
bf16: true
load_in_4bit: true
```

### 7.2 持续训练配置

```yaml
# config/continual_config.yaml

# 防遗忘策略
replay_old_data: true             # 混入旧数据
replay_ratio: 0.1                 # 10%旧数据

# 学习率衰减
learning_rate_decay: 0.9          # 每轮降低10%

# 数据采样
sampling_strategy: "balanced"     # 均衡采样
samples_per_novel: 300            # 每本最多300场景
```

---

## 八、效果评估

### 8.1 评估维度

| 维度 | 检查方法 | 合格标准 |
|------|---------|---------|
| **情节完整性** | 是否覆盖输入的所有要素 | 全部覆盖 |
| **扩展丰富度** | 描写是否细致 | 5-30倍扩展 |
| **风格一致性** | 是否符合训练风格 | 80%+相似度 |
| **逻辑连贯性** | 场景发展是否合理 | 无明显漏洞 |
| **可读性** | 是否流畅自然 | 无生硬表达 |

### 8.2 风格保留检查

持续训练后，检查旧风格是否保留：

```python
# 测试每本小说的风格
test_plots = {
    "novel1": "小说1中的典型场景开头",
    "novel2": "小说2中的典型场景开头",
    "novel3": "小说3中的典型场景开头",
}

for novel, plot in test_plots.items():
    result = expander.expand(plot)
    similarity = calculate_similarity(result, original_styles[novel])
    print(f"{novel}: 风格保留 {similarity:.1%}")
    # 目标：每本都保留70%+的风格
```

---

## 九、常见问题

### Q1: 训练后模型输出太短

**原因**：训练数据中场景太短，或max_length设置太小

**解决**：
- 过滤掉<300字的场景
- 设置 `max_output_length: 1500`
- 增加训练轮数

### Q2: 新训练后旧风格消失了

**原因**：灾难性遗忘

**解决**：
```yaml
# 启用旧数据重放
replay_old_data: true
replay_ratio: 0.15  # 提高到15%

# 降低学习率
learning_rate: 3e-4
learning_rate_decay: 0.85
```

### Q3: 长篇小说主导了风格

**原因**：采样不均衡

**解决**：
```yaml
# 严格限制每本小说的样本数
samples_per_novel: 300
sampling_strategy: "balanced"
```

### Q4: 生成的内容偏离输入情节

**原因**：摘要质量不高，或指令不够明确

**解决**：
- 人工校验摘要质量
- 增强指令："严格遵循以下情节，不要添加新的人物或事件"
- 过滤低质量样本

---

## 十、数据规模建议

### 最小可用配置

| 项目 | 数量 | 说明 |
|------|------|------|
| 小说数量 | 1-2本 | 同类型/同风格 |
| 训练样本 | 500-1000个 | 每本500场景 |
| 训练时间 | 2-3小时 | 3 epochs |

### 推荐配置

| 项目 | 数量 | 说明 |
|------|------|------|
| 小说数量 | 3-5本 | 风格相近 |
| 训练样本 | 2000-5000个 | 每本500-1000场景 |
| 训练时间 | 4-8小时 | 持续训练 |

### 最佳配置

| 项目 | 数量 | 说明 |
|------|------|------|
| 小说数量 | 10+本 | 多样化风格 |
| 训练样本 | 10000+个 | 均衡采样 |
| 训练时间 | 持续迭代 | 每本1-2小时 |

---

## 十一、完整时间线

```
第1天：
├── 环境准备（2小时）
├── 下载模型（1小时）
└── 准备第1本小说（2小时）

第2天：
├── 首次训练（3小时）
└── 测试效果（1小时）

第3天及以后：
└── 每本小说循环：
    ├── 数据准备（1小时）
    ├── 继续训练（2小时）
    └── 效果验证（30分钟）
```

---

## 十二、总结

### 核心流程

```
1. 持续投喂小说（任意长度、任意风格）
2. 自动处理：切分场景 → 生成摘要 → 格式化
3. LoRA增量训练：避免遗忘，风格融合
4. 推理使用：输入情节 → 输出场景
```

### 关键优势

✅ **简单**：只需投喂小说文本，自动处理
✅ **灵活**：支持任意长度和风格的小说
✅ **持续**：不断学习，风格逐渐融合
✅ **可控**：输入情节框架，输出符合风格
✅ **回退**：每个版本独立保存

### 推荐配置

```yaml
基座模型: Qwen2.5-7B-Instruct-Uncensored
训练方法: LoRA + 指令微调
量化: 4-bit QLoRA
LoRA秩: 16
学习率: 5e-4
批次大小: 2 × 4 (累积)
序列长度: 2048
训练轮数: 3-5 epochs/轮
持续策略: 适配器累积 + 旧数据重放
```

---

**文档版本**: v2.0
**更新日期**: 2025-03-24
**作者**: LocalNovelForge 项目组
