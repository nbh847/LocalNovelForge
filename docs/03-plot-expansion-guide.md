# LocalNovelForge 续写训练完整指南

## 一、项目目标

### 核心目标

**一书一模型 → 独立风格 → 互不影响 → 灵活切换**

```
┌─────────────────────────────────────────────────────────────┐
│                    每本书独立训练                             │
└─────────────────────────────────────────────────────────────┘

训练《哈利波特》 → 生成 harry_potter/ 适配器
训练《三体》     → 生成 three_body/     适配器
训练《金庸小说》 → 生成 jin_yong/       适配器
训练《我的作品》 → 生成 my_novel_01/    适配器
      ...

使用时：
1. 选择要续写的书（如：哈利波特）
2. 输入上文："哈利醒来后，发现自己躺在霍格沃茨的医院病房..."
3. 输出续写：【500-1500字，纯正哈利波特风格】
```

### 任务定义

| 输入 | 输出 | 任务 |
|------|------|------|
| 上文（500-1000字） | 续写（500-1500字） | 保持原作风格 |
| 包含情节进展 | 接续故事发展 | 人物、世界观一致 |

---

## 二、技术方案

### 2.1 训练方法：指令微调（Instruction Tuning）

采用 **(指令, 输入, 输出)** 格式：

```json
{
  "instruction": "请根据以上文内容，续写接下来的故事，保持原作风格、叙事节奏和人物特点。",
  "input": "哈利醒来后，发现自己躺在霍格沃茨的医院病房，四周是熟悉的白色帷幔...",
  "output": "庞弗雷夫人从她的办公室走了出来，手里拿着一瓶魔药..."
}
```

### 2.2 架构设计：一书一适配器

**独立 LoRA 策略**：

```
基座模型（Qwen2.5-7B-Uncensored，冻结，共享）
    ↓
├─ adapters/
│   ├── harry_potter/      # 哈利波特风格 LoRA
│   ├── three_body/        # 三体风格 LoRA
│   ├── jin_yong/          # 金庸风格 LoRA
│   └── my_novel_01/       # 你的作品 LoRA

推理时：
- 加载基座 + 指定适配器 → 纯正单本书风格
```

**优势**：
- ✅ 风格纯粹：每个适配器只学习一本书
- ✅ 灵活切换：想续写哪本就加载哪个
- ✅ 互不影响：不同书籍不会风格混淆
- ✅ 持续迭代：可以给单本书投喂更多内容

### 2.3 不同长度小说的处理

| 小说类型 | 字数 | 处理策略 |
|---------|------|---------|
| 短篇 | <5万字 | 全部用于训练 |
| 中篇 | 5-20万字 | 滑动窗口生成样本 |
| 长篇 | >20万字 | 均匀采样，控制样本数 |

**目的**：确保每种长度都有足够的训练样本

---

## 三、数据准备

### 3.1 数据获取流程

```
原始小说 (.txt)
      ↓
┌─────────────────┐
│ 滑动窗口切分     │ ← 生成(上文, 续写)训练对
└────────┬────────┘
         ↓
┌─────────────────┐
│ 格式化           │ ← (指令, 上文, 续写)
└────────┬────────┘
         ↓
训练数据 (.jsonl)
```

### 3.2 续写样本生成

```python
# 滑动窗口生成续写样本
def generate_continuation_samples(text: str,
                                  context_length: int = 800,
                                  continuation_length: int = 1000,
                                  overlap: int = 3):
    """
    生成续写训练样本

    规则：
    - 按章节切分
    - 使用滑动窗口：前N章作为上文，第N+1章开头作为续写
    - overlap确保上下文连贯
    """
    samples = []
    chapters = split_by_chapter(text)

    for i in range(len(chapters) - overlap):
        context = "".join(chapters[i:i+overlap])
        continuation = chapters[i+overlap][:continuation_length]

        samples.append({
            "instruction": "请根据以上文内容，续写接下来的故事...",
            "input": context,
            "output": continuation
        })

    return samples
```

### 3.3 示例数据

```python
# 哈利波特样本示例
{
    "instruction": "请根据以上文内容，续写接下来的故事，保持原作风格、叙事节奏和人物特点。",
    "input": """
    哈利醒来后，发现自己躺在霍格沃茨的医院病房，四周是熟悉的白色帷幔。
    他试图坐起来，但头痛得厉害，仿佛有人在他的脑壳里放了几个烟花。
    """,
    "output": """
    "躺好，亲爱的，"庞弗雷夫人的声音从帷幔外传来，"你还没完全恢复。"

    帷幔被拉开，庞弗雷夫人手里拿着一瓶深绿色的魔药走了进来。
    她的表情严肃，但眼神中带着关切。
    """
}
```

### 3.4 指令模板多样化

```python
instruction_templates = [
    "请根据以上文内容，续写接下来的故事，保持原作风格、叙事节奏和人物特点。",
    "接着上文的内容，继续写下去，保持作者的写作风格。",
    "根据以上情节，续写后续故事发展。",
    "延续上文的故事，保持人物性格和世界观一致。",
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

### 阶段3：训练第一本书（2-4小时）

```bash
# 1. 放置小说文件
cp /path/to/harry_potter.txt ./data/raw/

# 2. 生成训练数据
python scripts/generate_samples.py \
  --input ./data/raw/harry_potter.txt \
  --book-name "harry_potter" \
  --output ./data/processed/harry_potter_train.jsonl

# 3. 训练
python scripts/train_book.py \
  --base-model ./models/base/Qwen2.5-7B-Instruct-Uncensored \
  --data ./data/processed/harry_potter_train.jsonl \
  --output ./models/adapters/harry_potter \
  --epochs 3
```

### 阶段4：测试续写效果（30分钟）

```bash
python scripts/test_continuation.py \
  --base-model ./models/base/Qwen2.5-7B-Instruct-Uncensored \
  --adapter ./models/adapters/harry_potter

# 交互式测试
> 选择书籍: harry_potter
> 输入上文: 哈利醒来后，发现自己躺在霍格沃茨的医院病房...
> 生成续写...
```

### 阶段5：训练更多书籍（每本1-3小时）

```bash
# 训练第二本书
cp /path/to/three_body.txt ./data/raw/

python scripts/train_book.py \
  --input ./data/raw/three_body.txt \
  --book-name "three_body" \
  --output ./models/adapters/three_body

# 继续训练更多书...
python scripts/train_book.py \
  --input ./data/raw/jin_yong.txt \
  --book-name "jin_yong" \
  --output ./models/adapters/jin_yong
```

### 阶段6：给单本书持续投喂内容

```bash
# 如果想给某本书投喂更多内容（如续集）
python scripts/train_book.py \
  --input ./data/raw/harry_potter_book2.txt \
  --book-name "harry_potter" \
  --continue-from ./models/adapters/harry_potter \
  --output ./models/adapters/harry_potter
```

---

## 五、目录结构

```
LocalNovelForge/
├── data/
│   ├── raw/                        # 原始小说
│   │   ├── harry_potter.txt
│   │   ├── three_body.txt
│   │   ├── jin_yong.txt
│   │   └── ...
│   └── processed/                  # 处理后的训练数据
│       ├── harry_potter_train.jsonl
│       ├── three_body_train.jsonl
│       └── jin_yong_train.jsonl
│
├── models/
│   ├── base/                       # 基座模型（冻结，共享）
│   │   └── Qwen2.5-7B-Instruct-Uncensored/
│   └── adapters/                   # LoRA 适配器（每本书一个）
│       ├── harry_potter/
│       │   ├── adapter_config.json
│       │   └── adapter_model.safetensors
│       ├── three_body/
│       ├── jin_yong/
│       └── metadata.json           # 所有书籍的元数据
│
├── scripts/
│   ├── generate_samples.py         # 生成续写训练样本
│   ├── train_book.py               # 训练单本书
│   ├── test_continuation.py        # 测试续写效果
│   └── list_books.py               # 列出所有已训练的书籍
│
├── config/
│   └── train_config.yaml           # 训练配置
│
└── src/
    └── continuer.py                # 续写引擎
```

---

## 六、推理使用

### 6.1 初始化续写引擎

```python
from src.continuer import NovelContinuer

# 初始化（只需一次）
continuer = NovelContinuer(
    base_model="./models/base/Qwen2.5-7B-Instruct-Uncensored"
)
```

### 6.2 续写单本书

```python
# 加载要续写的书
continuer.load_adapter("harry_potter")

# 输入上文，获取续写
context = """
哈利醒来后，发现自己躺在霍格沃茨的医院病房，
四周是熟悉的白色帷幔。他试图坐起来，但头痛得厉害...
"""

result = continuer.continue_writing(
    context=context,
    length=800  # 续写长度
)

print(result)
# 输出：续写内容，纯正哈利波特风格
```

### 6.3 灵活切换书籍

```python
# 切换到另一本书
continuer.load_adapter("three_body")
result = continuer.continue_writing("汪淼走进那个神秘的房间...")

# 再切换回来
continuer.load_adapter("harry_potter")
result = continuer.continue_writing("哈利推开门...")
```

### 6.4 自定义控制

```python
# 控制续写长度
result = continuer.continue_writing(context, max_tokens=500)

# 控制创造性（温度）
result = continuer.continue_writing(context, temperature=0.8)

# 生成多个版本选择
options = continuer.continue_with_options(context, num=3)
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
| **风格一致性** | 是否像原作 | 80%+相似度 |
| **情节连贯性** | 续写是否自然接续 | 逻辑合理 |
| **人物一致性** | 人物性格是否一致 | 符合原作 |
| **世界观一致** | 设定是否冲突 | 无矛盾 |
| **可读性** | 是否流畅自然 | 无生硬表达 |

### 8.2 风格测试

```python
# 测试每本书的风格
test_contexts = {
    "harry_potter": "哈利醒来后，发现自己躺在霍格沃茨...",
    "three_body": "汪淼走进那个神秘的房间...",
    "jin_yong": "郭靖踏上华山之巅...",
}

for book, context in test_contexts.items():
    continuer.load_adapter(book)
    result = continuer.continue_writing(context)
    print(f"\n[{book}]")
    print(result[:200])  # 显示前200字
```

---

## 九、常见问题

### Q1: 续写质量不理想

**可能原因**：
- 训练数据不足（建议 >5万字）
- 上文太短（建议 500-1000字）
- 训练轮数不够

**解决**：
- 增加训练数据量
- 延长上文输入
- 增加训练轮数到 5-7 epochs

### Q2: 风格不像原作

**可能原因**：
- 数据质量问题（非正版/翻译版）
- 训练不充分
- 指令不明确

**解决**：
- 使用高质量正版文本
- 增加训练轮数
- 优化指令模板

### Q3: 续写出现矛盾

**可能原因**：
- 上文信息不足
- 模型记忆有限

**解决**：
- 提供更长的上文
- 在上文中强调关键设定
- 生成后人工校验修改

### Q4: 想给单本书投喂更多内容

```bash
# 在已有适配器基础上继续训练
python scripts/train_book.py \
  --input ./data/raw/harry_potter_book2.txt \
  --book-name "harry_potter" \
  --continue-from ./models/adapters/harry_potter \
  --output ./models/adapters/harry_potter
```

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

## 十、总结

### 核心流程

```
1. 每本书独立训练（风格纯粹，互不影响）
2. 自动处理：生成续写训练样本
3. LoRA 训练：每本书一个独立适配器
4. 推理使用：选择适配器 → 续写对应书籍
```

### 关键优势

✅ **风格纯粹**：每个适配器只学习一本书
✅ **灵活切换**：想续写哪本就加载哪个
✅ **互不影响**：不同书籍不会风格混淆
✅ **持续迭代**：可以给单本书投喂更多内容
✅ **存储高效**：每个适配器仅 50-100MB

### 推荐配置

```yaml
基座模型: Qwen2.5-7B-Instruct-Uncensored
训练方法: LoRA + 指令微调
量化: 4-bit QLoRA
LoRA秩: 16
学习率: 5e-4
批次大小: 2 × 4 (累积)
序列长度: 2048
训练轮数: 3-5 epochs/书
架构: 一书一适配器
```

---

**文档版本**: v3.0
**更新日期**: 2025-04-16
**作者**: LocalNovelForge 项目组
**主要变更**: 从"融合风格"改为"一书一模型"架构
