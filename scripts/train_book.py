#!/usr/bin/env python3
"""
单本书训练脚本
为单本书训练独立的 LoRA 适配器
"""

import json
import yaml
from pathlib import Path
from dataclasses import dataclass
from typing import Optional
import os


@dataclass
class TrainConfig:
    """训练配置"""
    # 模型配置
    base_path: str = "./models/base/Qwen2.5-7B-Instruct-Uncensored"
    max_seq_length: int = 2048

    # LoRA 配置
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: list = None

    # 训练配置
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 4
    learning_rate: float = 5e-4
    warmup_ratio: float = 0.03

    def __post_init__(self):
        if self.target_modules is None:
            self.target_modules = [
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj"
            ]


def load_config(config_path: str) -> TrainConfig:
    """从 YAML 文件加载配置"""
    with open(config_path, 'r', encoding='utf-8') as f:
        config_dict = yaml.safe_load(f)

    # 合并配置
    model_config = config_dict.get('model', {})
    lora_config = config_dict.get('lora', {})
    training_config = config_dict.get('training', {})

    return TrainConfig(
        base_path=model_config.get('base_path', './models/base/Qwen2.5-7B-Instruct-Uncensored'),
        max_seq_length=model_config.get('max_seq_length', 2048),
        lora_r=lora_config.get('r', 16),
        lora_alpha=lora_config.get('alpha', 32),
        lora_dropout=lora_config.get('dropout', 0.05),
        target_modules=lora_config.get('target_modules', [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"
        ]),
        num_train_epochs=training_config.get('num_train_epochs', 3),
        per_device_train_batch_size=training_config.get('per_device_train_batch_size', 2),
        gradient_accumulation_steps=training_config.get('gradient_accumulation_steps', 4),
        learning_rate=training_config.get('learning_rate', 5e-4),
        warmup_ratio=training_config.get('warmup_ratio', 0.03),
    )


def load_training_data(data_path: str):
    """加载训练数据"""
    samples = []
    with open(data_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                samples.append(json.loads(line))

    print(f"📊 加载了 {len(samples)} 个训练样本")
    return samples


def prepare_prompts(samples):
    """准备训练提示词"""
    prompts = []
    for sample in samples:
        instruction = sample.get('instruction', '')
        input_text = sample.get('input', '')
        output_text = sample.get('output', '')

        # Qwen2.5 使用 ChatML 格式
        prompt = f"<|im_start|>system\n{instruction}<|im_end|>\n"
        prompt += f"<|im_start|>user\n{input_text}<|im_end|>\n"
        prompt += f"<|im_start|>assistant\n{output_text}<|im_end|>"

        prompts.append({
            "text": prompt
        })

    return prompts


def train_model(
    config: TrainConfig,
    data_path: str,
    output_path: str,
    book_name: str,
    continue_from: Optional[str] = None
):
    """
    训练模型

    Args:
        config: 训练配置
        data_path: 训练数据路径
        output_path: 输出路径
        book_name: 书籍名称
        continue_from: 继续训练的适配器路径
    """
    print(f"🚀 开始训练书籍: {book_name}")
    print(f"📂 输出路径: {output_path}")

    # 检查是否安装了必要的包
    try:
        from unsloth import FastLanguageModel
        from transformers import TrainingArguments
        from trl import SFTTrainer
        from datasets import Dataset
    except ImportError as e:
        print("❌ 缺少必要的包。请在训练环境（Windows + GPU）中安装：")
        print("   pip install \"unsloth[cuda12.2_torch2.3] @ git+https://github.com/unslothai/unsloth.git\"")
        print("   pip install xformers<0.0.26 trl peft accelerate bitsandstreams")
        print(f"\n错误信息: {e}")
        return

    # 加载数据
    samples = load_training_data(data_path)
    prompts = prepare_prompts(samples)
    dataset = Dataset.from_list(prompts)

    # 加载模型
    print(f"📦 正在加载基座模型: {config.base_path}")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=config.base_path,
        max_seq_length=config.max_seq_length,
        dtype=None,  # 自动检测
        load_in_4bit=True,  # 4-bit 量化
    )

    # 配置 LoRA
    print(f"🔧 正在配置 LoRA (r={config.lora_r}, alpha={config.lora_alpha})")

    model = FastLanguageModel.get_peft_model(
        model,
        r=config.lora_r,
        target_modules=config.target_modules,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        bias="none",
        use_gradient_checkpointing=True,
        random_state=3407,
    )

    # 如果继续训练，加载之前的适配器
    if continue_from:
        print(f"📂 从已有的适配器继续训练: {continue_from}")
        # 这里需要实现加载逻辑
        # 实际使用时需要根据 Unsloth 的 API 调整

    # 训练参数
    training_args = TrainingArguments(
        output_path=output_path,
        per_device_train_batch_size=config.per_device_train_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        num_train_epochs=config.num_train_epochs,
        warmup_ratio=config.warmup_ratio,
        logging_steps=10,
        save_steps=100,
        save_total_limit=3,
        bf16=True,
        fp16=False,
        gradient_checkpointing=True,
        optim="adamw_8bit",
        lr_scheduler_type="cosine",
        report_to="none",  # 不使用 wandb
    )

    # 创建训练器
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=config.max_seq_length,
        args=training_args,
    )

    # 开始训练
    print(f"\n🔥 开始训练...")
    trainer.train()

    # 保存模型
    print(f"\n💾 保存模型到: {output_path}")
    model.save_pretrained(output_path)
    tokenizer.save_pretrained(output_path)

    # 保存元数据
    metadata_path = Path(output_path) / "metadata.json"
    metadata = {
        "book_name": book_name,
        "base_model": config.base_path,
        "lora_r": config.lora_r,
        "lora_alpha": config.lora_alpha,
        "num_samples": len(samples),
        "num_epochs": config.num_train_epochs,
    }

    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print(f"\n✅ 训练完成！")
    print(f"📂 适配器已保存到: {output_path}")
    print(f"📊 训练样本数: {len(samples)}")
    print(f"🔄 训练轮数: {config.num_train_epochs}")


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description="训练单本书的 LoRA 适配器")
    parser.add_argument("--input", required=True, help="输入小说文件路径")
    parser.add_argument("--book-name", required=True, help="书籍名称")
    parser.add_argument("--output", required=True, help="输出适配器路径")
    parser.add_argument("--config", default="./config/train_config.yaml", help="配置文件路径")
    parser.add_argument("--continue-from", help="继续训练的适配器路径")

    args = parser.parse_args()

    # 加载配置
    config = load_config(args.config)

    # 生成训练数据（如果还没有）
    data_path = f"./data/processed/{args.book_name}_train.jsonl"
    if not Path(data_path).exists():
        print(f"📊 训练数据不存在，正在生成...")
        import subprocess
        subprocess.run([
            "python", "scripts/generate_samples.py",
            "--input", args.input,
            "--output", data_path,
            "--book-name", args.book_name
        ])

    # 创建输出目录
    Path(args.output).mkdir(parents=True, exist_ok=True)

    # 开始训练
    train_model(
        config=config,
        data_path=data_path,
        output_path=args.output,
        book_name=args.book_name,
        continue_from=args.continue_from
    )


if __name__ == "__main__":
    main()
