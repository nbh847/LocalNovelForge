#!/usr/bin/env python3
"""
小说续写引擎
支持多本书的续写，灵活切换适配器
"""

import json
from pathlib import Path
from typing import Optional, List
from dataclasses import dataclass


@dataclass
class GenerationConfig:
    """生成配置"""
    max_new_tokens: int = 1000  # 最大生成 token 数
    temperature: float = 0.7  # 温度（创造性）
    top_p: float = 0.9  # top-p 采样
    top_k: int = 50  # top-k 采样
    repetition_penalty: float = 1.1  # 重复惩罚


class NovelContinuer:
    """小说续写引擎"""

    def __init__(
        self,
        base_model: str = "./models/base/Qwen2.5-7B-Instruct-Uncensored",
        device: str = "auto"
    ):
        """
        初始化续写引擎

        Args:
            base_model: 基座模型路径
            device: 设备（cuda/cpu/auto）
        """
        self.base_model = base_model
        self.device = device
        self.model = None
        self.tokenizer = None
        self.current_adapter = None

        # 延迟加载模型（首次使用时加载）
        self._loaded = False

    def _load_model(self):
        """加载基座模型"""
        if self._loaded:
            return

        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            import torch

            print(f"📦 正在加载基座模型: {self.base_model}")

            self.tokenizer = AutoTokenizer.from_pretrained(
                self.base_model,
                trust_remote_code=True
            )

            self.model = AutoModelForCausalLM.from_pretrained(
                self.base_model,
                torch_dtype=torch.bfloat16,
                device_map=self.device,
                trust_remote_code=True
            )

            self._loaded = True
            print("✅ 基座模型加载完成")

        except ImportError as e:
            print(f"❌ 缺少必要的包: {e}")
            print("请安装: pip install transformers torch")

    def load_adapter(self, adapter_path: str):
        """
        加载指定书籍的 LoRA 适配器

        Args:
            adapter_path: 适配器路径（相对于 models/adapters/）
        """
        # 完整路径
        full_path = Path("./models/adapters") / adapter_path

        if not full_path.exists():
            raise FileNotFoundError(f"适配器不存在: {full_path}")

        # 确保基座模型已加载
        self._load_model()

        try:
            from peft import PeftModel

            print(f"📂 正在加载适配器: {adapter_path}")

            # 如果已有适配器，先卸载
            if self.current_adapter:
                print(f"🔄 从 {self.current_adapter} 切换到 {adapter_path}")

            # 加载新适配器
            self.model = PeftModel.from_pretrained(
                self.model,
                str(full_path)
            )

            self.current_adapter = adapter_path
            print(f"✅ 适配器加载完成: {adapter_path}")

        except ImportError:
            print("❌ 缺少 peft 包，请安装: pip install peft")

    def continue_writing(
        self,
        context: str,
        config: Optional[GenerationConfig] = None
    ) -> str:
        """
        续写小说

        Args:
            context: 上文内容
            config: 生成配置

        Returns:
            续写内容
        """
        if not self._loaded:
            raise RuntimeError("请先加载适配器")

        if config is None:
            config = GenerationConfig()

        # 构造提示词（ChatML 格式）
        instruction = "请根据以上文内容，续写接下来的故事，保持原作风格、叙事节奏和人物特点。"
        prompt = f"<|im_start|>system\n{instruction}<|im_end|>\n"
        prompt += f"<|im_start|>user\n{context}<|im_end|>\n"
        prompt += f"<|im_start|>assistant\n"

        # 编码
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=2048 - config.max_new_tokens
        ).to(self.model.device)

        # 生成
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=config.max_new_tokens,
                temperature=config.temperature,
                top_p=config.top_p,
                top_k=config.top_k,
                repetition_penalty=config.repetition_penalty,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )

        # 解码
        full_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        # 提取续写部分
        continuation = full_text[len(prompt):].strip()

        return continuation

    def continue_with_options(
        self,
        context: str,
        num: int = 3,
        config: Optional[GenerationConfig] = None
    ) -> List[str]:
        """
        生成多个版本的续写供选择

        Args:
            context: 上文内容
            num: 生成版本数
            config: 生成配置

        Returns:
            续写内容列表
        """
        results = []
        for i in range(num):
            result = self.continue_writing(context, config)
            results.append(result)

        return results

    def list_adapters(self) -> List[dict]:
        """
        列出所有可用的适配器

        Returns:
            适配器信息列表
        """
        adapters_dir = Path("./models/adapters")
        adapters = []

        # 读取元数据文件
        metadata_file = adapters_dir / "metadata.json"
        metadata = {}
        if metadata_file.exists():
            with open(metadata_file, 'r', encoding='utf-8') as f:
                metadata = json.load(f)

        # 扫描适配器目录
        for adapter_path in adapters_dir.iterdir():
            if adapter_path.is_dir() and not adapter_path.name.startswith('.'):
                adapter_info = {
                    "name": adapter_path.name,
                    "path": str(adapter_path),
                }

                # 从元数据获取信息
                if adapter_path.name in metadata:
                    adapter_info.update(metadata[adapter_path.name])

                # 检查配置文件
                config_file = adapter_path / "adapter_config.json"
                if config_file.exists():
                    with open(config_file, 'r') as f:
                        config = json.load(f)
                        adapter_info["config"] = config

                adapters.append(adapter_info)

        return adapters


def main():
    """测试续写功能"""
    import argparse

    parser = argparse.ArgumentParser(description="小说续写")
    parser.add_argument("--adapter", required=True, help="适配器名称")
    parser.add_argument("--context", help="上文内容（或从文件读取）")
    parser.add_argument("--context-file", help="上文内容文件")
    parser.add_argument("--length", type=int, default=800, help="续写长度")
    parser.add_argument("--temperature", type=float, default=0.7, help="温度")
    parser.add_argument("--list", action="store_true", help="列出所有适配器")

    args = parser.parse_args()

    # 初始化续写引擎
    continuer = NovelContinuer()

    # 列出适配器
    if args.list:
        adapters = continuer.list_adapters()
        print("📚 可用的适配器:")
        for adapter in adapters:
            print(f"  - {adapter['name']}")
        return

    # 读取上文
    if args.context_file:
        with open(args.context_file, 'r', encoding='utf-8') as f:
            context = f.read()
    elif args.context:
        context = args.context
    else:
        print("❌ 请提供 --context 或 --context-file")
        return

    # 加载适配器
    continuer.load_adapter(args.adapter)

    # 生成配置
    config = GenerationConfig(
        max_new_tokens=args.length,
        temperature=args.temperature
    )

    # 续写
    print(f"\n📝 正在续写...")
    result = continuer.continue_writing(context, config)

    print(f"\n✅ 续写完成:")
    print("=" * 50)
    print(result)
    print("=" * 50)


if __name__ == "__main__":
    main()
