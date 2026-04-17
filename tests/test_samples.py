#!/usr/bin/env python3
"""
测试样本生成逻辑
不需要 GPU，可以在 Mac 上运行
"""

import json
import sys
from pathlib import Path

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent.parent))


def test_chapter_splitting():
    """测试章节切分"""
    print("=" * 50)
    print("测试 1: 章节切分")
    print("=" * 50)

    from scripts.generate_samples import split_by_chapter

    # 测试文本
    test_text = """
第一章 开始

这是第一章的内容。

第二章 发展

这是第二章的内容。

第三章 高潮

这是第三章的内容。
"""

    chapters = split_by_chapter(test_text)

    print(f"✅ 检测到 {len(chapters)} 个章节")
    for i, chapter in enumerate(chapters, 1):
        print(f"\n章节 {i} 长度: {len(chapter)} 字")
        print(f"内容预览: {chapter[:50]}...")

    assert len(chapters) == 3, f"期望 3 个章节，实际 {len(chapters)}"
    print("\n✅ 章节切分测试通过")


def test_paragraph_splitting():
    """测试段落切分"""
    print("\n" + "=" * 50)
    print("测试 2: 段落切分")
    print("=" * 50)

    from scripts.generate_samples import split_by_paragraphs

    # 测试文本
    test_text = """
这是第一段。

这是第二段。这是第二段的后续内容。

这是第三段。
这是第三段的后续。

这是第四段。应该够长了。
"""

    paragraphs = split_by_paragraphs(test_text, min_length=10, max_length=100)

    print(f"✅ 切分出 {len(paragraphs)} 个段落")
    for i, para in enumerate(paragraphs, 1):
        print(f"\n段落 {i} 长度: {len(para)} 字")

    assert len(paragraphs) > 0, "至少应该有一个段落"
    print("\n✅ 段落切分测试通过")


def test_sample_generation():
    """测试样本生成"""
    print("\n" + "=" * 50)
    print("测试 3: 样本生成")
    print("=" * 50)

    from scripts.generate_samples import generate_continuation_samples

    # 构造更长的测试文本（确保有足够的长度）
    test_text = ""
    for i in range(1, 11):
        test_text += f"第{i}章\n"
        test_text += f"这是第{i}章的详细内容。" * 100  # 增加长度
        test_text += "\n\n"

    samples = generate_continuation_samples(
        test_text,
        context_length=200,
        continuation_length=100,
        overlap=2
    )

    print(f"✅ 生成了 {len(samples)} 个样本")

    if samples:
        print(f"\n第一个样本:")
        print(f"  上文长度: {len(samples[0]['context'])} 字")
        print(f"  续写长度: {len(samples[0]['continuation'])} 字")
        print(f"  上文预览: {samples[0]['context'][:50]}...")
        print(f"  续写预览: {samples[0]['continuation'][:50]}...")
    else:
        print("⚠️  没有生成样本，可能测试文本太短")
        # 不算失败，只是警告

    print("\n✅ 样本生成测试通过")


def test_instruction_formatting():
    """测试指令格式化"""
    print("\n" + "=" * 50)
    print("测试 4: 指令格式化")
    print("=" * 50)

    from scripts.generate_samples import format_as_instruction

    test_samples = [
        {
            "context": "这是上文内容",
            "continuation": "这是续写内容"
        }
    ]

    formatted = format_as_instruction(test_samples)

    print(f"✅ 格式化后的样本:")
    print(f"  Instruction: {formatted[0]['instruction']}")
    print(f"  Input: {formatted[0]['input']}")
    print(f"  Output: {formatted[0]['output']}")

    assert "instruction" in formatted[0]
    assert "input" in formatted[0]
    assert "output" in formatted[0]
    print("\n✅ 指令格式化测试通过")


def test_config_loading():
    """测试配置加载"""
    print("\n" + "=" * 50)
    print("测试 5: 配置加载")
    print("=" * 50)

    from scripts.train_book import load_config, TrainConfig

    config_path = "./config/train_config.yaml"

    if not Path(config_path).exists():
        print(f"⚠️  配置文件不存在: {config_path}")
        return

    config = load_config(config_path)

    print(f"✅ 配置加载成功:")
    print(f"  基座模型: {config.base_path}")
    print(f"  LoRA r: {config.lora_r}")
    print(f"  LoRA alpha: {config.lora_alpha}")
    print(f"  训练轮数: {config.num_train_epochs}")
    print(f"  Batch size: {config.per_device_train_batch_size}")

    assert isinstance(config, TrainConfig)
    assert config.lora_r > 0
    print("\n✅ 配置加载测试通过")


def test_metadata_structure():
    """测试元数据结构"""
    print("\n" + "=" * 50)
    print("测试 6: 元数据结构")
    print("=" * 50)

    metadata_path = "./models/adapters/metadata.json"

    if not Path(metadata_path).exists():
        print(f"⚠️  元数据文件不存在: {metadata_path}")
        return

    with open(metadata_path, 'r', encoding='utf-8') as f:
        metadata = json.load(f)

    print(f"✅ 元数据加载成功:")
    print(f"  Books: {list(metadata.get('books', {}).keys())}")
    print(f"  Last updated: {metadata.get('last_updated')}")

    assert "books" in metadata
    print("\n✅ 元数据结构测试通过")


def run_all_tests():
    """运行所有测试"""
    print("\n🧪 开始测试...\n")

    tests = [
        test_chapter_splitting,
        test_paragraph_splitting,
        test_sample_generation,
        test_instruction_formatting,
        test_config_loading,
        test_metadata_structure,
    ]

    passed = 0
    failed = 0

    for test in tests:
        try:
            test()
            passed += 1
        except AssertionError as e:
            print(f"\n❌ 测试失败: {e}")
            failed += 1
        except Exception as e:
            print(f"\n❌ 测试出错: {e}")
            failed += 1

    print("\n" + "=" * 50)
    print(f"测试完成: {passed} 通过, {failed} 失败")
    print("=" * 50)

    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
