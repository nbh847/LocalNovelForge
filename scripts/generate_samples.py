#!/usr/bin/env python3
"""
续写样本生成脚本
从小说文本生成 (上文, 续写) 训练样本
"""

import json
import re
from pathlib import Path
from typing import List, Dict
import random


def split_by_chapter(text: str) -> List[str]:
    """
    按章节切分小说

    Args:
        text: 小说全文

    Returns:
        章节列表
    """
    # 常见章节标题模式
    chapter_patterns = [
        r'第[一二三四五六七八九十百千万零\d]+章[^\n]*',
        r'Chapter\s+\d+[^\n]*',
        r'第[一二三四五六七八九十百千万零\d]+回[^\n]*',
        r'^[一二三四五六七八九十百千万零\d]+\.[^\n]*',
        r'^\d+\.[^\n]*',
    ]

    chapters = []
    current_chapter = ""
    current_title = "开头"

    lines = text.split('\n')
    for i, line in enumerate(lines):
        line = line.strip()
        if not line:
            continue

        # 检查是否是章节标题
        is_chapter_title = False
        for pattern in chapter_patterns:
            if re.match(pattern, line):
                is_chapter_title = True
                break

        if is_chapter_title:
            # 保存上一章
            if current_chapter:
                chapters.append(current_chapter.strip())
            # 开始新章节
            current_chapter = f"{line}\n\n"
        else:
            current_chapter += line + '\n'

    # 保存最后一章
    if current_chapter:
        chapters.append(current_chapter.strip())

    return chapters


def split_by_paragraphs(text: str, min_length: int = 200, max_length: int = 1500) -> List[str]:
    """
    按段落切分（备用方案，当没有明显章节时使用）

    Args:
        text: 小说全文
        min_length: 最小长度
        max_length: 最大长度

    Returns:
        段落列表
    """
    # 按双换行分段
    paragraphs = re.split(r'\n\s*\n', text)

    # 过滤和合并
    result = []
    current = ""

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue

        if len(current) + len(para) < max_length:
            current += para + "\n\n"
        else:
            if len(current) >= min_length:
                result.append(current.strip())
            current = para + "\n\n"

    if len(current) >= min_length:
        result.append(current.strip())

    return result


def generate_continuation_samples(
    text: str,
    context_length: int = 800,
    continuation_length: int = 1000,
    overlap: int = 3
) -> List[Dict[str, str]]:
    """
    生成续写训练样本

    Args:
        text: 小说全文
        context_length: 上文目标长度
        continuation_length: 续写目标长度
        overlap: 重叠章节数

    Returns:
        训练样本列表
    """
    # 先尝试按章节切分
    chapters = split_by_chapter(text)

    # 如果章节太少，按段落切分
    if len(chapters) < 5:
        segments = split_by_paragraphs(text)
    else:
        segments = chapters

    samples = []

    # 滑动窗口生成样本
    for i in range(len(segments) - overlap):
        # 上文：前 overlap 个片段
        context = "".join(segments[i:i + overlap]).strip()

        # 续写：下一个片段的开头部分
        if i + overlap < len(segments):
            next_segment = segments[i + overlap]
            continuation = next_segment[:continuation_length].strip()

            # 确保长度合理
            if len(context) >= 200 and len(continuation) >= 200:
                samples.append({
                    "context": context,
                    "continuation": continuation
                })

    return samples


def format_as_instruction(samples: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """
    格式化为指令微调格式

    Args:
        samples: 样本列表

    Returns:
        格式化后的样本
    """
    instruction_templates = [
        "请根据以上文内容，续写接下来的故事，保持原作风格、叙事节奏和人物特点。",
        "接着上文的内容，继续写下去，保持作者的写作风格。",
        "根据以上情节，续写后续故事发展。",
        "延续上文的故事，保持人物性格和世界观一致。",
    ]

    formatted = []
    for sample in samples:
        instruction = random.choice(instruction_templates)
        formatted.append({
            "instruction": instruction,
            "input": sample["context"],
            "output": sample["continuation"]
        })

    return formatted


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description="生成续写训练样本")
    parser.add_argument("--input", required=True, help="输入小说文件路径")
    parser.add_argument("--output", required=True, help="输出 JSONL 文件路径")
    parser.add_argument("--book-name", required=True, help="书籍名称")
    parser.add_argument("--context-length", type=int, default=800, help="上文长度")
    parser.add_argument("--continuation-length", type=int, default=1000, help="续写长度")
    parser.add_argument("--overlap", type=int, default=3, help="重叠章节数")

    args = parser.parse_args()

    # 读取小说
    print(f"📖 正在读取小说: {args.input}")
    with open(args.input, 'r', encoding='utf-8') as f:
        text = f.read()

    print(f"📊 小说总字数: {len(text)} 字")

    # 生成样本
    print(f"🔄 正在生成续写样本...")
    samples = generate_continuation_samples(
        text,
        context_length=args.context_length,
        continuation_length=args.continuation_length,
        overlap=args.overlap
    )

    print(f"✅ 生成了 {len(samples)} 个样本")

    # 格式化
    formatted = format_as_instruction(samples)

    # 保存
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        for sample in formatted:
            f.write(json.dumps(sample, ensure_ascii=False) + '\n')

    print(f"💾 已保存到: {output_path}")

    # 统计信息
    context_lengths = [len(s['input']) for s in formatted]
    continuation_lengths = [len(s['output']) for s in formatted]

    print(f"\n📈 统计信息:")
    print(f"  上文长度: 平均 {sum(context_lengths)/len(context_lengths):.0f} 字")
    print(f"  续写长度: 平均 {sum(continuation_lengths)/len(continuation_lengths):.0f} 字")
    print(f"  总样本数: {len(formatted)}")


if __name__ == "__main__":
    main()
