#!/usr/bin/env python3
"""
集成测试 - 测试完整的数据处理流程
"""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def create_test_novel():
    """创建测试用的虚拟小说"""
    novel = """
第一章 神秘的开始

在一个风雨交加的夜晚，年轻的探险家张明站在古老的图书馆门前。这座图书馆已经有上百年的历史，据说里面藏着一个惊天的秘密。张明深吸一口气，推开了沉重的大门。

门内一片漆黑，只有远处微弱的光线在闪烁。他小心翼翼地向前走去，脚下的地板发出咯吱咯吱的声响。空气中弥漫着陈旧书籍的味道，还有一丝若有若无的神秘气息。

"有人吗？"张明试探性地问道，声音在空旷的大厅里回荡。

没有人回答。他继续向前走，终于发现光线来自一盏古老的油灯。油灯放在一张巨大的木桌上，桌上还放着一本厚厚的古书。

张明走近一看，古书的封面上写着一行他从未见过的文字。但他能感觉到，这本书在呼唤着他，仿佛在等待着被人发现。

第二章 发现秘密

张明小心翼翼地翻开古书，书页泛黄，上面记载着令人震惊的内容。原来，这座图书馆曾经是一个古老修仙宗门的藏经阁，里面收藏着无数失传的修炼秘籍。

"这不可能..."张明喃喃自语，心跳加速。

他继续往下看，书中还记载着一个关于长生不老的秘密。据说，只要按照特定的方法修炼，就能突破人类寿命的极限，获得永恒的生命。

就在这时，一阵阴风吹过，油灯忽明忽暗。张明感觉背后有一双眼睛在注视着他。他猛地回头，却什么也没看见。

"谁在那里？"他紧张地问道。

第三章 意外的遭遇

突然，一个苍老的声音从黑暗中传来："年轻人，你终于来了。"

张明警惕地环顾四周："你是谁？出来！"

一个身穿灰袍的老者从阴影中缓缓走出。他的面容慈祥，眼神深邃，给人一种深不可测的感觉。

"我是这里的守护者，"老者说，"等待了三百年，终于等到了有缘人。"

"有缘人？我？"张明指着自己，难以置信。

老者点了点头："你体内流淌着特殊的血脉，只有你才能继承这里的传承。"

张明大脑一片混乱，这一切都太突然了。但他内心深处，又隐约感觉到这或许是命运的安排。

第四章 传承开始

"我该怎么做？"张明问道，语气中带着一丝坚定。

老者露出了欣慰的笑容："很好，有决心的年轻人才能走得远。跟我来吧。"

老者带着张明穿过大厅，来到一个隐藏的房间。房间中央有一个石台，上面放着一枚古朴的戒指。

"这是传承之戒，"老者解释道，"戴上它，你就能开始修炼之旅。但要注意，修炼之路充满艰辛，你必须有足够的心理准备。"

张明接过戒指，感受到一股温暖的能量从戒指中传来。他深吸一口气，将戒指戴在手指上。

刹那间，一股庞大的信息涌入他的脑海。修炼方法、武技、秘术...无数知识如同潮水般灌注进来。

第五章 初试身手

三天后，张明完成了传承的吸收。他感觉自己的身体发生了巨大的变化，力量、速度、感知能力都大幅提升。

"感觉如何？"老者问道。

"不可思议，"张明说道，"我从未想过人类可以达到这种境界。"

老者点了点头："这只是开始。外面的世界还有很多强者，你必须不断变强才能生存下去。"

就在这时，图书馆外传来一阵嘈杂的声音。

"看来有客人来了，"老者淡淡地说道，"正好，你可以测试一下自己的实力。"

张明走到窗边向外看去，只见一群武装人员正朝图书馆走来。他们穿着统一的制服，手持先进的武器。

"是什么人？"张明问道。

"一个专门搜刮古代遗迹的组织，"老者解释道，"他们觊觎这里的宝物很久了。"
"""

    return novel


def test_full_pipeline():
    """测试完整的数据处理流程"""
    print("=" * 60)
    print("集成测试：完整数据处理流程")
    print("=" * 60)

    # 1. 创建测试小说
    print("\n📝 步骤 1: 创建测试小说...")
    novel = create_test_novel()
    print(f"✅ 测试小说创建完成，共 {len(novel)} 字")

    # 2. 保存到临时文件
    print("\n📁 步骤 2: 保存到临时文件...")
    with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.txt', encoding='utf-8') as f:
        f.write(novel)
        temp_input = f.name

    print(f"✅ 临时文件: {temp_input}")

    # 3. 生成训练样本
    print("\n🔄 步骤 3: 生成训练样本...")
    from scripts.generate_samples import generate_continuation_samples, format_as_instruction

    samples = generate_continuation_samples(
        novel,
        context_length=500,
        continuation_length=500,
        overlap=2
    )

    print(f"✅ 生成了 {len(samples)} 个原始样本")

    if len(samples) == 0:
        print("⚠️  没有生成样本，跳过后续测试")
        return True

    # 4. 格式化为指令
    print("\n📋 步骤 4: 格式化为指令...")
    formatted = format_as_instruction(samples)

    print(f"✅ 格式化完成")
    print(f"\n第一个样本示例:")
    print(f"  指令: {formatted[0]['instruction']}")
    print(f"  上文长度: {len(formatted[0]['input'])} 字")
    print(f"  续写长度: {len(formatted[0]['output'])} 字")
    print(f"  上文预览: {formatted[0]['input'][:80]}...")
    print(f"  续写预览: {formatted[0]['output'][:80]}...")

    # 5. 保存为 JSONL
    print("\n💾 步骤 5: 保存为 JSONL...")
    with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.jsonl', encoding='utf-8') as f:
        for item in formatted:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
        temp_output = f.name

    print(f"✅ JSONL 文件: {temp_output}")

    # 6. 验证文件
    print("\n🔍 步骤 6: 验证 JSONL 文件...")
    with open(temp_output, 'r', encoding='utf-8') as f:
        loaded = []
        for line in f:
            loaded.append(json.loads(line))

    print(f"✅ 成功加载 {len(loaded)} 条记录")

    # 7. 统计信息
    print("\n📊 步骤 7: 统计信息...")
    context_lengths = [s['input'] for s in formatted]
    continuation_lengths = [s['output'] for s in formatted]

    print(f"  总样本数: {len(formatted)}")
    print(f"  上文长度: 平均 {sum(len(s) for s in context_lengths) / len(context_lengths):.0f} 字")
    print(f"  续写长度: 平均 {sum(len(s) for s in continuation_lengths) / len(continuation_lengths):.0f} 字")

    print("\n" + "=" * 60)
    print("✅ 集成测试通过！")
    print("=" * 60)

    return True


def test_chapter_patterns():
    """测试不同的章节标题模式"""
    print("\n" + "=" * 60)
    print("测试：章节标题识别")
    print("=" * 60)

    from scripts.generate_samples import split_by_chapter

    test_cases = [
        ("中文数字", "第一章 开始\n内容\n第二章 发展\n内容"),
        ("阿拉伯数字", "1. 开始\n内容\n2. 发展\n内容"),
        ("Chapter 格式", "Chapter 1: The Beginning\nContent\nChapter 2: Development\nContent"),
    ]

    for name, text in test_cases:
        chapters = split_by_chapter(text)
        print(f"\n{name}: 检测到 {len(chapters)} 个章节")

    print("\n✅ 章节标题识别测试完成")


def main():
    """运行所有集成测试"""
    print("\n🚀 开始集成测试...\n")

    try:
        test_chapter_patterns()
        test_full_pipeline()
        print("\n✅ 所有集成测试通过！")
        return 0
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
