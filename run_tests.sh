#!/bin/bash
# LocalNovelForge 测试脚本

echo "🧪 LocalNovelForge 测试套件"
echo "=========================="
echo ""

# 激活虚拟环境
if [ -d "venv" ]; then
    echo "📦 激活虚拟环境..."
    source venv/bin/activate
else
    echo "❌ 虚拟环境不存在，请先创建: python3 -m venv venv"
    exit 1
fi

# 安装测试依赖
echo ""
echo "📥 检查测试依赖..."
pip list | grep -q pyyaml || pip install pyyaml

# 运行单元测试
echo ""
echo "🔍 运行单元测试..."
echo "=========================="
python tests/test_samples.py
TEST1_RESULT=$?

# 运行集成测试
echo ""
echo ""
echo "🔗 运行集成测试..."
echo "=========================="
python tests/test_integration.py
TEST2_RESULT=$?

# 总结
echo ""
echo "=========================="
echo "📊 测试总结"
echo "=========================="

if [ $TEST1_RESULT -eq 0 ] && [ $TEST2_RESULT -eq 0 ]; then
    echo "✅ 所有测试通过！"
    echo ""
    echo "代码已验证，可以在 Win10 + GPU 环境中训练。"
    echo "请参考 docs/WIN10_SETUP_GUIDE.md 进行设置。"
    exit 0
else
    echo "❌ 部分测试失败"
    echo "  单元测试: $([ $TEST1_RESULT -eq 0 ] && echo '✅ 通过' || echo '❌ 失败')"
    echo "  集成测试: $([ $TEST2_RESULT -eq 0 ] && echo '✅ 通过' || echo '❌ 失败')"
    exit 1
fi
