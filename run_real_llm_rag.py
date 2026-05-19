# 学号：2024xxxx
"""
运行真实模型 RAG 演练
对比不同模型、不同角色的表现
"""
from chroma_vector_db import build_chroma_store
from llm_rag_answer import answer_with_qwen
from student_info import print_student_id


def run_case(question: str, role: str = "student", include_expired: bool = False) -> None:
    """运行一次真实模型 RAG 问答，并打印结果"""
    print("\n" + "=" * 70)
    print(f"📝 问题: {question}")
    print(f"👤 角色: {role}")
    print(f"📅 包含过期资料: {include_expired}")
    print("-" * 70)
    
    try:
        result = answer_with_qwen(
            question=question,
            role=role,
            include_expired=include_expired,
            verbose=True,
        )
    except Exception as exc:
        print(f"❌ 执行失败: {exc}")
        return
    
    print("\n" + "-" * 70)
    print("🤖 模型回答:")
    print("-" * 70)
    print(result["answer"])
    print("-" * 70)
    
    print(f"\n📚 引用来源 ({len(result['citations'])}个):")
    for cit in result["citations"][:5]:  # 最多显示5个
        print(f"   • {cit['chunk_id']}: {cit['title']} (相似度: {cit['score']})")
    
    if result["warnings"]:
        print(f"\n⚠️ 警告: {result['warnings']}")
    
    if result.get("model_used"):
        print(f"\n🔧 使用的模型: {result['model_used']}")


def main():
    print_student_id()
    
    print("\n" + "=" * 70)
    print("🚀 本地 RAG + Qwen 真实模型演练")
    print("=" * 70)
    
    # 1. 重建 ChromaDB 知识库（确保最新）
    print("\n📦 正在构建 ChromaDB 向量库...")
    build_chroma_store()
    print("✅ ChromaDB 构建完成")
    
    # 2. 测试用例
    test_cases = [
        # 基础资料内问题
        ("原石、祈愿和角色养成有什么关系？", "student", False),
        
        # 权限测试（student 不应该看到教师资料）
        ("课堂讲角色养成时有什么建议？", "student", False),
        
        # 权限测试（teacher 可以看到教师资料）
        ("课堂讲角色养成时有什么建议？", "teacher", False),
        
        # 过期资料测试（包含过期资料，应看到冲突警告）
        ("原粹树脂应该优先做什么？", "student", True),
    ]
    
    # 3. 依次执行测试
    for question, role, include_expired in test_cases:
        run_case(question, role, include_expired)
        input("\n按 Enter 继续下一个测试...")
    
    print("\n" + "=" * 70)
    print("✅ 所有测试完成！")
    print("=" * 70)


if __name__ == "__main__":
    main()