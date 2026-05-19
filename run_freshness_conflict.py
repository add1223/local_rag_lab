# 学号：2024xxxx
"""
过期文档识别与冲突内容提示
测试 RAG 系统对过期资料和冲突内容的处理能力
"""
from governed_rag import answer_with_governance
from student_info import print_student_id


def print_result(question: str, role: str, include_expired: bool, result: dict):
    """打印测试结果"""
    print("\n" + "=" * 70)
    print(f"📝 问题: {question}")
    print(f"👤 角色: {role}")
    print(f"📅 包含过期资料: {include_expired}")
    print("-" * 50)
    print(result["answer"])
    print("-" * 50)
    
    if result["citations"]:
        print(f"\n📚 引用来源 ({len(result['citations'])}个):")
        for cit in result["citations"][:5]:
            expired_flag = "⚠️已过期" if cit.get("expired") else "✅有效"
            print(f"   • {cit['chunk_id']} {expired_flag}: {cit['title']} (相似度: {cit['score']})")
    
    if result["warnings"]:
        print(f"\n⚠️ 系统警告:")
        for w in result["warnings"]:
            print(f"   • {w}")
    
    print(f"\n📊 grounded: {result['grounded']}")


def main():
    print_student_id()
    
    print("\n" + "=" * 70)
    print("🔍 过期文档识别与冲突内容提示测试")
    print("=" * 70)
    
    # ========== 测试1：只检索未过期资料 ==========
    print("\n【测试1】只检索未过期资料（默认行为）")
    result1 = answer_with_governance(
        question="原粹树脂应该优先做什么？",
        role="student",
        include_expired=False,  # 不包含过期资料
    )
    print_result(
        question="原粹树脂应该优先做什么？",
        role="student",
        include_expired=False,
        result=result1,
    )
    
    # ========== 测试2：包含过期资料（应显示冲突警告） ==========
    print("\n【测试2】包含过期资料（应显示冲突警告）")
    result2 = answer_with_governance(
        question="原粹树脂应该优先做什么？",
        role="student",
        include_expired=True,  # 包含过期资料
    )
    print_result(
        question="原粹树脂应该优先做什么？",
        role="student",
        include_expired=True,
        result=result2,
    )
    
    # ========== 测试3：过期资料被标记 ==========
    print("\n【测试3】检查过期资料是否被正确标记")
    
    # 查看过期资料的状态
    from vector_db import load_vector_store, is_expired
    
    records = load_vector_store()
    print("\n资料过期状态检查:")
    for record in records:
        metadata = record["metadata"]
        expired = is_expired(metadata)
        status = "❌已过期" if expired else "✅有效"
        if expired:
            print(f"   {status}: {record['chunk_id']} - {metadata['title']} (过期于: {metadata['expires_at']})")
        else:
            print(f"   {status}: {record['chunk_id']} - {metadata['title']}")
    
    # ========== 测试4：冲突检测详细展示 ==========
    print("\n【测试4】冲突检测详细展示")
    from governed_rag import detect_conflicts
    
    # 获取包含过期资料的检索结果
    from vector_db import search_vector_db
    chunks = search_vector_db(
        question="原粹树脂应该优先做什么？",
        role="student",
        include_expired=True,
    )
    
    print("\n检索到的相关片段:")
    for chunk in chunks:
        meta = chunk["metadata"]
        claim_key = meta.get("claim_key")
        claim_value = meta.get("claim_value")
        if claim_key and claim_value:
            print(f"   • {chunk['chunk_id']}: {claim_key} = {claim_value}")
        print(f"     文本: {chunk['text'][:60]}...")
        print(f"     过期: {chunk['expired']}")
    
    # 检测冲突
    conflicts = detect_conflicts(chunks)
    if conflicts:
        print(f"\n⚠️ 检测到冲突:")
        for key, values in conflicts.items():
            print(f"   主题 '{key}' 出现不同结论:")
            for value, chunk_ids in values.items():
                print(f"      - {value}: {chunk_ids}")
    else:
        print("\n✅ 未检测到冲突")
    
    # ========== 测试5：综合问题测试 ==========
    print("\n【测试5】综合问题（包含过期资料和冲突）")
    result3 = answer_with_governance(
        question="关于原粹树脂的使用，资料中有什么建议？",
        role="student",
        include_expired=True,
    )
    print_result(
        question="关于原粹树脂的使用，资料中有什么建议？",
        role="student",
        include_expired=True,
        result=result3,
    )
    
    print("\n" + "=" * 70)
    print("✅ 过期识别与冲突检测测试完成")
    print("=" * 70)
    
    # 总结
    print("\n📋 测试总结:")
    print("   1. 过期资料应被标记或过滤")
    print("   2. 包含过期资料时应显示警告")
    print("   3. 同一主题出现不同结论时应检测冲突")
    print("   4. 有冲突时应提示人工确认，不给唯一结论")


if __name__ == "__main__":
    main()