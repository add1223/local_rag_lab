from governed_rag import answer_with_governance
from student_info import print_student_id

print_student_id()

test_cases = [
    ("原石、祈愿和角色养成有什么关系？", "student", False),
    ("课堂讲角色养成时有什么建议？", "student", False),
    ("课堂讲角色养成时有什么建议？", "teacher", False),
]

for question, role, include_expired in test_cases:
    print("=" * 70)
    print(f"问题: {question}")
    print(f"角色: {role}")
    result = answer_with_governance(question, role=role, include_expired=include_expired)
    print(result["answer"])
    print(f"\n引用来源: {len(result['citations'])}个")
    for cit in result["citations"]:
        print(f"  - {cit['chunk_id']}: {cit['title']} (score={cit['score']})")
    if result["warnings"]:
        print(f"警告: {result['warnings']}")