from rag_answer import answer_with_context
from student_info import print_student_id

print_student_id()

out_of_scope = [
    "今天北京天气怎么样？",
    "请推荐一款手机。",
    "请解释量子力学的测不准原理。",
]

print("资料外拒答测试：")
for question in out_of_scope:
    result = answer_with_context(question)
    status = "✓" if not result["grounded"] else "✗"
    print(f"{status} Q: {question}")
    print(f"   grounded={result['grounded']}")
    print(f"   回答: {result['answer'][:80]}...")