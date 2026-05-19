from rag_answer import answer_with_context
from student_info import print_student_id

print_student_id()

questions = [
    "原神玩家扮演谁？",
    "祈愿系统可以抽取什么？",
    "元素反应有哪些例子？",
    "今天食堂有什么菜？",  # 资料外问题
]

for question in questions:
    print("=" * 60)
    print(f"Q: {question}")
    result = answer_with_context(question)
    print(result["answer"])
    print(f"grounded={result['grounded']}, sources={result['sources']}")