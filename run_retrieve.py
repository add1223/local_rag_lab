from retriever import retrieve
from student_info import print_student_id

print_student_id()

questions = [
    "原石有什么用途？",
    "圣遗物有什么作用？",
    "今天现实天气怎么样？",  # 资料外问题
]

for question in questions:
    print("=" * 60)
    print(f"Q: {question}")
    results = retrieve(question)
    if results:
        for item in results:
            print(f"  [{item['id']}] score={item['score']}: {item['text'][:60]}...")
    else:
        print("  未找到相关资料")