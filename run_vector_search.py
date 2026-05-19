from vector_db import search_vector_db
from student_info import print_student_id

print_student_id()

question = "课堂讲角色养成时有什么建议？"

for role in ["student", "teacher"]:
    print("=" * 60)
    print(f"Role: {role}")
    results = search_vector_db(question, role=role)
    for item in results:
        status = "已过期" if item["expired"] else "有效"
        print(f"  [{item['chunk_id']}] {item['metadata']['title']} ({status}) score={item['score']}")