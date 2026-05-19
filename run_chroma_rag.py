from chroma_vector_db import build_chroma_store, search_chroma_db
from governed_rag import detect_conflicts, format_citation, synthesize_answer
from student_info import print_student_id

print_student_id()


def answer_with_chroma(question: str, role: str = "student", include_expired: bool = False):
    chunks = search_chroma_db(question, role=role, top_k=5, include_expired=include_expired)
    
    if not chunks:
        return {
            "answer": "资料中没有找到足够依据，无法回答该问题。",
            "citations": [],
            "warnings": [],
            "grounded": False,
        }
    
    warnings = []
    if any(chunk["expired"] for chunk in chunks):
        warnings.append("检索结果包含过期资料，请优先参考未过期来源")
    
    conflicts = detect_conflicts(chunks)
    if conflicts:
        warnings.append(f"检测到冲突内容：{conflicts}，需要人工确认")
    
    return {
        "answer": synthesize_answer(question, chunks, warnings),
        "citations": [format_citation(chunk) for chunk in chunks],
        "warnings": warnings,
        "grounded": True,
    }


build_chroma_store()

test_cases = [
    ("课堂讲角色养成时有什么建议？", "student", False),
    ("课堂讲角色养成时有什么建议？", "teacher", False),
    ("原粹树脂应该优先做什么？", "student", True),
]

for question, role, include_expired in test_cases:
    print("=" * 70)
    print(f"问题: {question}")
    print(f"角色: {role}")
    result = answer_with_chroma(question, role=role, include_expired=include_expired)
    print(result["answer"])
    print(f"\n引用: {[c['chunk_id'] for c in result['citations']]}")
    if result["warnings"]:
        print(f"警告: {result['warnings']}")