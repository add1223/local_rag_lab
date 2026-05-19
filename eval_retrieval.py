from eval_cases import EVAL_CASES
from retriever import retrieve
from student_info import print_student_id

print_student_id()

hit = 0
for case in EVAL_CASES:
    results = retrieve(case["question"], top_k=3)
    retrieved_ids = [item["id"] for item in results]
    is_hit = case["expected"] in retrieved_ids
    hit += int(is_hit)
    status = "✓" if is_hit else "✗"
    print(f"{status} {case['question']}")
    print(f"   期望: {case['expected']} | 实际: {retrieved_ids}")

print(f"\n命中率: {hit}/{len(EVAL_CASES)} = {hit/len(EVAL_CASES)*100:.1f}%")