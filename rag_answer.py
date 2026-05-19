# 学号：2024xxxx
from retriever import retrieve


def build_context(chunks: list[dict]) -> str:
    """将检索片段整理成上下文"""
    lines = []
    for chunk in chunks:
        lines.append(f"[{chunk['id']}|{chunk['source']}] {chunk['text']}")
    return "\n".join(lines)


def answer_with_context(question: str) -> dict:
    """基于检索上下文生成回答（规则化版本，不调用模型）"""
    chunks = retrieve(question, top_k=3)
    
    if not chunks:
        return {
            "answer": "资料中没有找到足够依据，无法回答该问题。",
            "sources": [],
            "grounded": False,
        }
    
    context = build_context(chunks)
    answer = f"根据以下资料：\n{context}\n\n针对问题“{question}”，可依据上述资料作答。"
    
    return {
        "answer": answer,
        "sources": [chunk["id"] for chunk in chunks],
        "grounded": True,
    }