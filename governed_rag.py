# 学号：2024xxxx
from collections import defaultdict

from vector_db import is_expired, search_vector_db


def format_citation(chunk: dict) -> dict:
    """格式化引用来源"""
    metadata = chunk["metadata"]
    return {
        "chunk_id": chunk["chunk_id"],
        "title": metadata["title"],
        "source": metadata["source"],
        "updated_at": metadata["updated_at"],
        "expires_at": metadata["expires_at"],
        "score": chunk["score"],
        "expired": chunk["expired"],
    }


def detect_conflicts(chunks: list[dict]) -> dict:
    """检测同一主题下的冲突内容"""
    grouped = {}
    for chunk in chunks:
        metadata = chunk["metadata"]
        key = metadata.get("claim_key")
        value = metadata.get("claim_value")
        if key and value:
            if key not in grouped:
                grouped[key] = {}
            if value not in grouped[key]:
                grouped[key][value] = []
            grouped[key][value].append(chunk["chunk_id"])
    
    # 只返回有冲突的（同一个key有多个不同value）
    conflicts = {}
    for key, values in grouped.items():
        if len(values) > 1:
            conflicts[key] = dict(values)
    return conflicts


def build_evidence_lines(chunks: list[dict]) -> list[str]:
    """构建证据行"""
    lines = []
    for chunk in chunks:
        meta = chunk["metadata"]
        status = "已过期" if chunk["expired"] else "有效"
        lines.append(
            f"- {chunk['text']} "
            f"[{chunk['chunk_id']}；{meta['title']}；{status}；score={chunk['score']}]"
        )
    return lines


def synthesize_answer(question: str, chunks: list[dict], warnings: list[str]) -> str:
    """合成规则化回答"""
    evidence = "\n".join(build_evidence_lines(chunks))
    warning_text = ""
    if warnings:
        warning_text = "⚠️ 注意：" + "；".join(warnings) + "\n\n"
    
    return (
        f"问题：{question}\n\n"
        f"{warning_text}"
        f"根据当前可访问资料，综合如下：\n"
        f"{evidence}\n\n"
        f"以上回答仅基于列出的引用来源。"
    )


def answer_with_governance(
    question: str,
    role: str = "student",
    include_expired: bool = False,
) -> dict:
    """执行检索治理流程"""
    chunks = search_vector_db(
        question=question,
        role=role,
        top_k=5,
        include_expired=include_expired,
    )

    if not chunks:
        return {
            "answer": "资料中没有找到足够依据，无法回答该问题。",
            "citations": [],
            "warnings": [],
            "grounded": False,
        }

    warnings = []
    
    # 过期警告
    if any(chunk["expired"] for chunk in chunks):
        warnings.append("检索结果包含过期资料，请优先参考未过期来源")
    
    # 冲突检测
    conflicts = detect_conflicts(chunks)
    if conflicts:
        warnings.append(f"检测到同一主题存在冲突内容：{conflicts}，需要人工确认")

    return {
        "answer": synthesize_answer(question, chunks, warnings),
        "citations": [format_citation(chunk) for chunk in chunks],
        "warnings": warnings,
        "grounded": True,
    }