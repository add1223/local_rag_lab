# 学号：2024xxxx
import json
from pathlib import Path

from simple_vector import cosine, vectorize


def load_chunks(path: str = "index/chunks.json") -> list[dict]:
    """读取切分后的资料片段"""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def retrieve(question: str, top_k: int = 3) -> list[dict]:
    """根据问题召回最相关的Top-K资料片段"""
    query_vec = vectorize(question)
    scored = []
    
    for chunk in load_chunks():
        score = cosine(query_vec, vectorize(chunk["text"]))
        if score > 0:
            scored.append({**chunk, "score": round(score, 4)})
    
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_k]