# 学号：2024xxxx
"""
大模型 RAG 回答模块
将 ChromaDB 检索结果交给本地 Qwen 模型生成回答
"""
import json
import os
import urllib.error
import urllib.request

from chroma_vector_db import search_chroma_db
from governed_rag import detect_conflicts, format_citation


# ========== 系统提示词 ==========
SYSTEM_PROMPT = """你是一个严格基于资料回答的 RAG 助手。

【重要规则】
1. 你只能依据 <context> 中的资料回答用户问题
2. 如果资料不足，请明确说"资料中没有足够依据"
3. 回答必须保留方括号中的引用编号，例如 [genshin_basics_v1#c002]
4. 如果系统提示存在过期或冲突资料，不要给出唯一确定结论
5. 回答应简洁，最多5条要点

【禁止行为】
- 不要编造资料中不存在的内容
- 不要使用你自己的知识补充资料外的信息
- 不要忽略引用来源"""


# ========== 上下文构建 ==========
def build_context(chunks: list[dict]) -> str:
    """把已通过权限和时效过滤的检索片段整理成模型上下文"""
    lines = []
    for chunk in chunks:
        meta = chunk["metadata"]
        status = "已过期" if chunk["expired"] else "有效"
        lines.append(
            f"[{chunk['chunk_id']}] "
            f"标题：{meta['title']}；"
            f"来源：{meta['source']}；"
            f"更新时间：{meta['updated_at']}；"
            f"状态：{status}；"
            f"内容：{chunk['text']}"
        )
    return "\n".join(lines)


def build_warnings(chunks: list[dict]) -> list[str]:
    """根据检索结果生成工程告警"""
    warnings = []
    
    # 过期警告
    if any(chunk["expired"] for chunk in chunks):
        warnings.append("检索结果包含过期资料，请优先参考未过期来源")
    
    # 冲突检测
    conflicts = detect_conflicts(chunks)
    if conflicts:
        warnings.append(f"检测到冲突内容：{conflicts}，需要人工确认")
    
    return warnings


# ========== Ollama Qwen 配置 ==========
def qwen_config() -> dict:
    """读取本地 Qwen 的连接参数"""
    return {
        "base_url": os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        "model": os.getenv("QWEN_MODEL", "qwen3.5:9b"),  # 默认用27b，可改为35b
        "max_tokens": int(os.getenv("QWEN_MAX_TOKENS", "1024")),
    }


def ollama_chat_url(base_url: str) -> str:
    """转换成 Ollama 原生 chat 接口地址"""
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    return f"{root}/api/chat"


def call_qwen(messages: list[dict]) -> str:
    """通过 Ollama 原生 chat 接口调用本地 Qwen"""
    config = qwen_config()
    
    payload = {
        "model": config["model"],
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": 0.2,      # 低温度，减少随机性
            "num_predict": config["max_tokens"],
        },
    }
    
    print(f"   [调用模型: {config['model']}]")
    
    request = urllib.request.Request(
        ollama_chat_url(config["base_url"]),
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )

    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise RuntimeError(f"无法连接 Ollama，请确保服务已启动：{exc}") from exc
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Ollama 返回了无效的 JSON：{exc}") from exc

    # 检查是否被截断
    if data.get("done_reason") == "length":
        raise RuntimeError(
            "Qwen 输出被 token 上限截断。"
            "请调大 QWEN_MAX_TOKENS，例如设置为 2048 或 4096。"
        )

    message = data.get("message", {})
    answer = (message.get("content") or "").strip()
    
    if answer:
        return answer

    raise RuntimeError("Qwen 返回了空答案，请检查模型状态和提示词。")


# ========== 主入口：RAG + 大模型 ==========
def answer_with_qwen(
    question: str,
    role: str = "student",
    include_expired: bool = False,
    verbose: bool = True,
) -> dict:
    """
    先执行 RAG 检索治理，再把可访问上下文交给本地 Qwen 生成
    
    参数:
        question: 用户问题
        role: 角色（student/teacher）
        include_expired: 是否包含过期资料
        verbose: 是否打印详细日志
    """
    if verbose:
        print(f"\n  [检索中] 问题: {question[:50]}...")
    
    # 步骤1：检索层完成权限、过期过滤和 Top-K 召回
    chunks = search_chroma_db(
        question=question,
        role=role,
        top_k=5,
        include_expired=include_expired,
    )

    # 步骤2：无检索结果时直接拒答
    if not chunks:
        if verbose:
            print("  [结果] 未找到相关资料")
        return {
            "answer": "资料中没有找到足够依据，无法回答该问题。",
            "citations": [],
            "warnings": [],
            "grounded": False,
            "model_used": None,
        }

    # 步骤3：生成告警信息
    warnings = build_warnings(chunks)
    context = build_context(chunks)
    
    if verbose:
        print(f"  [检索到] {len(chunks)} 个相关片段")
        if warnings:
            print(f"  [警告] {warnings}")
    
    # 步骤4：构建模型输入（只包含已经筛选过的上下文）
    warning_text = "；".join(warnings) if warnings else "无"
    user_prompt = f"""<context>
{context}
</context>

系统提示：{warning_text}

用户问题：{question}

请基于上述 <context> 中的资料回答问题，并保留引用编号。"""

    # 步骤5：调用本地 Qwen 模型
    if verbose:
        print(f"  [调用模型生成回答...]")
    
    try:
        answer = call_qwen([
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ])
    except Exception as exc:
        if verbose:
            print(f"  [模型调用失败] {exc}")
        return {
            "answer": f"模型调用失败：{exc}",
            "citations": [format_citation(chunk) for chunk in chunks],
            "warnings": warnings,
            "grounded": True,
            "model_used": qwen_config()["model"],
            "error": str(exc),
        }

    if verbose:
        print(f"  [回答完成] 长度: {len(answer)} 字符")

    return {
        "answer": answer,
        "citations": [format_citation(chunk) for chunk in chunks],
        "warnings": warnings,
        "grounded": True,
        "model_used": qwen_config()["model"],
    }


# ========== 简单测试（直接运行此文件时执行） ==========
if __name__ == "__main__":
    from student_info import print_student_id
    print_student_id()
    
    print("\n" + "=" * 70)
    print("本地 Qwen 模型 RAG 测试")
    print("=" * 70)
    
    # 测试问题
    test_questions = [
        "原石有什么用途？",
        "课堂讲角色养成时有什么建议？",
    ]
    
    for q in test_questions:
        print(f"\n--- 问题: {q} ---")
        result = answer_with_qwen(q, role="student", verbose=True)
        print(f"\n【回答】\n{result['answer']}")
        print(f"\n【引用】{len(result['citations'])}个: {[c['chunk_id'] for c in result['citations']]}")
        if result['warnings']:
            print(f"【警告】{result['warnings']}")
        print("-" * 50)