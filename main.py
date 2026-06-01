# -*- coding: utf-8 -*-
"""
main.py — 入口

输入参数:
  history_context, current_question, current_answer,
  user_id, agent_id, conversation_id, chat_id, language

流程:
  1. 判断 answer 是否为澄清
  2. 若是 → 提取记忆（含 KV 结构化）
  3. 对每条记忆 → mem0 风格 search→decide→execute → 写入 ChromaDB + SQLite
"""
import json
import logging
import sys
from typing import Optional

from config import AppConfig
from src.models import Message, MessageRole, PipelineInput
from src.pipeline import ClarifyMemoryPipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-5s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("main")


def run(
    history_context: list[dict[str, str]],
    current_question: str,
    current_answer: str,
    user_id: str,
    agent_id: str = "default_agent",
    conversation_id: str = "",
    chat_id: str = "",
    language: str = "en",
    config: Optional[AppConfig] = None,
) -> dict:
    """
    主函数。

    Args:
        history_context: [{"role":"user"|"assistant", "content":"..."}]
        current_question: 助手追问
        current_answer: 用户回答
        user_id, agent_id, conversation_id, chat_id: 标识
        language: "en" | "zh"
        config: 可选自定义配置

    Returns:
        PipelineOutput dict
    """
    messages = [
        Message(role=MessageRole(m["role"]), content=m["content"])
        for m in history_context
    ]
    pipeline_input = PipelineInput(
        user_id=user_id, agent_id=agent_id,
        conversation_id=conversation_id, chat_id=chat_id,
        language=language, history_context=messages,
        current_question=current_question, current_answer=current_answer,
    )
    pipeline = ClarifyMemoryPipeline(config)
    return pipeline.run(pipeline_input).model_dump()


def main_cli():
    if len(sys.argv) > 1 and sys.argv[1] != "-":
        with open(sys.argv[1], "r", encoding="utf-8") as f:
            data = json.load(f)
    elif len(sys.argv) > 1 and sys.argv[1] == "-":
        data = json.load(sys.stdin)
    else:
        data = _demo_input()
        print("Running demo...\n")

    result = run(
        history_context=data.get("history_context", []),
        current_question=data["current_question"],
        current_answer=data["current_answer"],
        user_id=data["user_id"],
        agent_id=data.get("agent_id", "default_agent"),
        conversation_id=data.get("conversation_id", ""),
        chat_id=data.get("chat_id", ""),
        language=data.get("language", "en"),
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def _demo_input() -> dict:
    return {
        "user_id": "user_001",
        "agent_id": "telecom_agent",
        "conversation_id": "conv_demo_001",
        "chat_id": "chat_005",
        "language": "zh",
        "history_context": [
            {"role": "user", "content": "帮我看看东区最近的告警情况"},
            {"role": "assistant", "content": "请问您说的东区具体包含哪些城市或节点？"},
        ],
        "current_question": "请问您说的东区具体包含哪些城市或节点？",
        "current_answer": "东区包括上海、杭州、南京三个城市的核心网节点",
    }


if __name__ == "__main__":
    main_cli()
