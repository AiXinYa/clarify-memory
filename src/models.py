# -*- coding: utf-8 -*-
"""
src/models.py
数据模型 — 输入 / 输出 / 中间态
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


# ══════════════════════════════════════════════════════════════════════════════
# 输入
# ══════════════════════════════════════════════════════════════════════════════

class MessageRole(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


class Message(BaseModel):
    role: MessageRole
    content: str


class PipelineInput(BaseModel):
    """main.py 的输入参数"""
    user_id: str
    agent_id: str = "default_agent"
    conversation_id: str = ""
    chat_id: str = ""
    language: str = Field(default="en", description="Prompt 语言: 'en' | 'zh'")

    history_context: list[Message] = Field(default_factory=list)
    current_question: str = Field(..., description="助手的追问/反问")
    current_answer: str = Field(..., description="用户的回答")


# ══════════════════════════════════════════════════════════════════════════════
# 中间态
# ══════════════════════════════════════════════════════════════════════════════

class ClarificationResult(BaseModel):
    is_clarification: bool
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str = ""


class MemoryCategory(str, Enum):
    USER_PREFERENCE = "user_preference"
    SEMANTIC_KNOWLEDGE = "semantic_knowledge"


# ── 可结构化的子类别（支持 KV） ──
KV_CAPABLE_SUBCATEGORIES = {
    "region_mapping",
    "time_mapping",
    "kpi_threshold",
    "business_rule",
    "comparison_definition",
}


class KVData(BaseModel):
    """
    结构化 KV 数据。

    示例:
      region_mapping:  key="东区", value=["上海","杭州","南京"]
      kpi_threshold:   key="接通率", value={"direction":">=","threshold":98,"unit":"%"}
      time_mapping:    key="上午",  value={"start":"08:00","end":"12:00"}
    """
    key: str
    value: Any  # list / dict / str / number


class ExtractedMemory(BaseModel):
    """从对话中提取的单条候选记忆"""
    memory: str = Field(..., description="自然语言描述")
    category: MemoryCategory
    sub_category: str
    confidence: float = Field(ge=0.0, le=1.0, default=0.9)
    kv_data: Optional[KVData] = Field(default=None, description="结构化 KV（可选）")

    @property
    def is_kv_capable(self) -> bool:
        return self.sub_category in KV_CAPABLE_SUBCATEGORIES and self.kv_data is not None


class MemoryAction(str, Enum):
    ADD = "ADD"
    UPDATE = "UPDATE"
    DELETE = "DELETE"
    NONE = "NONE"


class MemoryOperation(BaseModel):
    """mem0 风格的记忆操作决策"""
    action: MemoryAction
    memory_text: str = Field(..., description="最终记忆文本")
    existing_memory_id: Optional[str] = None
    reason: str = ""
    kv_data: Optional[KVData] = None


# ══════════════════════════════════════════════════════════════════════════════
# 输出
# ══════════════════════════════════════════════════════════════════════════════

class OperationResult(BaseModel):
    action: MemoryAction
    memory_id: str
    memory_text: str
    old_memory_text: Optional[str] = None
    kv_data: Optional[dict] = None
    reason: str = ""


class PipelineOutput(BaseModel):
    is_clarification: bool
    clarification_confidence: float = 0.0
    clarification_reasoning: str = ""

    extracted_memories: list[ExtractedMemory] = Field(default_factory=list)
    operations: list[OperationResult] = Field(default_factory=list)

    user_id: str = ""
    conversation_id: str = ""
    chat_id: str = ""
