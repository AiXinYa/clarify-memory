# -*- coding: utf-8 -*-
"""
src/memory/manager.py
记忆管理器 — mem0 风格 search → decide → execute

双库写入：
  - ChromaDB: 向量索引 + 自然语言文本（用于语义搜索）
  - SQLite:   结构化 KV 数据（用于精确查询）

两库通过相同的 memory_id 关联。
"""
import json
import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from config import AppConfig
from src.llm_client import LLMClient
from src.models import (
    ExtractedMemory,
    KVData,
    MemoryAction,
    MemoryOperation,
    OperationResult,
)
from src.prompts.update import get_update_system_prompt, build_update_user_prompt

from .kv_store import SQLiteKVStore
from .vector_store import ChromaVectorStore

logger = logging.getLogger(__name__)


class MemoryManager:
    """
    记忆管理器 — 双库架构

    对每条提取的记忆:
      1. Search: ChromaDB 向量相似度搜索
      2. Decide: LLM 决策 ADD / UPDATE / DELETE / NONE
      3. Execute: 同时写入 ChromaDB + SQLite
    """

    def __init__(
        self,
        config: AppConfig,
        llm: LLMClient,
        vector_store: ChromaVectorStore,
        kv_store: SQLiteKVStore,
    ):
        self.config = config
        self.llm = llm
        self.vector_store = vector_store
        self.kv_store = kv_store

    def process_memories(
        self,
        extracted_memories: list[ExtractedMemory],
        user_id: str,
        agent_id: str = "default_agent",
        conversation_id: str = "",
        chat_id: str = "",
        lang: str = "en",
    ) -> list[OperationResult]:
        results: list[OperationResult] = []
        for mem in extracted_memories:
            try:
                result = self._process_single(
                    mem, user_id, agent_id, conversation_id, chat_id, lang
                )
                if result:
                    results.append(result)
            except Exception as e:
                logger.error("Error processing memory '%s': %s", mem.memory[:50], e)
        return results

    # ══════════════════════════════════════════════════════════════════════════
    # 核心三步流程
    # ══════════════════════════════════════════════════════════════════════════

    def _process_single(
        self,
        mem: ExtractedMemory,
        user_id: str,
        agent_id: str,
        conversation_id: str,
        chat_id: str,
        lang: str,
    ) -> Optional[OperationResult]:

        # ── Step 1: Search ──
        filters = self._build_filters(user_id, mem)
        similar = self.vector_store.search(
            query=mem.memory,
            top_k=self.config.pipeline.similarity_top_k,
            filters=filters,
        )
        relevant = [m for m in similar if m["distance"] <= self.config.pipeline.similarity_threshold]

        logger.info(
            "Search '%s': %d found, %d relevant",
            mem.memory[:50], len(similar), len(relevant),
        )

        # ── Step 2: Decide ──
        operation = self._decide(mem, relevant, lang)

        # ── Step 3: Execute (双库写入) ──
        return self._execute(operation, mem, user_id, agent_id, conversation_id, chat_id)

    def _build_filters(self, user_id: str, mem: ExtractedMemory) -> dict:
        if mem.category.value == "user_preference":
            return {"$and": [
                {"user_id": {"$eq": user_id}},
                {"category": {"$eq": "user_preference"}},
            ]}
        return {"category": {"$eq": "semantic_knowledge"}}

    def _decide(
        self,
        mem: ExtractedMemory,
        existing: list[dict],
        lang: str,
    ) -> MemoryOperation:

        # 快速路径: 无相似 → ADD
        if not existing:
            return MemoryOperation(
                action=MemoryAction.ADD,
                memory_text=mem.memory,
                kv_data=mem.kv_data,
                reason="No similar memories found.",
            )

        # 快速路径: 极高相似 → NONE
        for ex in existing:
            if ex["distance"] <= self.config.pipeline.dedup_threshold:
                return MemoryOperation(
                    action=MemoryAction.NONE,
                    memory_text=mem.memory,
                    existing_memory_id=ex["id"],
                    kv_data=mem.kv_data,
                    reason=f"Near-duplicate (distance={ex['distance']:.4f}).",
                )

        # 一般路径: LLM 决策
        existing_for_prompt = [
            {"id": m["id"], "memory": m["memory"],
             "category": m.get("category", ""), "sub_category": m.get("sub_category", "")}
            for m in existing
        ]

        system_prompt = get_update_system_prompt(lang)
        user_prompt = build_update_user_prompt(mem.memory, existing_for_prompt, lang)
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        try:
            result = self.llm.call_for_json(messages)
            ops = result.get("operations", []) if isinstance(result, dict) else []
            if not ops:
                return MemoryOperation(
                    action=MemoryAction.ADD, memory_text=mem.memory,
                    kv_data=mem.kv_data, reason="LLM returned no ops, default ADD.",
                )
            op = ops[0]
            return MemoryOperation(
                action=MemoryAction(op["action"]),
                memory_text=op.get("memory_text", mem.memory),
                existing_memory_id=op.get("existing_memory_id"),
                kv_data=mem.kv_data,
                reason=op.get("reason", ""),
            )
        except Exception as e:
            logger.warning("LLM decide failed, default ADD: %s", e)
            return MemoryOperation(
                action=MemoryAction.ADD, memory_text=mem.memory,
                kv_data=mem.kv_data, reason=f"LLM failed ({e}), default ADD.",
            )

    def _execute(
        self,
        op: MemoryOperation,
        mem: ExtractedMemory,
        user_id: str,
        agent_id: str,
        conversation_id: str,
        chat_id: str,
    ) -> Optional[OperationResult]:

        now = datetime.now(timezone.utc).isoformat()
        base_meta = {
            "category": mem.category.value,
            "sub_category": mem.sub_category,
            "user_id": user_id,
            "agent_id": agent_id,
            "confidence": mem.confidence,
            "source_conversation_id": conversation_id,
            "source_chat_id": chat_id,
            "updated_at": now,
        }
        # KV 元数据
        kv_meta = dict(base_meta)
        if op.kv_data:
            kv_meta["kv_key"] = op.kv_data.key
            kv_meta["kv_value"] = op.kv_data.value

        kv_dict = {"key": op.kv_data.key, "value": op.kv_data.value} if op.kv_data else None

        if op.action == MemoryAction.ADD:
            new_id = str(uuid.uuid4())
            base_meta["created_at"] = now
            kv_meta["created_at"] = now

            self.vector_store.add(new_id, op.memory_text, base_meta)
            self.kv_store.add(new_id, op.memory_text, kv_meta)

            return OperationResult(
                action=MemoryAction.ADD, memory_id=new_id,
                memory_text=op.memory_text, kv_data=kv_dict, reason=op.reason,
            )

        elif op.action == MemoryAction.UPDATE:
            eid = op.existing_memory_id
            if not eid:
                # fallback to ADD
                op.action = MemoryAction.ADD
                op.reason = "UPDATE lacked existing_id, converted to ADD."
                return self._execute(op, mem, user_id, agent_id, conversation_id, chat_id)

            old = self.vector_store.get(eid)
            old_text = old["memory"] if old else ""
            base_meta["created_at"] = old.get("created_at", now) if old else now
            kv_meta["created_at"] = base_meta["created_at"]

            self.vector_store.update(eid, op.memory_text, base_meta)
            self.kv_store.update(eid, op.memory_text, kv_meta)

            return OperationResult(
                action=MemoryAction.UPDATE, memory_id=eid,
                memory_text=op.memory_text, old_memory_text=old_text,
                kv_data=kv_dict, reason=op.reason,
            )

        elif op.action == MemoryAction.DELETE:
            eid = op.existing_memory_id
            if eid:
                old = self.vector_store.get(eid)
                old_text = old["memory"] if old else ""
                self.vector_store.delete(eid)
                self.kv_store.delete(eid)
                return OperationResult(
                    action=MemoryAction.DELETE, memory_id=eid,
                    memory_text="", old_memory_text=old_text, reason=op.reason,
                )

        elif op.action == MemoryAction.NONE:
            return OperationResult(
                action=MemoryAction.NONE,
                memory_id=op.existing_memory_id or "",
                memory_text=op.memory_text, kv_data=kv_dict, reason=op.reason,
            )

        return None
