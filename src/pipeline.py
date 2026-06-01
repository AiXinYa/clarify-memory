# -*- coding: utf-8 -*-
"""
src/pipeline.py
主流水线 — 澄清检测 → 记忆提取 → 记忆更新

使用用户项目的 LLMClient（兼容 vLLM / OpenAI 接口）
"""
import logging
from typing import Optional

from config import AppConfig
from src.llm_client import LLMClient
from src.memory.kv_store import SQLiteKVStore
from src.memory.manager import MemoryManager
from src.memory.vector_store import ChromaVectorStore
from src.models import (
    ClarificationResult,
    ExtractedMemory,
    KVData,
    MemoryCategory,
    Message,
    PipelineInput,
    PipelineOutput,
)
from src.prompts.clarification import (
    get_clarification_system_prompt,
    build_clarification_user_prompt,
)
from src.prompts.extraction import (
    get_extraction_system_prompt,
    build_extraction_user_prompt,
)

logger = logging.getLogger(__name__)


class ClarifyMemoryPipeline:
    """澄清触发的记忆提取与更新流水线"""

    def __init__(self, config: Optional[AppConfig] = None):
        self.config = config or AppConfig()

        # 初始化组件
        self.llm = LLMClient(self.config.llm.to_dict())
        self.vector_store = ChromaVectorStore(self.config.chroma, self.config.embedding)
        self.kv_store = SQLiteKVStore(self.config.sqlite.db_path)
        self.memory_manager = MemoryManager(
            self.config, self.llm, self.vector_store, self.kv_store
        )

    def run(self, input_data: PipelineInput) -> PipelineOutput:
        lang = input_data.language
        logger.info(
            "Pipeline started: user=%s, conv=%s, lang=%s",
            input_data.user_id, input_data.conversation_id, lang,
        )

        output = PipelineOutput(
            is_clarification=False,
            user_id=input_data.user_id,
            conversation_id=input_data.conversation_id,
            chat_id=input_data.chat_id,
        )

        # ── Step 1: 澄清检测 ──
        history_str = self._format_history(input_data.history_context, lang)
        clarification = self._detect_clarification(
            history_str, input_data.current_question, input_data.current_answer, lang,
        )
        output.is_clarification = clarification.is_clarification
        output.clarification_confidence = clarification.confidence
        output.clarification_reasoning = clarification.reasoning

        if not clarification.is_clarification:
            logger.info("Not a clarification (%.2f): %s",
                        clarification.confidence, clarification.reasoning)
            return output

        if clarification.confidence < self.config.pipeline.clarification_confidence_threshold:
            logger.info("Confidence too low: %.2f", clarification.confidence)
            output.is_clarification = False
            return output

        logger.info("Clarification detected (%.2f)", clarification.confidence)

        # ── Step 2: 记忆提取 ──
        extracted = self._extract_memories(
            history_str, input_data.current_question, input_data.current_answer, lang,
        )
        output.extracted_memories = extracted

        if not extracted:
            logger.info("No memories extracted.")
            return output

        logger.info("Extracted %d memories.", len(extracted))

        # ── Step 3: 记忆更新 (双库写入) ──
        operations = self.memory_manager.process_memories(
            extracted_memories=extracted,
            user_id=input_data.user_id,
            agent_id=input_data.agent_id,
            conversation_id=input_data.conversation_id,
            chat_id=input_data.chat_id,
            lang=lang,
        )
        output.operations = operations
        logger.info("Operations completed: %d", len(operations))

        return output

    # ══════════════════════════════════════════════════════════════════════════

    def _detect_clarification(
        self, history: str, question: str, answer: str, lang: str,
    ) -> ClarificationResult:
        sys_prompt = get_clarification_system_prompt(lang)
        usr_prompt = build_clarification_user_prompt(history, question, answer, lang)
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": usr_prompt},
        ]
        try:
            result = self.llm.call_for_json(messages)
            if isinstance(result, list):
                result = result[0] if result else {}
            return ClarificationResult(
                is_clarification=result.get("is_clarification", False),
                confidence=result.get("confidence", 0.0),
                reasoning=result.get("reasoning", ""),
            )
        except Exception as e:
            logger.error("Clarification detection failed: %s", e)
            return ClarificationResult(is_clarification=False, confidence=0.0,
                                       reasoning=f"Failed: {e}")

    def _extract_memories(
        self, history: str, question: str, answer: str, lang: str,
    ) -> list[ExtractedMemory]:
        sys_prompt = get_extraction_system_prompt(lang)
        usr_prompt = build_extraction_user_prompt(history, question, answer, lang)
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": usr_prompt},
        ]
        try:
            result = self.llm.call_for_json(messages)
            if not isinstance(result, list):
                result = result.get("memories", []) if isinstance(result, dict) else []

            memories = []
            for item in result:
                try:
                    # 解析 kv_data
                    kv_raw = item.get("kv_data")
                    kv = None
                    if kv_raw and isinstance(kv_raw, dict) and "key" in kv_raw:
                        kv = KVData(key=kv_raw["key"], value=kv_raw.get("value"))

                    mem = ExtractedMemory(
                        memory=item["memory"],
                        category=MemoryCategory(item["category"]),
                        sub_category=item["sub_category"],
                        confidence=item.get("confidence", 0.9),
                        kv_data=kv,
                    )
                    if mem.confidence >= 0.6:
                        memories.append(mem)
                except (KeyError, ValueError) as e:
                    logger.warning("Skipping invalid memory: %s — %s", item, e)
            return memories

        except Exception as e:
            logger.error("Memory extraction failed: %s", e)
            return []

    @staticmethod
    def _format_history(messages: list[Message], lang: str = "en") -> str:
        if not messages:
            return "(no prior history)" if lang == "en" else "（无历史对话）"
        labels = {
            "en": {"user": "User", "assistant": "Assistant", "system": "System"},
            "zh": {"user": "用户", "assistant": "助手", "system": "系统"},
        }
        lm = labels.get(lang, labels["en"])
        return "\n".join(
            f"{lm.get(m.role.value, m.role.value)}: {m.content}" for m in messages
        )
