# -*- coding: utf-8 -*-
"""
tests/test_pipeline.py — 单元测试（无需 LLM / 网络）
"""
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models import (
    ExtractedMemory, KVData, MemoryAction, MemoryCategory,
    MemoryOperation, Message, MessageRole, PipelineInput, KV_CAPABLE_SUBCATEGORIES,
)


# ── Models ──

class TestModels(unittest.TestCase):

    def test_pipeline_input_with_language(self):
        inp = PipelineInput(
            user_id="u1", current_question="Q?", current_answer="A.",
            language="zh",
        )
        self.assertEqual(inp.language, "zh")
        self.assertEqual(inp.agent_id, "default_agent")

    def test_extracted_memory_with_kv(self):
        mem = ExtractedMemory(
            memory="用户定义东区包含上海杭州南京",
            category=MemoryCategory.USER_PREFERENCE,
            sub_category="region_mapping",
            confidence=0.95,
            kv_data=KVData(key="东区", value=["上海", "杭州", "南京"]),
        )
        self.assertTrue(mem.is_kv_capable)
        self.assertEqual(mem.kv_data.key, "东区")
        self.assertIsInstance(mem.kv_data.value, list)

    def test_extracted_memory_without_kv(self):
        mem = ExtractedMemory(
            memory="用户负责5G核心网告警监控",
            category=MemoryCategory.USER_PREFERENCE,
            sub_category="responsibility",
        )
        self.assertFalse(mem.is_kv_capable)
        self.assertIsNone(mem.kv_data)

    def test_kv_capable_subcategories(self):
        self.assertIn("region_mapping", KV_CAPABLE_SUBCATEGORIES)
        self.assertIn("kpi_threshold", KV_CAPABLE_SUBCATEGORIES)
        self.assertNotIn("responsibility", KV_CAPABLE_SUBCATEGORIES)


# ── Prompts (bilingual) ──

class TestClarificationPrompt(unittest.TestCase):

    def test_en(self):
        from src.prompts.clarification import get_clarification_system_prompt, build_clarification_user_prompt
        sys_p = get_clarification_system_prompt("en")
        self.assertIn("conversation analyst", sys_p)
        usr_p = build_clarification_user_prompt("ctx", "Q?", "A.", lang="en")
        self.assertIn("Follow-up Question", usr_p)

    def test_zh(self):
        from src.prompts.clarification import get_clarification_system_prompt, build_clarification_user_prompt
        sys_p = get_clarification_system_prompt("zh")
        self.assertIn("对话分析专家", sys_p)
        usr_p = build_clarification_user_prompt("ctx", "Q?", "A.", lang="zh")
        self.assertIn("助手的追问", usr_p)


class TestExtractionPrompt(unittest.TestCase):

    def test_en_contains_kv_spec(self):
        from src.prompts.extraction import get_extraction_system_prompt
        sys_p = get_extraction_system_prompt("en")
        self.assertIn("kv_data", sys_p)
        self.assertIn("region_mapping", sys_p)

    def test_zh_contains_kv_spec(self):
        from src.prompts.extraction import get_extraction_system_prompt
        sys_p = get_extraction_system_prompt("zh")
        self.assertIn("kv_data", sys_p)
        self.assertIn("region_mapping", sys_p)


class TestUpdatePrompt(unittest.TestCase):

    def test_no_existing_en(self):
        from src.prompts.update import build_update_user_prompt
        p = build_update_user_prompt("new mem", [], lang="en")
        self.assertIn("none found", p)

    def test_no_existing_zh(self):
        from src.prompts.update import build_update_user_prompt
        p = build_update_user_prompt("新记忆", [], lang="zh")
        self.assertIn("未找到", p)

    def test_with_existing(self):
        from src.prompts.update import build_update_user_prompt
        existing = [{"id": "m1", "memory": "old", "category": "c", "sub_category": "s"}]
        p = build_update_user_prompt("new", existing, lang="en")
        self.assertIn("m1", p)

    def test_fallback(self):
        from src.prompts.update import get_update_system_prompt
        p = get_update_system_prompt("fr")
        self.assertIn("memory management", p)


# ── LLM Client JSON parsing ──

class TestLLMJsonParsing(unittest.TestCase):

    def test_clean_json(self):
        from src.llm_client import LLMClient
        self.assertEqual(LLMClient._parse_json('{"a":1}'), {"a": 1})

    def test_codeblock(self):
        from src.llm_client import LLMClient
        self.assertEqual(LLMClient._parse_json('```json\n{"a":1}\n```'), {"a": 1})

    def test_preamble(self):
        from src.llm_client import LLMClient
        self.assertEqual(LLMClient._parse_json('Result:\n{"a":1}\nDone'), {"a": 1})

    def test_array(self):
        from src.llm_client import LLMClient
        r = LLMClient._parse_json('[{"a":1}]')
        self.assertEqual(len(r), 1)

    def test_invalid(self):
        from src.llm_client import LLMClient
        self.assertIsNone(LLMClient._parse_json("not json"))

    def test_fix_trailing_comma(self):
        from src.llm_client import LLMClient
        r = LLMClient._parse_json('{"a":1, "b":2, }')
        self.assertEqual(r, {"a": 1, "b": 2})

    def test_fix_python_bool(self):
        from src.llm_client import LLMClient
        r = LLMClient._parse_json('{"ok": True, "val": None}')
        self.assertEqual(r, {"ok": True, "val": None})


# ── SQLite KV Store ──

class TestSQLiteKVStore(unittest.TestCase):

    def setUp(self):
        self.db_path = "/tmp/test_kv_store.db"
        if os.path.exists(self.db_path):
            os.remove(self.db_path)
        from src.memory.kv_store import SQLiteKVStore
        self.store = SQLiteKVStore(self.db_path)

    def tearDown(self):
        self.store.close()
        if os.path.exists(self.db_path):
            os.remove(self.db_path)

    def test_add_and_get(self):
        self.store.add("t1", "东区包含上海杭州南京", {
            "user_id": "u1", "category": "user_preference",
            "sub_category": "region_mapping",
            "kv_key": "东区", "kv_value": ["上海", "杭州", "南京"],
        })
        self.assertEqual(self.store.count(), 1)
        r = self.store.get("t1")
        self.assertEqual(r["kv_key"], "东区")
        self.assertEqual(r["kv_value"], ["上海", "杭州", "南京"])

    def test_update(self):
        self.store.add("t1", "old", {
            "user_id": "u1", "category": "c", "sub_category": "s",
            "kv_key": "k1", "kv_value": "v1",
        })
        self.store.update("t1", "new", {
            "category": "c", "sub_category": "s",
            "kv_key": "k1", "kv_value": "v2",
        })
        r = self.store.get("t1")
        self.assertEqual(r["memory_text"], "new")
        self.assertEqual(r["kv_value"], "v2")

    def test_delete(self):
        self.store.add("t1", "x", {
            "user_id": "u1", "category": "c", "sub_category": "s",
        })
        self.store.delete("t1")
        self.assertEqual(self.store.count(), 0)

    def test_find_by_kv_key(self):
        self.store.add("t1", "m1", {
            "user_id": "u1", "category": "user_preference",
            "sub_category": "region_mapping", "kv_key": "东区",
            "kv_value": ["上海"],
        })
        self.store.add("t2", "m2", {
            "user_id": "u1", "category": "user_preference",
            "sub_category": "region_mapping", "kv_key": "西区",
            "kv_value": ["成都"],
        })
        results = self.store.find_by_kv_key("u1", "region_mapping", "东区")
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["id"], "t1")


if __name__ == "__main__":
    unittest.main(verbosity=2)
