# -*- coding: utf-8 -*-
"""
tests/test_integration.py — 集成测试（需连接 LLM）

python tests/test_integration.py --clean           # 全部场景
python tests/test_integration.py -s 1              # 指定场景
python tests/test_integration.py --show-store      # 显示双库内容
"""
import argparse
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import AppConfig
from main import run


def load_scenarios(path="data/demo_scenarios.json"):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def run_scenario(scenario, index):
    print(f"\n{'='*60}")
    print(f"场景 {index}: {scenario['name']}  [lang={scenario.get('language','en')}]")
    print(f"{'='*60}")
    print(f"  Q: {scenario['current_question']}")
    print(f"  A: {scenario['current_answer']}")

    result = run(
        history_context=scenario.get("history_context", []),
        current_question=scenario["current_question"],
        current_answer=scenario["current_answer"],
        user_id=scenario["user_id"],
        agent_id=scenario.get("agent_id", "default_agent"),
        conversation_id=scenario.get("conversation_id", ""),
        chat_id=scenario.get("chat_id", ""),
        language=scenario.get("language", "en"),
    )

    conf = result["clarification_confidence"]
    print(f"\n  是否澄清: {result['is_clarification']} (conf={conf:.2f})")
    print(f"  理由: {result['clarification_reasoning']}")

    for i, m in enumerate(result.get("extracted_memories", []), 1):
        kv_str = ""
        if m.get("kv_data"):
            kv_str = f" | KV: {m['kv_data']['key']}={m['kv_data']['value']}"
        print(f"  记忆[{i}] ({m['category']}/{m['sub_category']}) {m['memory']}{kv_str}")

    for op in result.get("operations", []):
        old = f"  旧:{op['old_memory_text'][:40]}" if op.get("old_memory_text") else ""
        kv_str = f"  KV:{op['kv_data']}" if op.get("kv_data") else ""
        print(f"  操作: {op['action']} → {op['memory_text'][:60]}{old}{kv_str}")

    return result


def show_store():
    from src.memory.vector_store import ChromaVectorStore
    from src.memory.kv_store import SQLiteKVStore
    cfg = AppConfig()
    vs = ChromaVectorStore(cfg.chroma, cfg.embedding)
    kv = SQLiteKVStore(cfg.sqlite.db_path)

    print(f"\n{'='*60}")
    print(f"ChromaDB: {vs.count()} 条 | SQLite: {kv.count()} 条")
    print(f"{'='*60}")

    for m in kv.list_all():
        kv_info = f"  KV: {m.get('kv_key')}={m.get('kv_value')}" if m.get("kv_key") else ""
        print(f"\n  [{m['id'][:8]}] {m['memory_text']}")
        print(f"    {m['category']}/{m['sub_category']} | user={m['user_id']}{kv_info}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", "-s", type=int)
    parser.add_argument("--show-store", action="store_true")
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()

    if args.clean:
        cfg = AppConfig()
        shutil.rmtree(cfg.chroma.persist_directory, ignore_errors=True)
        if os.path.exists(cfg.sqlite.db_path):
            os.remove(cfg.sqlite.db_path)
        print("✓ 数据库已清空")

    scenarios = load_scenarios()
    if args.scenario:
        idx = args.scenario - 1
        if 0 <= idx < len(scenarios):
            run_scenario(scenarios[idx], args.scenario)
        else:
            print(f"范围: 1-{len(scenarios)}")
    else:
        for i, s in enumerate(scenarios, 1):
            run_scenario(s, i)

    if args.show_store:
        show_store()


if __name__ == "__main__":
    main()
