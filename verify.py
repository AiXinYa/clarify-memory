#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify.py — 一键验证

python verify.py              # 全部
python verify.py --step 2     # 指定步骤
python verify.py --lang zh    # 仅中文 E2E
"""
import argparse, json, os, shutil, sys, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import AppConfig

P = "✅"; F = "❌"; W = "⚠️"; I = "📋"

def header(t): print(f"\n{'─'*60}\n  {t}\n{'─'*60}")
def check(l, c, d=""): s = P if c else F; print(f"  {s} {l}" + (f" — {d}" if d else "")); return c

def step1():
    header("Step 1: 环境检查")
    ok = True
    v = sys.version_info
    ok &= check("Python>=3.10", v.major==3 and v.minor>=10, f"{v.major}.{v.minor}")
    for p in ["chromadb", "pydantic", "requests"]:
        try: __import__(p); check(f"Package: {p}", True)
        except: check(f"Package: {p}", False); ok = False
    try:
        from sentence_transformers import SentenceTransformer
        check("sentence-transformers", True)
    except: check("sentence-transformers", False, "pip install sentence-transformers"); ok = False

    cfg = AppConfig()
    check("LLM URL", True, cfg.llm.url)
    check("LLM Model", True, cfg.llm.model_name)
    try:
        from src.llm_client import LLMClient
        llm = LLMClient(cfg.llm.to_dict())
        r = llm.call([{"role":"user","content":"Reply OK"}])
        check("LLM Connectivity", True, f"response: {r[:40]}")
    except Exception as e:
        check("LLM Connectivity", False, str(e)[:80])
        print(f"  {W}  export LLM_URL=... LLM_MODEL=...")
        ok = False
    return ok

def step2():
    header("Step 2: Prompt 双语检查")
    ok = True
    from src.prompts.clarification import get_clarification_system_prompt
    from src.prompts.extraction import get_extraction_system_prompt
    from src.prompts.update import get_update_system_prompt
    for n, g, ek, zk in [
        ("Clarification", get_clarification_system_prompt, "conversation analyst", "对话分析专家"),
        ("Extraction", get_extraction_system_prompt, "knowledge extraction", "知识提取专家"),
        ("Update", get_update_system_prompt, "memory management", "记忆管理代理"),
    ]:
        ok &= check(f"{n} EN", ek in g("en"))
        ok &= check(f"{n} ZH", zk in g("zh"))
    from src.prompts.extraction import get_extraction_system_prompt as ge
    ok &= check("Extraction prompt contains kv_data spec", "kv_data" in ge("en"))
    return ok

def step3():
    header("Step 3: 双库读写检查")
    ok = True
    cfg = AppConfig()
    cfg.chroma.persist_directory = "/tmp/verify_chroma"
    cfg.sqlite.db_path = "/tmp/verify_kv.db"
    shutil.rmtree("/tmp/verify_chroma", ignore_errors=True)
    if os.path.exists("/tmp/verify_kv.db"): os.remove("/tmp/verify_kv.db")
    try:
        from src.memory.vector_store import ChromaVectorStore
        from src.memory.kv_store import SQLiteKVStore
        vs = ChromaVectorStore(cfg.chroma, cfg.embedding)
        kv = SQLiteKVStore(cfg.sqlite.db_path)
        ok &= check("ChromaDB init", True, f"count={vs.count()}")
        ok &= check("SQLite init", True, f"count={kv.count()}")
        meta = {"user_id":"u1","category":"user_preference","sub_category":"region_mapping",
                "kv_key":"东区","kv_value":["上海","杭州"]}
        vs.add("v1","东区包含上海杭州", meta)
        kv.add("v1","东区包含上海杭州", meta)
        ok &= check("Dual add", vs.count()==1 and kv.count()==1)
        sr = vs.search("东区城市", top_k=3)
        ok &= check("Vector search", len(sr)>=1, f"{len(sr)} results")
        kr = kv.find_by_kv_key("u1","region_mapping","东区")
        ok &= check("KV lookup", len(kr)==1 and kr[0]["kv_value"]==["上海","杭州"])
        vs.delete("v1"); kv.delete("v1")
        ok &= check("Dual delete", vs.count()==0 and kv.count()==0)
    except Exception as e:
        check("Dual store", False, str(e)[:80]); ok = False
    finally:
        shutil.rmtree("/tmp/verify_chroma", ignore_errors=True)
        if os.path.exists("/tmp/verify_kv.db"): os.remove("/tmp/verify_kv.db")
    return ok

def _run_e2e(path, lang_label, cfg):
    header(f"Step: {lang_label} E2E Pipeline")
    with open(path,"r",encoding="utf-8") as f: data = json.load(f)
    print(f"\n  {I} Q: {data['current_question']}")
    print(f"  {I} A: {data['current_answer']}")
    try:
        from main import run
        r = run(history_context=data["history_context"],
                current_question=data["current_question"],
                current_answer=data["current_answer"],
                user_id=data["user_id"], agent_id=data.get("agent_id","default_agent"),
                conversation_id=data.get("conversation_id",""),
                chat_id=data.get("chat_id",""),
                language=data["language"], config=cfg)
        ok = True
        ok &= check("澄清检测", r["is_clarification"] and r["clarification_confidence"]>=0.6,
                     f"conf={r['clarification_confidence']:.2f}")
        mems = r["extracted_memories"]
        ok &= check("记忆提取", len(mems)>=2, f"{len(mems)} 条")
        for i,m in enumerate(mems,1):
            kv_s = f" KV:{m['kv_data']}" if m.get("kv_data") else ""
            print(f"    [{i}] ({m['category']}/{m['sub_category']}) {m['memory']}{kv_s}")
        ops = r["operations"]
        ok &= check("操作执行", len(ops)>=1, f"{len(ops)} ops")
        for o in ops:
            print(f"    {o['action']}: {o['memory_text'][:60]}")
        print(f"\n  {I} Full JSON:\n{json.dumps(r,ensure_ascii=False,indent=2)}")
        return ok
    except Exception as e:
        check("E2E", False, str(e)[:100]); traceback.print_exc(); return False

def step4():
    cfg = AppConfig()
    cfg.chroma.persist_directory = "/tmp/verify_e2e_zh_chroma"
    cfg.sqlite.db_path = "/tmp/verify_e2e_zh.db"
    shutil.rmtree(cfg.chroma.persist_directory, ignore_errors=True)
    if os.path.exists(cfg.sqlite.db_path): os.remove(cfg.sqlite.db_path)
    try: return _run_e2e("data/verify_zh.json", "中文", cfg)
    finally:
        shutil.rmtree(cfg.chroma.persist_directory, ignore_errors=True)
        if os.path.exists(cfg.sqlite.db_path): os.remove(cfg.sqlite.db_path)

def step5():
    cfg = AppConfig()
    cfg.chroma.persist_directory = "/tmp/verify_e2e_en_chroma"
    cfg.sqlite.db_path = "/tmp/verify_e2e_en.db"
    shutil.rmtree(cfg.chroma.persist_directory, ignore_errors=True)
    if os.path.exists(cfg.sqlite.db_path): os.remove(cfg.sqlite.db_path)
    try: return _run_e2e("data/verify_en.json", "English", cfg)
    finally:
        shutil.rmtree(cfg.chroma.persist_directory, ignore_errors=True)
        if os.path.exists(cfg.sqlite.db_path): os.remove(cfg.sqlite.db_path)

STEPS = {1:("环境检查",step1), 2:("Prompt双语",step2), 3:("双库读写",step3),
         4:("中文E2E",step4), 5:("英文E2E",step5)}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--step","-s",type=int)
    p.add_argument("--lang",choices=["zh","en"])
    args = p.parse_args()
    print("="*60+"\n  Clarify-Memory 功能验证\n"+"="*60)
    results = {}
    if args.step:
        if args.step in STEPS: results[args.step] = STEPS[args.step][1]()
    else:
        todo = list(STEPS.keys())
        if args.lang=="zh": todo=[1,2,3,4]
        elif args.lang=="en": todo=[1,2,3,5]
        for s in todo:
            try: results[s] = STEPS[s][1]()
            except Exception as e: results[s]=False; print(f"  {F} crashed: {e}")
    header("验证汇总")
    ok = True
    for s,r in results.items():
        print(f"  {P if r else F} Step {s}: {STEPS[s][0]}"); ok &= r
    print(f"\n  {'🎉 全部通过！' if ok else f'{W} 部分未通过'}")
    sys.exit(0 if ok else 1)

if __name__=="__main__": main()
