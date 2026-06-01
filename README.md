# Clarify-Memory：澄清触发的记忆提取与更新系统

基于 [mem0](https://github.com/mem0ai/mem0) 架构，专用于 **助手追问 → 用户澄清** 场景的记忆提取、结构化与持久化更新。

## 核心特性

- **双语 Prompt**：中英文完整 prompt 通过 `language` 参数切换
- **双库存储**：ChromaDB（向量语义搜索） + SQLite（KV 精确查询）
- **结构化 KV**：region_mapping / kpi_threshold / time_mapping 等同时存储自然语言 + 结构化 KV
- **本地 Embedding**：sentence-transformers（`paraphrase-multilingual-MiniLM-L12-v2`），pip 安装即用
- **兼容 vLLM**：沿用项目已有的 LLMClient（兼容 OpenAI chat/completions 接口）

---

## 完整流程详解

```
输入 → Step1 澄清检测 → Step2 记忆提取(含KV) → Step3 记忆更新(mem0) → 双库写入
```

### 输入参数

```python
{
  "user_id": "user_001",
  "agent_id": "telecom_agent",
  "conversation_id": "conv_001",
  "chat_id": "chat_005",
  "language": "zh",                              # ← 决定使用中文/英文 prompt
  "history_context": [
    {"role": "user", "content": "帮我看看东区告警"},
    {"role": "assistant", "content": "请问东区具体包含哪些城市？"}
  ],
  "current_question": "请问东区具体包含哪些城市？",  # ← 助手追问
  "current_answer": "东区包括上海、杭州、南京"       # ← 用户回答（可能是澄清，也可能不是）
}
```

### Step 1: 澄清检测

```
输入: history_context + current_question + current_answer
  ↓
LLMClient.call_for_json(clarification_prompt)
  ↓
输出: {is_clarification: true, confidence: 0.95, reasoning: "..."}
```

**判断逻辑**：
- `is_clarification = false` → 直接返回，不进入后续步骤
- `is_clarification = true` 但 `confidence < 0.6` → 也返回，不提取
- `is_clarification = true` 且 `confidence >= 0.6` → 进入 Step 2

**非澄清的例子**：换话题 / 说"不知道" / 模糊回答（"就是上午啊"）

### Step 2: 记忆提取（含 KV 结构化）

```
输入: history_context + current_question + current_answer
  ↓
LLMClient.call_for_json(extraction_prompt)
  ↓
输出: ExtractedMemory[] — 每条包含 memory (NL) + kv_data (结构化, 可选)
```

**提取示例**（用户说"东区包括上海、杭州、南京，接通率低于98%算异常"）：

```json
[
  {
    "memory": "用户定义的东区包含上海、杭州、南京",
    "category": "user_preference",
    "sub_category": "region_mapping",
    "confidence": 0.95,
    "kv_data": {"key": "东区", "value": ["上海", "杭州", "南京"]}
  },
  {
    "memory": "东区包含上海、杭州、南京",
    "category": "semantic_knowledge",
    "sub_category": "region_mapping",
    "confidence": 0.95,
    "kv_data": {"key": "东区", "value": ["上海", "杭州", "南京"]}
  },
  {
    "memory": "用户设定接通率异常阈值为低于98%",
    "category": "user_preference",
    "sub_category": "kpi_threshold",
    "confidence": 0.95,
    "kv_data": {"key": "接通率", "value": {"direction": ">=", "threshold": 98, "unit": "%"}}
  },
  {
    "memory": "接通率异常阈值为低于98%",
    "category": "semantic_knowledge",
    "sub_category": "standard_threshold",
    "confidence": 0.90,
    "kv_data": {"key": "接通率", "value": {"direction": ">=", "threshold": 98, "unit": "%"}}
  }
]
```

**KV 输出规则**：
| 子类别 | 有 KV | key 示例 | value 示例 |
|--------|-------|---------|-----------|
| region_mapping | ✅ | "东区" | ["上海","杭州","南京"] |
| kpi_threshold | ✅ | "接通率" | {"direction":">=","threshold":98,"unit":"%"} |
| time_mapping | ✅ | "上午" | {"start":"08:00","end":"12:00"} |
| business_rule | ✅ | "突增检测" | {"conditions":"环比≥30%且增量≥500"} |
| comparison_definition | ✅ | "环比" | {"method":"与昨日同时段对比"} |
| responsibility | ❌ | — | 仅自然语言 |
| output_style | ❌ | — | 仅自然语言 |

### Step 3: 记忆更新（mem0 风格 + 双库写入）

对 **每条** 提取的记忆，执行以下三步：

```
  ┌─────────────────────────────────────────────────────────────┐
  │ 3a. Search — ChromaDB 向量相似度搜索                         │
  │     query = memory text                                     │
  │     filters = {user_id, category}                           │
  │     threshold ≤ 0.35 → 视为相似                              │
  │     threshold ≤ 0.10 → 视为重复（快速 NONE，跳过 LLM）        │
  └──────────────────────────┬──────────────────────────────────┘
                             ↓
  ┌─────────────────────────────────────────────────────────────┐
  │ 3b. Decide — LLM 决策操作类型                                │
  │     输入: 新记忆 + 已有相似记忆列表                            │
  │     输出: ADD / UPDATE / DELETE / NONE                      │
  │                                                             │
  │     快速路径:                                                │
  │       无相似记忆 → 直接 ADD（不调 LLM）                       │
  │       distance ≤ 0.10 → 直接 NONE（不调 LLM）               │
  │     一般路径:                                                │
  │       LLM 判断是新增、更新、删除还是重复                       │
  │       UPDATE 时 LLM 输出合并后的 memory_text                  │
  └──────────────────────────┬──────────────────────────────────┘
                             ↓
  ┌─────────────────────────────────────────────────────────────┐
  │ 3c. Execute — 双库同步写入                                   │
  │                                                             │
  │     ChromaDB:                                               │
  │       ADD    → collection.add(id, text, metadata)           │
  │       UPDATE → collection.update(id, text, metadata)        │
  │       DELETE → collection.delete(id)                        │
  │                                                             │
  │     SQLite:                                                 │
  │       ADD    → INSERT (id, text, kv_key, kv_value, ...)     │
  │       UPDATE → UPDATE (text, kv_key, kv_value, ...)         │
  │       DELETE → DELETE WHERE id=...                          │
  │                                                             │
  │     两库通过相同的 memory_id (UUID) 关联                      │
  └─────────────────────────────────────────────────────────────┘
```

### 输出

```json
{
  "is_clarification": true,
  "clarification_confidence": 0.95,
  "clarification_reasoning": "用户明确回答了助手关于东区的追问",
  "extracted_memories": [ ... ],
  "operations": [
    {
      "action": "ADD",
      "memory_id": "uuid-xxx",
      "memory_text": "用户定义的东区包含上海、杭州、南京",
      "kv_data": {"key": "东区", "value": ["上海","杭州","南京"]},
      "reason": "No similar memories found."
    }
  ]
}
```

---

## 文件结构

```
clarify-memory/
├── main.py                         # 入口
├── config.py                       # 配置: LLM / Embedding / ChromaDB / SQLite / 阈值
├── requirements.txt
│
├── src/
│   ├── llm_client.py               # LLM 调用（兼容 vLLM / OpenAI 接口）
│   ├── embedding.py                # sentence-transformers 本地 embedding
│   ├── models.py                   # 数据模型（含 KVData）
│   ├── pipeline.py                 # 流水线: 检测→提取→更新
│   │
│   ├── prompts/
│   │   ├── clarification.py        # 澄清检测 prompt（中英文）
│   │   ├── extraction.py           # 记忆提取 prompt（中英文，含 KV 输出规范）
│   │   └── update.py               # 记忆更新 prompt（中英文）
│   │
│   └── memory/
│       ├── vector_store.py          # ChromaDB 向量存储
│       ├── kv_store.py              # SQLite KV 存储
│       └── manager.py              # 记忆管理器: search→decide→execute（双库写入）
│
├── tests/
│   ├── test_pipeline.py            # 单元测试（23项）
│   └── test_integration.py         # 集成测试（连接真实 LLM）
│
└── data/
    ├── demo_scenarios.json         # 10 个演示场景（7中文+3英文）
    ├── verify_zh.json / verify_en.json
    ├── chromadb/                    # ChromaDB 持久化（自动创建）
    └── memories_kv.db              # SQLite 数据库（自动创建）
```

## 双库架构

```
                    ┌──────────────────────────────────────┐
                    │          memory_id (UUID)             │
                    │          一对一关联                    │
          ┌─────────┴──────────┐          ┌────────────────┴───────────┐
          │     ChromaDB       │          │         SQLite             │
          │                    │          │                            │
          │  向量索引 + 文本    │          │  结构化 KV 数据             │
          │  用于: 语义搜索     │          │  用于: 精确查询             │
          │                    │          │                            │
          │  id                │          │  id (FK → ChromaDB)       │
          │  document (NL)     │          │  memory_text (NL)         │
          │  embedding (384d)  │          │  kv_key   ("东区")         │
          │  metadata (flat)   │          │  kv_value (JSON)          │
          │    - category      │          │  category / sub_category  │
          │    - sub_category  │          │  user_id / agent_id       │
          │    - user_id       │          │  confidence               │
          │    - confidence    │          │  created_at / updated_at  │
          └────────────────────┘          └────────────────────────────┘
```

## 安装与运行

```bash
pip install -r requirements.txt

# 下载 embedding 模型（首次运行，约420MB）
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')"

# 单元测试（无需 LLM / 网络）
python -m pytest tests/test_pipeline.py -v

# 配置 LLM
export LLM_URL="http://localhost:8000/v1/chat/completions"
export LLM_MODEL="qwen3-32b"

# 运行
python main.py                                    # 演示
python main.py data/verify_zh.json                # 中文验证
python main.py data/verify_en.json                # 英文验证
python tests/test_integration.py --clean          # 全部10场景
python tests/test_integration.py --show-store     # 查看双库
```

## API 调用

```python
from main import run

# 中文
result = run(
    history_context=[...],
    current_question="请问东区包含哪些城市？",
    current_answer="东区包括上海、杭州、南京",
    user_id="user_001",
    language="zh",
)

# English
result = run(
    history_context=[...],
    current_question="Which cities does the West Region cover?",
    current_answer="Denver, Salt Lake City, and Phoenix",
    user_id="user_en_001",
    language="en",
)

# 精确查询 KV（直接访问 SQLite）
from src.memory.kv_store import SQLiteKVStore
kv = SQLiteKVStore("./data/memories_kv.db")
results = kv.find_by_kv_key("user_001", "region_mapping", "东区")
# → [{"kv_key": "东区", "kv_value": ["上海","杭州","南京"], ...}]
```
