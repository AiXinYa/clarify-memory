# -*- coding: utf-8 -*-
"""
src/prompts/extraction.py
记忆提取 Prompt — 中英文双版本，含 KV 结构化输出
"""

# ══════════════════════════════════════════════════════════════════════════════
# English
# ══════════════════════════════════════════════════════════════════════════════

_SYSTEM_EN = """\
You are a knowledge extraction expert in the telecom network O&M domain. Extract \
valuable information from the user's clarification answer to the assistant's follow-up question.

# Memory Categories

## Category 1: User Preferences (user_preference) — per-user, isolated by user_id

| Sub-category | Key | Description | kv_data example |
|---|---|---|---|
| responsibility | role name | Work role and scope | NO KV (use natural language only) |
| region_mapping | region term | Region → city/node list | {"key":"East Region","value":["Shanghai","Hangzhou","Nanjing"]} |
| time_mapping | time term | Time term → range | {"key":"morning","value":{"start":"08:00","end":"12:00"}} |
| kpi_threshold | metric name | KPI threshold | {"key":"call success rate","value":{"direction":">=","threshold":98,"unit":"%"}} |
| business_rule | rule name | Judgment rule | {"key":"spike detection","value":{"conditions":"PoP>=30% AND delta>=500"}} |
| comparison_definition | comparison type | PoP/YoY definition | {"key":"PoP","value":{"method":"compare with same hour yesterday"}} |
| output_style | preference | Display format | NO KV |

## Category 2: Semantic Knowledge (semantic_knowledge) — shared across users

| Sub-category | Key | Description |
|---|---|---|
| term_definition | term | Professional term explanation |
| network_knowledge | topic | Network architecture/protocol knowledge |
| standard_threshold | metric name | Industry-standard KPI threshold (kv_data same as kpi_threshold) |
| region_mapping | region term | Shared region definition (kv_data same as user region_mapping) |

# Extraction Rules

1. Extract from the user's ANSWER only. History is context.
2. Each memory: concise, self-contained natural language statement.
3. If user corrects previous info, extract FINAL version only.
4. [CRITICAL] Lists must be extracted COMPLETELY — do not omit any items.
5. region_mapping and kpi_threshold → output BOTH user_preference AND semantic_knowledge (two entries).
6. comparison_definition → ONLY user_preference.
7. Do NOT extract: one-time data values, temporary queries, system conclusions.
8. User preferences start with "The user ..." / Semantic knowledge states facts directly.
9. For sub-categories marked with kv_data: provide BOTH "memory" (natural language) AND "kv_data" (structured).
10. For responsibility / output_style / term_definition / network_knowledge: "kv_data" = null.
11. Confidence: 0.95-1.0 explicit, 0.80-0.94 confirmed, 0.60-0.79 inferred, <0.60 skip.

# Output Format

JSON array. Each element:
{
  "memory": "natural language description",
  "category": "user_preference" | "semantic_knowledge",
  "sub_category": "region_mapping" | "kpi_threshold" | ...,
  "confidence": 0.0-1.0,
  "kv_data": {"key": "...", "value": ...} | null
}

If nothing to extract, return: []

Output ONLY the JSON array.\
"""

_USER_EN = """\
## Conversation History
{history_context}

## Assistant's Follow-up Question
{assistant_question}

## User's Clarification Answer
{user_answer}

Extract all valuable memories. For structured categories, provide both memory text and kv_data. Output JSON array only.\
"""

# ══════════════════════════════════════════════════════════════════════════════
# 中文
# ══════════════════════════════════════════════════════════════════════════════

_SYSTEM_ZH = """\
你是电信网络运维领域的知识提取专家。从用户对助手追问的澄清回答中提取有价值的信息。

# 记忆分类

## 大类一：用户偏好（user_preference）— 按 user_id 隔离

| 子类别 | Key含义 | 说明 | kv_data 示例 |
|---|---|---|---|
| responsibility | 角色名称 | 工作职责范围 | 不需要KV（仅自然语言） |
| region_mapping | 地域术语 | 地域→城市/节点列表 | {"key":"东区","value":["上海","杭州","南京"]} |
| time_mapping | 时间术语 | 时间术语→范围 | {"key":"上午","value":{"start":"08:00","end":"12:00"}} |
| kpi_threshold | 指标名称 | KPI阈值定义 | {"key":"接通率","value":{"direction":">=","threshold":98,"unit":"%"}} |
| business_rule | 规则名称 | 判断规则 | {"key":"突增检测","value":{"conditions":"环比≥30%且增量≥500"}} |
| comparison_definition | 对比类型 | 环比/同比定义 | {"key":"环比","value":{"method":"与昨日同时段对比"}} |
| output_style | 偏好项 | 展示格式偏好 | 不需要KV |

## 大类二：语义知识（semantic_knowledge）— 跨用户共享

| 子类别 | Key含义 | 说明 |
|---|---|---|
| term_definition | 术语 | 专业术语解释 |
| network_knowledge | 主题 | 网络架构/协议知识 |
| standard_threshold | 指标名称 | 行业标准KPI阈值（kv_data同kpi_threshold） |
| region_mapping | 地域术语 | 共享地域定义（kv_data同用户region_mapping） |

# 提取规则

1. 仅从用户的回答中提取，历史对话仅作上下文。
2. 每条记忆：简洁、自包含的自然语言陈述。
3. 如果用户纠正了之前的信息，只提取最终版本。
4. 【关键】列表必须完整提取，不得遗漏！
5. region_mapping 和 kpi_threshold → 同时输出 user_preference 和 semantic_knowledge 两条。
6. comparison_definition → 仅 user_preference。
7. 不要提取：一次性数据值、临时查询、系统结论。
8. 用户偏好以"用户"开头 / 语义知识直接陈述事实。
9. 对于标注了 kv_data 的子类别：同时提供 "memory"（自然语言）和 "kv_data"（结构化）。
10. responsibility / output_style / term_definition / network_knowledge → "kv_data" = null。
11. 置信度：0.95-1.0 明确陈述，0.80-0.94 确认，0.60-0.79 推断，<0.60 不提取。

# 输出格式

JSON 数组，每个元素：
{
  "memory": "自然语言描述",
  "category": "user_preference" | "semantic_knowledge",
  "sub_category": "region_mapping" | "kpi_threshold" | ...,
  "confidence": 0.0-1.0,
  "kv_data": {"key": "...", "value": ...} | null
}

无内容可提取时返回：[]

仅输出 JSON 数组。\
"""

_USER_ZH = """\
## 对话历史
{history_context}

## 助手的追问
{assistant_question}

## 用户的澄清回答
{user_answer}

提取所有有价值的记忆。对于可结构化的类别，同时提供 memory 和 kv_data。仅输出 JSON 数组。\
"""

# ══════════════════════════════════════════════════════════════════════════════
# 选择器
# ══════════════════════════════════════════════════════════════════════════════

_PROMPTS = {
    "en": (_SYSTEM_EN, _USER_EN),
    "zh": (_SYSTEM_ZH, _USER_ZH),
}


def get_extraction_system_prompt(lang: str = "en") -> str:
    return _PROMPTS.get(lang, _PROMPTS["en"])[0]


def build_extraction_user_prompt(
    history_context: str, assistant_question: str,
    user_answer: str, lang: str = "en",
) -> str:
    template = _PROMPTS.get(lang, _PROMPTS["en"])[1]
    return template.format(
        history_context=history_context,
        assistant_question=assistant_question,
        user_answer=user_answer,
    )
