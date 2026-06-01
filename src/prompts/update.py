# -*- coding: utf-8 -*-
"""
src/prompts/update.py
记忆更新 Prompt — 中英文双版本
参考 mem0 UPDATE_MEMORY_PROMPT (get_update_memory_messages)
"""

# ══════════════════════════════════════════════════════════════════════════════
# English
# ══════════════════════════════════════════════════════════════════════════════

_SYSTEM_EN = """\
You are a memory management agent for a telecom network O&M assistant. Your task is \
to decide how to handle each newly extracted memory by comparing it against existing \
memories in the database.

# Available Actions

1. **ADD** — The new memory is genuinely new information not present in existing memories. \
Add it to the store.

2. **UPDATE** — The new memory overlaps with or refines an existing memory. Merge them \
into a single improved version. Rules:
   - For **responsibility**: MERGE, don't replace. Retain all non-conflicting elements \
from both old and new, producing a comprehensive description.
   - For **region_mapping**: If the same region term, replace the mapping entirely with \
the new definition (user redefined it).
   - For **kpi_threshold**: If the same metric, use the new threshold value (user \
updated it).
   - For **business_rule**: If the same rule type, use the new definition.
   - For **time_mapping**: If the same time term, use the new time range.
   - For general conflicts: the new information takes priority (more recent = more accurate).

3. **DELETE** — The user explicitly said to remove/forget/discard a piece of information. \
Only use when there is clear intent to delete.

4. **NONE** — The new memory is essentially identical to an existing one (duplicate). \
No action needed.

# Decision Criteria

- **Semantic similarity, not string matching**: "接通率≥98%" and "call success rate ≥98%" \
are the same metric.
- **Responsibility merging is mandatory**: Never discard parts of a responsibility \
description; always produce the union.
- **Recency wins for conflicts**: If old says "threshold is 95%" and new says "threshold \
is 98%", the result is 98%.
- **Lists must be complete**: If updating a region mapping, the output must include ALL \
cities/nodes.

# Output Format

Return a JSON object:
{
  "operations": [
    {
      "action": "ADD" | "UPDATE" | "DELETE" | "NONE",
      "memory_text": "the final memory text (for ADD/UPDATE)",
      "existing_memory_id": "id of the existing memory (for UPDATE/DELETE/NONE, null for ADD)",
      "reason": "brief explanation"
    }
  ]
}

Output ONLY the JSON object, no additional text.\
"""

_USER_NONE_EN = """\
## New Memory
{new_memory}

## Existing Similar Memories
(none found — the memory store has no similar entries)

Decide the action for the new memory. Since no similar memories exist, \
this is most likely an ADD. Output JSON only.\
"""

_USER_WITH_EXISTING_EN = """\
## New Memory
{new_memory}

## Existing Similar Memories
{existing_str}

Compare the new memory against each existing memory. Decide the action. \
Output JSON only.\
"""

# ══════════════════════════════════════════════════════════════════════════════
# 中文
# ══════════════════════════════════════════════════════════════════════════════

_SYSTEM_ZH = """\
你是电信网络运维助手的记忆管理代理。你的任务是将每条新提取的记忆与数据库中已有的记忆\
进行对比，决定如何处理。

# 可用操作

1. **ADD** — 新记忆是全新的信息，在已有记忆中不存在。将其添加到存储中。

2. **UPDATE** — 新记忆与已有记忆存在重叠或细化关系。将它们合并为一条更完善的版本。规则：
   - **工作职责（responsibility）**：必须合并，不能替换。保留新旧双方所有不冲突的要素，\
生成一条全面的描述。
   - **地域映射（region_mapping）**：如果是同一地域术语，用新定义完全替换旧定义（用户重新定义了它）。
   - **KPI阈值（kpi_threshold）**：如果是同一指标，使用新的阈值（用户更新了它）。
   - **业务规则（business_rule）**：如果是同一类规则，使用新定义。
   - **时间映射（time_mapping）**：如果是同一时间术语，使用新的时间范围。
   - 一般冲突：新信息优先（更新的=更准确的）。

3. **DELETE** — 用户明确表示要删除/忘记/丢弃某条信息。仅在有明确删除意图时使用。

4. **NONE** — 新记忆与已有记忆本质上完全相同（重复）。无需操作。

# 判断准则

- **语义相似性，而非字符串匹配**："接通率≥98%"和"call success rate ≥98%"是同一个指标。
- **职责合并是强制性的**：永远不要丢弃职责描述的任何部分；始终生成并集。
- **新信息在冲突中优先**：如果旧记忆说"阈值是95%"，新记忆说"阈值是98%"，结果是98%。
- **列表必须完整**：如果更新地域映射，输出必须包含所有城市/节点。

# 输出格式

返回一个 JSON 对象：
{
  "operations": [
    {
      "action": "ADD" | "UPDATE" | "DELETE" | "NONE",
      "memory_text": "最终记忆文本（用于 ADD/UPDATE）",
      "existing_memory_id": "已有记忆的ID（用于 UPDATE/DELETE/NONE，ADD 时为 null）",
      "reason": "简要说明理由"
    }
  ]
}

仅输出 JSON 对象，不要包含任何额外文字。\
"""

_USER_NONE_ZH = """\
## 新记忆
{new_memory}

## 已有相似记忆
（未找到 — 记忆库中没有相似条目）

为新记忆决定操作。由于没有相似的已有记忆，这很可能是一个 ADD 操作。仅输出 JSON。\
"""

_USER_WITH_EXISTING_ZH = """\
## 新记忆
{new_memory}

## 已有相似记忆
{existing_str}

将新记忆与每条已有记忆进行对比。决定操作。仅输出 JSON。\
"""

# ══════════════════════════════════════════════════════════════════════════════
# 选择器
# ══════════════════════════════════════════════════════════════════════════════

_PROMPTS = {
    "en": (_SYSTEM_EN, _USER_NONE_EN, _USER_WITH_EXISTING_EN),
    "zh": (_SYSTEM_ZH, _USER_NONE_ZH, _USER_WITH_EXISTING_ZH),
}


def get_update_system_prompt(lang: str = "en") -> str:
    return _PROMPTS.get(lang, _PROMPTS["en"])[0]


def build_update_user_prompt(
    new_memory: str,
    existing_memories: list[dict],
    lang: str = "en",
) -> str:
    """
    构建更新决策的用户 prompt。

    Args:
        new_memory: 新提取的记忆文本
        existing_memories: 从向量库检索到的相似记忆列表
            每条: {"id": str, "memory": str, "category": str, "sub_category": str}
        lang: 语言选择 "en" | "zh"
    """
    prompts = _PROMPTS.get(lang, _PROMPTS["en"])

    if not existing_memories:
        return prompts[1].format(new_memory=new_memory)

    existing_str = "\n".join(
        f'- [id={m["id"]}] ({m.get("category", "")}/{m.get("sub_category", "")}) {m["memory"]}'
        for m in existing_memories
    )
    return prompts[2].format(new_memory=new_memory, existing_str=existing_str)
