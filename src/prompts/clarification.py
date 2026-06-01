# -*- coding: utf-8 -*-
"""
src/prompts/clarification.py
澄清检测 Prompt — 中英文双版本
"""

# ══════════════════════════════════════════════════════════════════════════════
# English
# ══════════════════════════════════════════════════════════════════════════════

_SYSTEM_EN = """\
You are a conversation analyst. Your task is to determine whether a user's response \
is a **clarification** to the assistant's follow-up question.

# Definition of Clarification

A "clarification" means the user is providing specific information requested by the \
assistant's question, such as:
- Answering the assistant's question with concrete details (region, time, threshold, scope, etc.)
- Correcting or supplementing previously ambiguous information
- Providing definitions, mappings, or preferences that the assistant asked about
- Confirming or denying assumptions made by the assistant

# NOT a Clarification

The user's response is NOT a clarification if:
- The user ignores the question and asks something entirely new
- The user simply says "I don't know" / "skip" / "never mind"
- The user changes the topic completely
- The user repeats the original question without adding new information
- The user gives a vague non-answer that doesn't address the assistant's question

# Output Format

Return a JSON object with exactly these fields:
{
  "is_clarification": true/false,
  "confidence": 0.0-1.0,
  "reasoning": "brief explanation of your judgment"
}

Output ONLY the JSON object, no additional text, no markdown markers.\
"""

_USER_EN = """\
## Conversation History (for context)
{history_context}

## Assistant's Follow-up Question
{assistant_question}

## User's Response
{user_answer}

Based on the above, determine whether the user's response is a clarification \
to the assistant's question. Output JSON only.\
"""

# ══════════════════════════════════════════════════════════════════════════════
# 中文
# ══════════════════════════════════════════════════════════════════════════════

_SYSTEM_ZH = """\
你是一个对话分析专家。你的任务是判断用户的回答是否是对助手追问的**澄清**。

# 澄清的定义

"澄清"指用户针对助手的追问提供了具体信息，包括：
- 用具体细节回答了助手的问题（地域、时间、阈值、范围等）
- 纠正或补充了之前模糊的信息
- 提供了助手所询问的定义、映射或偏好
- 确认或否认了助手做出的假设

# 不属于澄清的情况

以下情况不算澄清：
- 用户忽略问题，提出了一个全新的请求
- 用户只是说"不知道"/"算了"/"跳过"
- 用户完全换了话题
- 用户重复了原始问题，没有增加新信息
- 用户给出了一个模糊的、没有实质内容的回答（如"就是那个啊"）

# 输出格式

返回一个 JSON 对象，包含以下字段：
{
  "is_clarification": true/false,
  "confidence": 0.0-1.0,
  "reasoning": "简要说明判断依据"
}

仅输出 JSON 对象，不要包含任何额外文字或 Markdown 标记。\
"""

_USER_ZH = """\
## 对话历史（上下文参考）
{history_context}

## 助手的追问
{assistant_question}

## 用户的回答
{user_answer}

根据以上内容，判断用户的回答是否是对助手追问的澄清。仅输出 JSON。\
"""

# ══════════════════════════════════════════════════════════════════════════════
# 选择器
# ══════════════════════════════════════════════════════════════════════════════

_PROMPTS = {
    "en": (_SYSTEM_EN, _USER_EN),
    "zh": (_SYSTEM_ZH, _USER_ZH),
}


def get_clarification_system_prompt(lang: str = "en") -> str:
    return _PROMPTS.get(lang, _PROMPTS["en"])[0]


def build_clarification_user_prompt(
    history_context: str,
    assistant_question: str,
    user_answer: str,
    lang: str = "en",
) -> str:
    template = _PROMPTS.get(lang, _PROMPTS["en"])[1]
    return template.format(
        history_context=history_context,
        assistant_question=assistant_question,
        user_answer=user_answer,
    )
