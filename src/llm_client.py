# -*- coding: utf-8 -*-
"""
src/llm_client.py
LLM 调用客户端 —— 兼容 OpenAI 格式的 vLLM / 本地模型
（来源：用户已有项目，保持接口一致）
"""

import re
import json
import logging
import requests
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
logger = logging.getLogger(__name__)


class LLMClient:
    """调用兼容 OpenAI chat/completions 接口的 LLM"""

    def __init__(self, config: dict):
        self.url = config["url"]
        self.model_name = config["model_name"]
        self.api_key = config.get("api_key", "")
        self.is_thinking = config.get("is_thinking", True)
        self.temperature = config.get("temperature", 0.0)
        self.stream = config.get("stream", True)
        self.timeout = config.get("timeout", 600)

    def call(self, messages: list[dict], temperature: float | None = None) -> str:
        import time
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "model": self.model_name,
            "messages": messages,
            "stream": self.stream,
            "temperature": temperature if temperature is not None else self.temperature,
        }
        if self.is_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": True}

        call_start = time.time()
        try:
            resp = requests.post(
                self.url, headers=headers, json=payload,
                verify=False, timeout=self.timeout, stream=self.stream,
            )
            resp.raise_for_status()

            if self.stream:
                full_text = self._read_stream(resp)
            else:
                data = resp.json()
                full_text = data["choices"][0]["message"]["content"]

            _, answer = self._process_response(full_text)
            elapsed = time.time() - call_start
            logger.info(f"LLM call completed in {elapsed:.1f}s, response length={len(answer)} chars")
            return answer

        except Exception as e:
            elapsed = time.time() - call_start
            logger.error(f"LLM call failed after {elapsed:.1f}s: {e}")
            raise

    def _read_stream(self, resp: requests.Response) -> str:
        import time
        chunks = []
        last_chunk_time = time.time()
        for line in resp.iter_lines(decode_unicode=True):
            now = time.time()
            if now - last_chunk_time > self.timeout:
                logger.warning(f"Stream timeout: no data for {self.timeout}s")
                break
            if not line:
                continue
            line = line.strip()
            if line.startswith("data: "):
                data_str = line[6:]
                if data_str == "[DONE]":
                    break
                try:
                    data = json.loads(data_str)
                    delta = data.get("choices", [{}])[0].get("delta", {})
                    content = delta.get("content", "")
                    if content:
                        chunks.append(content)
                        last_chunk_time = now
                except json.JSONDecodeError:
                    continue
        return "".join(chunks)

    def _process_response(self, text: str) -> tuple[str, str]:
        if not text:
            return "", ""
        has_think_open = "<think>" in text
        has_think_close = "</think>" in text
        has_answer_open = "<answer>" in text
        has_answer_close = "</answer>" in text

        think_txt, answer_txt = "", text

        if has_think_open and has_think_close:
            m = re.search(r"<think>(.*?)</think>", text, re.DOTALL)
            if m:
                think_txt = m.group(1).strip()
            if has_answer_open and has_answer_close:
                m2 = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
                if m2:
                    answer_txt = m2.group(1).strip()
            else:
                answer_txt = text.split("</think>")[-1].strip()
        elif has_think_close and not has_think_open:
            think_txt = text.split("</think>")[0].strip()
            answer_txt = text.split("</think>")[-1].strip()
        elif has_answer_open and has_answer_close:
            m = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
            if m:
                answer_txt = m.group(1).strip()

        return think_txt, answer_txt

    def call_for_json(self, messages: list[dict], retries: int = 2) -> list | dict:
        last_error = None
        for attempt in range(retries + 1):
            try:
                raw = self.call(messages)
                result = self._parse_json(raw)
                if result is not None:
                    return result
                last_error = f"parse returned None, raw={raw[:200]}"
            except Exception as e:
                last_error = str(e)
                logger.warning(f"call_for_json attempt {attempt+1} failed: {e}")
        logger.error(f"call_for_json all {retries+1} attempts failed: {last_error}")
        return []

    @staticmethod
    def _parse_json(text: str) -> list | dict | None:
        if not text:
            return None
        text = text.strip().lstrip('\ufeff')
        text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]', '', text)
        text = re.sub(r'<thinking>.*?</thinking>', '', text, flags=re.DOTALL)

        md_match = re.search(r'```(?:json)?\s*\n?(.*?)```', text, re.DOTALL)
        if md_match:
            text = md_match.group(1).strip()

        parsed = LLMClient._try_parse(text)
        if parsed is not None:
            return parsed

        json_str = LLMClient._extract_json_block(text)
        if json_str:
            parsed = LLMClient._try_parse(json_str)
            if parsed is not None:
                return parsed
            fixed = LLMClient._fix_common_json_issues(json_str)
            parsed = LLMClient._try_parse(fixed)
            if parsed is not None:
                return parsed

        fixed = LLMClient._fix_common_json_issues(text)
        parsed = LLMClient._try_parse(fixed)
        if parsed is not None:
            return parsed

        logger.warning(f"Failed to parse JSON: {text[:300]}...")
        return None

    @staticmethod
    def _try_parse(text: str) -> list | dict | None:
        try:
            result = json.loads(text)
            if isinstance(result, (list, dict)):
                return result
        except (json.JSONDecodeError, ValueError):
            pass
        return None

    @staticmethod
    def _extract_json_block(text: str) -> str | None:
        for sc, ec in [('{', '}'), ('[', ']')]:
            start = text.find(sc)
            if start == -1:
                continue
            depth, in_str, esc = 0, False, False
            for i in range(start, len(text)):
                ch = text[i]
                if esc:
                    esc = False
                    continue
                if ch == '\\' and in_str:
                    esc = True
                    continue
                if ch == '"' and not esc:
                    in_str = not in_str
                    continue
                if in_str:
                    continue
                if ch == sc:
                    depth += 1
                elif ch == ec:
                    depth -= 1
                    if depth == 0:
                        return text[start:i+1]
        return None

    @staticmethod
    def _fix_common_json_issues(text: str) -> str:
        text = re.sub(r',\s*([}\]])', r'\1', text)
        if '"' not in text and "'" in text:
            text = text.replace("'", '"')
        text = re.sub(r'(?<=[{,])\s*(\w+)\s*:', r' "\1":', text)
        text = re.sub(r'\bTrue\b', 'true', text)
        text = re.sub(r'\bFalse\b', 'false', text)
        text = re.sub(r'\bNone\b', 'null', text)
        return text
