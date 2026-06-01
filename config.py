# -*- coding: utf-8 -*-
"""
config.py — 全局配置
"""
import os
from dataclasses import dataclass, field


@dataclass
class LLMConfig:
    """LLM 配置（兼容 OpenAI chat/completions 接口）"""
    url: str = os.getenv("LLM_URL", "http://localhost:8000/v1/chat/completions")
    model_name: str = os.getenv("LLM_MODEL", "qwen3-32b")
    api_key: str = os.getenv("LLM_API_KEY", "")
    is_thinking: bool = True
    temperature: float = 0.0
    stream: bool = True
    timeout: int = 600

    def to_dict(self) -> dict:
        return {
            "url": self.url,
            "model_name": self.model_name,
            "api_key": self.api_key,
            "is_thinking": self.is_thinking,
            "temperature": self.temperature,
            "stream": self.stream,
            "timeout": self.timeout,
        }


@dataclass
class EmbeddingConfig:
    """Sentence-Transformers 本地 Embedding 配置"""
    model_name: str = os.getenv(
        "EMBED_MODEL", "paraphrase-multilingual-MiniLM-L12-v2"
    )
    device: str = os.getenv("EMBED_DEVICE", "cpu")  # cpu / cuda / mps
    dimensions: int = 384  # MiniLM-L12-v2 输出维度


@dataclass
class ChromaConfig:
    """ChromaDB 向量存储配置"""
    persist_directory: str = os.getenv("CHROMA_PERSIST_DIR", "./data/chromadb")
    collection_name: str = "memories"
    distance_fn: str = "cosine"


@dataclass
class SQLiteConfig:
    """SQLite KV 存储配置"""
    db_path: str = os.getenv("SQLITE_DB_PATH", "./data/memories_kv.db")


@dataclass
class PipelineConfig:
    """流水线阈值"""
    clarification_confidence_threshold: float = 0.6
    similarity_top_k: int = 5
    similarity_threshold: float = 0.35   # cosine distance ≤ 0.35 → 相似
    dedup_threshold: float = 0.10         # cosine distance ≤ 0.10 → 重复


@dataclass
class AppConfig:
    llm: LLMConfig = field(default_factory=LLMConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    chroma: ChromaConfig = field(default_factory=ChromaConfig)
    sqlite: SQLiteConfig = field(default_factory=SQLiteConfig)
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)
