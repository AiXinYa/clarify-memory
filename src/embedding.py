# -*- coding: utf-8 -*-
"""
src/embedding.py
Sentence-Transformers 本地 Embedding

主模型: paraphrase-multilingual-MiniLM-L12-v2（384维，支持中英文）
回退:   基于哈希的伪向量（仅用于无模型环境的功能测试）
"""
import hashlib
import logging
import struct
from typing import Optional

from chromadb.api.types import EmbeddingFunction, Documents, Embeddings

logger = logging.getLogger(__name__)

_model_cache: dict = {}


def get_embedding_model(model_name: str, device: str = "cpu"):
    """获取或缓存 SentenceTransformer 模型"""
    cache_key = f"{model_name}@{device}"
    if cache_key not in _model_cache:
        from sentence_transformers import SentenceTransformer
        logger.info(f"Loading embedding model: {model_name} on {device}")
        _model_cache[cache_key] = SentenceTransformer(model_name, device=device)
        dim = _model_cache[cache_key].get_sentence_embedding_dimension()
        logger.info(f"Embedding model loaded: dim={dim}")
    return _model_cache[cache_key]


class LocalEmbeddingFunction(EmbeddingFunction):
    """
    ChromaDB 兼容的本地 Embedding Function。
    优先使用 sentence-transformers，不可用时回退到哈希伪向量。
    """

    def __init__(self, model_name: str = "paraphrase-multilingual-MiniLM-L12-v2",
                 device: str = "cpu"):
        self.model_name = model_name
        self.device = device
        self._model = None
        self._use_fallback = False
        self._fallback_dim = 384  # 与 MiniLM 维度一致

    def _ensure_model(self):
        if self._model is not None or self._use_fallback:
            return
        try:
            self._model = get_embedding_model(self.model_name, self.device)
        except Exception as e:
            logger.warning(
                f"Cannot load embedding model ({e}), using hash fallback. "
                f"Install model: pip install sentence-transformers && "
                f"python -c \"from sentence_transformers import SentenceTransformer; "
                f"SentenceTransformer('{self.model_name}')\""
            )
            self._use_fallback = True

    def __call__(self, input: Documents) -> Embeddings:
        self._ensure_model()
        if self._use_fallback:
            return self._hash_embed(input)
        embeddings = self._model.encode(
            input, normalize_embeddings=True, show_progress_bar=False,
        )
        return embeddings.tolist()

    def embed_single(self, text: str) -> list[float]:
        return self([text])[0]

    def _hash_embed(self, texts: list[str]) -> Embeddings:
        """哈希伪向量（确定性，无语义能力，仅测试用）"""
        results = []
        for text in texts:
            h = hashlib.sha256(text.encode("utf-8")).digest()
            repeated = (h * ((self._fallback_dim * 4 // len(h)) + 1))
            vec = list(struct.unpack(f"{self._fallback_dim}f",
                                    repeated[:self._fallback_dim * 4]))
            norm = sum(x * x for x in vec) ** 0.5
            if norm > 0:
                vec = [x / norm for x in vec]
            results.append(vec)
        return results
