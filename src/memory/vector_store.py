# -*- coding: utf-8 -*-
"""
src/memory/vector_store.py
ChromaDB 向量存储 — 使用 sentence-transformers 本地 embedding
"""
import logging
from typing import Any, Optional

import chromadb
from chromadb.config import Settings

from config import ChromaConfig, EmbeddingConfig
from src.embedding import LocalEmbeddingFunction

logger = logging.getLogger(__name__)


class ChromaVectorStore:
    """ChromaDB 向量存储（本地 sentence-transformers embedding）"""

    def __init__(self, chroma_config: ChromaConfig, embedding_config: EmbeddingConfig):
        self.config = chroma_config

        # 创建本地 embedding function
        self.embedding_fn = LocalEmbeddingFunction(
            model_name=embedding_config.model_name,
            device=embedding_config.device,
        )

        # 初始化 ChromaDB
        self.client = chromadb.PersistentClient(
            path=chroma_config.persist_directory,
            settings=Settings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(
            name=chroma_config.collection_name,
            metadata={"hnsw:space": chroma_config.distance_fn},
            embedding_function=self.embedding_fn,
        )
        logger.info(
            "ChromaDB initialized: collection=%s, count=%d, embedding=%s",
            chroma_config.collection_name,
            self.collection.count(),
            embedding_config.model_name,
        )

    def add(self, memory_id: str, text: str, metadata: dict[str, Any]) -> str:
        self.collection.add(
            ids=[memory_id],
            documents=[text],
            metadatas=[self._flatten(metadata)],
        )
        return memory_id

    def search(
        self, query: str, top_k: int = 5, filters: Optional[dict] = None,
    ) -> list[dict[str, Any]]:
        kwargs: dict[str, Any] = {"query_texts": [query], "n_results": top_k}
        if filters:
            kwargs["where"] = filters

        results = self.collection.query(**kwargs)
        items = []
        if results and results["ids"] and results["ids"][0]:
            for i, mid in enumerate(results["ids"][0]):
                meta = results["metadatas"][0][i] if results["metadatas"] else {}
                doc = results["documents"][0][i] if results["documents"] else ""
                dist = results["distances"][0][i] if results["distances"] else 1.0
                items.append({"id": mid, "memory": doc, "distance": dist, **meta})
        return items

    def update(self, memory_id: str, text: str, metadata: dict[str, Any]) -> None:
        self.collection.update(
            ids=[memory_id],
            documents=[text],
            metadatas=[self._flatten(metadata)],
        )

    def delete(self, memory_id: str) -> None:
        self.collection.delete(ids=[memory_id])

    def get(self, memory_id: str) -> Optional[dict[str, Any]]:
        result = self.collection.get(ids=[memory_id])
        if result and result["ids"]:
            meta = result["metadatas"][0] if result["metadatas"] else {}
            doc = result["documents"][0] if result["documents"] else ""
            return {"id": result["ids"][0], "memory": doc, **meta}
        return None

    def list_all(self, filters: Optional[dict] = None, limit: int = 100) -> list[dict]:
        kwargs: dict[str, Any] = {"limit": limit}
        if filters:
            kwargs["where"] = filters
        result = self.collection.get(**kwargs)
        items = []
        if result and result["ids"]:
            for i, mid in enumerate(result["ids"]):
                meta = result["metadatas"][i] if result["metadatas"] else {}
                doc = result["documents"][i] if result["documents"] else ""
                items.append({"id": mid, "memory": doc, **meta})
        return items

    def count(self) -> int:
        return self.collection.count()

    @staticmethod
    def _flatten(metadata: dict[str, Any]) -> dict[str, Any]:
        """ChromaDB metadata 只支持 str/int/float/bool"""
        flat = {}
        for k, v in metadata.items():
            if isinstance(v, (str, int, float, bool)):
                flat[k] = v
            elif v is None:
                continue
            elif isinstance(v, list):
                flat[k] = ", ".join(str(x) for x in v)
            else:
                flat[k] = str(v)
        return flat
