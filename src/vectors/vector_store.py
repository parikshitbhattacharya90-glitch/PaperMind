from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List

from langchain_core.documents import Document

try:
    from langchain_chroma import Chroma
except ImportError:
    from langchain_community.vectorstores import Chroma

try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    from langchain_community.embeddings import HuggingFaceEmbeddings

from src.config.env import load_environment
from src.config.settings import CHROMA_DIR, EMBEDDING_MODEL_NAME
from src.utils.logger import get_logger


load_environment()
logger = get_logger(__name__)


@lru_cache(maxsize=1)
def get_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)


class VectorStore:
    def __init__(self, collection_name: str, persist_directory: Path = CHROMA_DIR):
        self.collection_name = collection_name
        self.persist_directory = str(persist_directory)
        self._embeddings = None
        self._store = None

    @property
    def embeddings(self):
        if self._embeddings is None:
            self._embeddings = get_embeddings()
        return self._embeddings

    @property
    def store(self):
        if self._store is None:
            self._store = Chroma(
                collection_name=self.collection_name,
                embedding_function=self.embeddings,
                persist_directory=self.persist_directory,
            )
        return self._store

    def existing_count(self) -> int:
        try:
            return int(self.store._collection.count())
        except Exception:
            logger.exception("Could not read Chroma collection count")
            return 0

    def add_documents_once(self, documents: List[Document], ids: List[str]) -> str:
        if not documents:
            return "No chunks found to vectorise."

        if self.existing_count() > 0:
            return f"Vector store already contains {self.existing_count()} chunks. Skipping duplicate insertion."

        self.store.add_documents(documents=documents, ids=ids)
        if hasattr(self.store, "persist"):
            self.store.persist()
        return f"Vectorised {len(documents)} chunks into local Chroma DB."

    def similarity_search(self, query: str, k: int = 4) -> List[Document]:
        if self.existing_count() == 0:
            return []
        return self.store.similarity_search(query, k=k)
