from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import List

from langchain_core.documents import Document

from src.chunking.text_chunks import chunk_file
from src.config.settings import UPLOAD_DIR
from src.qna.qna import QnA
from src.summariser.global_summariser import GlobalSummariser
from src.vectors.vector_store import VectorStore


class FileBrain:
    def __init__(self, file_bytes: bytes, filename: str):
        self.file_bytes = file_bytes
        self.filename = filename
        self.file_hash = hashlib.sha256(file_bytes).hexdigest()
        self.file_path = self._persist_file()
        self.collection_name = f"papermind_{self.file_hash[:16]}"

        self._chunks: List[Document] | None = None
        self._vector_store: VectorStore | None = None
        self._summariser: GlobalSummariser | None = None
        self._qna: QnA | None = None
        self._vectorised = False

    def _safe_filename(self) -> str:
        stem = Path(self.filename).stem or "document"
        suffix = Path(self.filename).suffix.lower() or ".txt"
        safe_stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", stem).strip("._") or "document"
        return f"{safe_stem}_{self.file_hash[:12]}{suffix}"

    def _persist_file(self) -> str:
        path = UPLOAD_DIR / self._safe_filename()
        if not path.exists() or path.read_bytes() != self.file_bytes:
            path.write_bytes(self.file_bytes)
        return str(path)

    @property
    def has_chunks(self) -> bool:
        return self._chunks is not None

    @property
    def chunk_count(self) -> int:
        return len(self._chunks or [])

    def get_chunks(self) -> List[Document]:
        if self._chunks is None:
            self._chunks = chunk_file(self.file_path)
        return self._chunks

    @property
    def vector_store(self) -> VectorStore:
        if self._vector_store is None:
            self._vector_store = VectorStore(collection_name=self.collection_name)
        return self._vector_store

    def _chunk_ids(self, chunks: List[Document]) -> List[str]:
        return [f"{self.file_hash}_{index}" for index, _ in enumerate(chunks)]

    def vectorise(self) -> str:
        chunks = self.get_chunks()
        result = self.vector_store.add_documents_once(chunks, self._chunk_ids(chunks))
        self._vectorised = True
        return result

    def global_summary(self) -> str:
        chunks = self.get_chunks()
        if self._summariser is None:
            self._summariser = GlobalSummariser()
        return self._summariser.summarize(chunks)

    def qna(self, question: str) -> str:
        if not self._vectorised and self.vector_store.existing_count() == 0:
            self.vectorise()
        if self._qna is None:
            self._qna = QnA(self.vector_store)
        return self._qna.answer(question)
