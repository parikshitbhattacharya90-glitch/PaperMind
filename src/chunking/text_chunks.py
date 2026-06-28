from pathlib import Path
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader, UnstructuredFileLoader

from src.config.parameters import CHUNK_OVERLAP, CHUNK_SIZE
from src.utils.logger import get_logger


logger = get_logger(__name__)


def _load_documents(file_path: str) -> List[Document]:
    suffix = Path(file_path).suffix.lower()
    if suffix == ".pdf":
        loader = PyPDFLoader(file_path)
    elif suffix in {".txt", ".md"}:
        loader = TextLoader(file_path, encoding="utf-8", autodetect_encoding=True)
    else:
        loader = UnstructuredFileLoader(file_path)

    return loader.load()


def chunk_file(file_path: str) -> List[Document]:
    documents = _load_documents(file_path)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)

    for index, chunk in enumerate(chunks):
        chunk.metadata = {
            **chunk.metadata,
            "chunk_index": index,
            "source_file": Path(file_path).name,
        }

    logger.info("Created %s chunks from %s", len(chunks), file_path)
    return chunks
