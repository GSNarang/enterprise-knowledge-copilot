"""Chunk documents and upsert them with stable IDs."""

import hashlib
from collections.abc import Iterable

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

CHUNK_SIZE = 900
CHUNK_OVERLAP = 120


def chunk_documents(docs: Iterable[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        add_start_index=True,
    )
    return splitter.split_documents(list(docs))


def chunk_id(chunk: Document) -> str:
    """Deterministic ID from source, position and content.

    Re-ingesting an unchanged file produces the same IDs, so the vector store
    overwrites instead of accumulating duplicates.
    """
    meta = chunk.metadata
    key = f"{meta.get('source')}|{meta.get('page', '')}|{meta.get('start_index')}|{chunk.page_content}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]


def ingest(docs: Iterable[Document], store: VectorStore) -> int:
    chunks = chunk_documents(docs)
    if not chunks:
        return 0
    store.add_documents(chunks, ids=[chunk_id(c) for c in chunks])
    return len(chunks)
