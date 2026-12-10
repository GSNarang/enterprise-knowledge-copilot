from pathlib import Path

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.vectorstores import InMemoryVectorStore

from copilot.ingestion.loaders import UnsupportedFileType, load_file, load_path
from copilot.ingestion.pipeline import chunk_documents, chunk_id, ingest

SAMPLE_KB = Path(__file__).resolve().parents[1] / "data" / "sample_kb"


def test_load_path_reads_every_markdown_file():
    docs = load_path(SAMPLE_KB)
    assert {d.metadata["source"] for d in docs} == {
        "company_it_handbook.md",
        "service_desk_runbook.md",
    }


def test_unsupported_file_type_is_rejected(tmp_path):
    bad = tmp_path / "notes.xlsx"
    bad.write_text("x")
    with pytest.raises(UnsupportedFileType):
        load_file(bad)


def test_chunk_ids_are_stable_and_unique():
    chunks = chunk_documents(load_path(SAMPLE_KB))
    first = [chunk_id(c) for c in chunks]
    second = [chunk_id(c) for c in chunk_documents(load_path(SAMPLE_KB))]
    assert first == second
    assert len(set(first)) == len(first)


def test_reingesting_does_not_duplicate_vectors():
    store = InMemoryVectorStore(DeterministicFakeEmbedding(size=16))
    docs = load_path(SAMPLE_KB)

    count = ingest(docs, store)
    ingest(docs, store)

    assert len(store.store) == count
