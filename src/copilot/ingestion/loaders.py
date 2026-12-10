"""Turn files into LangChain Documents.

Uses pypdf and python-docx directly rather than community loaders, to keep the
dependency surface small.
"""

from pathlib import Path

from docx import Document as DocxDocument
from langchain_core.documents import Document
from pypdf import PdfReader

SUPPORTED_SUFFIXES = {".pdf", ".txt", ".md", ".docx"}


class UnsupportedFileType(ValueError):
    pass


def load_file(path: Path) -> list[Document]:
    suffix = path.suffix.lower()
    source = path.name

    if suffix in {".txt", ".md"}:
        return [
            Document(page_content=path.read_text(encoding="utf-8"), metadata={"source": source})
        ]

    if suffix == ".pdf":
        reader = PdfReader(str(path))
        return [
            Document(page_content=text, metadata={"source": source, "page": number})
            for number, page in enumerate(reader.pages, start=1)
            if (text := page.extract_text() or "").strip()
        ]

    if suffix == ".docx":
        text = "\n".join(p.text for p in DocxDocument(str(path)).paragraphs if p.text.strip())
        return [Document(page_content=text, metadata={"source": source})]

    raise UnsupportedFileType(
        f"Unsupported file type '{suffix}'. Supported: {sorted(SUPPORTED_SUFFIXES)}"
    )


def load_path(path: Path) -> list[Document]:
    """Load one file, or every supported file in a directory (recursively)."""
    if path.is_file():
        return load_file(path)
    files = sorted(p for p in path.rglob("*") if p.suffix.lower() in SUPPORTED_SUFFIXES)
    return [doc for file in files for doc in load_file(file)]
