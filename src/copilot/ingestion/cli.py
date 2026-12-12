"""Command-line ingestion: `uv run copilot-ingest data/sample_kb`."""

import argparse
import logging
from pathlib import Path

from copilot.config import get_settings
from copilot.ingestion.loaders import load_path
from copilot.ingestion.pipeline import ingest
from copilot.logging_setup import configure_logging
from copilot.retrieval.vectorstore import build_vectorstore

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Index documents into the knowledge base.")
    parser.add_argument(
        "path", type=Path, help="A file or a directory of .md/.txt/.pdf/.docx files"
    )
    args = parser.parse_args()

    configure_logging()
    settings = get_settings()

    docs = load_path(args.path)
    count = ingest(docs, build_vectorstore(settings))
    logger.info(
        "Indexed %d documents as %d chunks into %s/%s",
        len(docs),
        count,
        settings.pinecone_index_name,
        settings.pinecone_namespace,
    )


if __name__ == "__main__":
    main()
