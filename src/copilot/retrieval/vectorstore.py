"""Pinecone index management and the LangChain vector store wrapper."""

import logging
import time

from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

from copilot.config import Settings
from copilot.llm import MissingCredentialError
from copilot.retrieval.embeddings import embedding_dimension, get_embeddings

logger = logging.getLogger(__name__)


class IndexDimensionMismatch(RuntimeError):
    pass


def _pinecone_client(settings: Settings) -> Pinecone:
    if settings.pinecone_api_key is None:
        raise MissingCredentialError("PINECONE_API_KEY is not set")
    return Pinecone(api_key=settings.pinecone_api_key.get_secret_value())


def ensure_index(settings: Settings):
    """Create the index if it doesn't exist. Never delete an existing one.

    A dimension mismatch means the embedding model changed. Deleting the index would
    silently destroy every ingested document, so stop and let a human decide.
    """
    pc = _pinecone_client(settings)
    name = settings.pinecone_index_name
    dimension = embedding_dimension(settings.embedding_model)

    if pc.has_index(name):
        existing = pc.describe_index(name).dimension
        if existing != dimension:
            raise IndexDimensionMismatch(
                f"Pinecone index '{name}' has dimension {existing}, but embedding model "
                f"'{settings.embedding_model}' produces {dimension}. Use a new "
                "PINECONE_INDEX_NAME or delete the old index yourself."
            )
    else:
        logger.info("Creating Pinecone index %s (dimension %d)", name, dimension)
        pc.create_index(
            name=name,
            dimension=dimension,
            metric="cosine",
            spec=ServerlessSpec(cloud=settings.pinecone_cloud, region=settings.pinecone_region),
        )
        while not pc.describe_index(name).status["ready"]:
            time.sleep(1)

    return pc.Index(name)


def build_vectorstore(settings: Settings) -> PineconeVectorStore:
    return PineconeVectorStore(
        index=ensure_index(settings),
        embedding=get_embeddings(settings.embedding_model),
        namespace=settings.pinecone_namespace,
    )
