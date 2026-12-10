"""Local embeddings with FastEmbed (ONNX runtime, no PyTorch download).

A tiny adapter implementing LangChain's `Embeddings` interface, so the rest of the
code (vector store, retrievers) doesn't care which embedding library is underneath.
"""

from functools import lru_cache

from fastembed import TextEmbedding
from langchain_core.embeddings import Embeddings


class FastEmbedAdapter(Embeddings):
    def __init__(self, model_name: str) -> None:
        # Model files download once on first use and are cached locally.
        self._model = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self._model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        # Some models (e.g. BGE) embed queries differently from passages.
        return next(iter(self._model.query_embed(text))).tolist()


@lru_cache
def get_embeddings(model_name: str) -> Embeddings:
    return FastEmbedAdapter(model_name)


@lru_cache
def embedding_dimension(model_name: str) -> int:
    # Probe instead of hard-coding, so changing the model can't silently mismatch the index.
    return len(get_embeddings(model_name).embed_query("dimension probe"))
